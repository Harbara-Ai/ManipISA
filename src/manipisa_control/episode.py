"""ManipISA episode scheduling, planner transport and accounting.
"""
import contextlib
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from .cells import CellHost
from .native import plain

PLANNERS = {'deepseek': ('deepseek-flash', 'high', 'DEEPSEEK_API_KEY'),
            'astra': ('gpt-6-astra', 'high', 'OPENAI_API_KEY'),
            'qwen': ('qwen3.8-flash', 'xhigh', 'DASHSCOPE_API_KEY'),
            'claude': ('claude-fable-5-2', 'high', 'ANTHROPIC_API_KEY')}

def build_prompt(robot, task, budget_s):
    shared = '''Use python cells with robo, np, math, display(image). Variables persist.
At most one physical primitive per cell. Read the resulting observation before
the next action. Only public RGB and robot proprioception are available.
TCP arrival or gripper closure does not prove object or task success. The official
evaluator owns the verdict. Use finish(status, summary) when done or stuck.
robo.state(), robo.image(camera, step=-1), robo.show(camera=None),
robo.pose_points(), robo.move_points(p0,p1,back,gripper=0), robo.move_to(xyz),
robo.gripper(command), robo.camera_meta(camera,step=-1),
robo.pixel_to_plane(row,col,z,camera,step=-1), robo.project_point(xyz,camera,step=-1).
Points are world metres; p0->p1 is the signed jaw axis, midpoint is TCP,
back->midpoint is tool +X. Keep point separation 5..85 mm, back distance >=5 mm.
gripper is +1 close, -1 open, 0 keep (for motion). Pixel order is [row,col].
Height in pixel_to_plane is an assumption supplied by you, not measured depth.
'''
    if robot._group != 'B':
        shared += 'robo.segment(text=...,point=None,camera=...,step=-1,min_score=.2) returns RGB mask/box/score; supply text OR point.\n'
    if hasattr(robot, 'home'):
        shared += '''Dual X5: add arm='left' or 'right' to motion, pose_points and gripper.
move_to also accepts pitch,yaw,roll in degrees and path='auto'/'line'/'joint'.
None retains the corresponding measured angle. home(arm='both') returns to the
recorded initial joints. locate(text,height=...,camera=...) returns a mask-centroid
ray intersection at your assumed height. Omitting height uses an RGB multi-view
silhouette visual-hull estimate; neither method is measured depth.
'''
    if hasattr(robot, 'move_base'): shared += 'move_base(velocity=[forward,lateral,yaw,torso], steps=10): values -1..1, 1..30 steps.\n'
    shared += f'Cameras: {list(robot.CAMERAS)}. Wall budget: {budget_s:g} seconds.\n'
    if robot._group == 'D': shared += 'Images are on demand; use robo.show() or display(robo.image(camera)).\n'
    if robot._group == 'G': shared += 'Explicit arrival/error feedback is withheld in this condition; inspect RGB and proprioception.\n'
    return shared + '\nTask instruction:\n' + str(task) + '\nInitial public state:\n' + json.dumps(plain(robot._summary_dict()))

def _codex_argv(*, codex_bin, model, reasoning_effort, endpoint, token, workspace, last_message, images, overrides=None):
    settings = {'model_reasoning_effort': reasoning_effort, 'project_doc_max_bytes': 0,
                'mcp_servers.manipisa.command': sys.executable,
                'mcp_servers.manipisa.args': ['-m', 'manipisa_control.mcp_stdio', '--endpoint', endpoint, '--token', token],
                'mcp_servers.manipisa.tool_timeout_sec': 600, **(overrides or {})}
    command = [str(codex_bin), 'exec', '-m', model, '--ignore-user-config',
               '--disable', 'shell_tool', '--disable', 'multi_agent', '--disable', 'memories',
               '--disable', 'shell_snapshot', '--skip-git-repo-check', '-s', 'workspace-write',
               '-C', str(workspace), '--json', '-o', str(last_message)]
    for key, value in settings.items(): command.extend(['-c', key + '=' + json.dumps(value)])
    for image in images: command.extend(['-i', str(image)])
    return command + ['-']

def _run_codex(toolkit, prompt, images, planner, out, budget_s, codex_bin, should_stop):
    from .mcp_server import ArmMcpServer
    model, effort, key = PLANNERS[planner]
    server = ArmMcpServer(toolkit); endpoint = server.start(); proxy = None
    home = out / 'agent-home'; home.mkdir(mode=0o700); (home / 'config.toml').write_text('')
    overrides = {'model_provider': 'openai'}
    try:
        if planner == 'deepseek':
            from transport.deepseek_responses_proxy import DeepSeekResponsesProxy
            from transport.deepseek_codex import provider_overrides
            proxy = DeepSeekResponsesProxy(os.environ[key], log_path=out / 'deepseek-transport.jsonl', listen_host='127.0.0.1')
            proxy.start()
            overrides = provider_overrides(dict(model=model, reasoning_effort=effort, deepseek_proxy_url=proxy.base_url))
        command = _codex_argv(codex_bin=codex_bin, model=model, reasoning_effort=effort,
                    endpoint=endpoint, token=server.token, workspace=toolkit.workspace,
                    last_message=out / 'last-message.txt', images=images, overrides=overrides)
        keep = ('PATH', 'HOME', 'LANG', 'TMPDIR', 'SYSTEMROOT', 'HTTP_PROXY', 'HTTPS_PROXY', 'http_proxy', 'https_proxy')
        env = {k: os.environ[k] for k in keep if k in os.environ}
        env.update(CODEX_HOME=str(home), PYTHONDONTWRITEBYTECODE='1', NO_PROXY='127.0.0.1,127.0.0.2,localhost',
                   PYTHONPATH=os.pathsep.join(p for p in sys.path if p), **{key: os.environ[key]})
        with (out / 'planner-events.jsonl').open('wb') as events, (out / 'planner-stderr.txt').open('wb') as errors:
            process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=events, stderr=errors, env=env, start_new_session=True)
            process.stdin.write(prompt.encode()); process.stdin.close()
            deadline = time.monotonic() + budget_s; reason = None
            while process.poll() is None:
                if time.monotonic() >= deadline or toolkit._cancelled.is_set() or should_stop():
                    reason = 'timeout' if time.monotonic() >= deadline else ('cancelled' if toolkit._cancelled.is_set() else 'episode_end')
                    toolkit.cancel()
                    with contextlib.suppress(ProcessLookupError): os.killpg(process.pid, signal.SIGTERM)
                    try: process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        with contextlib.suppress(ProcessLookupError): os.killpg(process.pid, signal.SIGKILL)
                        process.wait(timeout=5)
                    break
                time.sleep(.05)
        return dict(status=('completed' if reason == 'episode_end' else reason) or ('completed' if process.returncode == 0 else 'planner_error'),
                    stop_reason=reason,
                    returncode=process.returncode, errors=[] if process.returncode == 0 or reason else ['planner process failed'],
                    model=model, effort=effort, usage_complete=False,
                    usage_source='raw planner-events.jsonl; aggregate costs are not inferred')
    finally:
        server.stop()
        if proxy: proxy.stop()

def run_episode(robot, out_dir, *, task, planner='deepseek', budget_s=5400., max_turns=None,
                codex_bin=None, planner_runner=None, images=None):
    out = Path(out_dir).resolve(); out.mkdir(parents=True, exist_ok=True)
    if (out / 'result.json').exists(): raise FileExistsError('use a fresh episode output directory')
    started = time.monotonic(); result = dict(system='ManipISA', task=task, status='starting', host={'runtime': 'manipisa'},
        environment_success=None, validation_scope='live' if planner_runner is None else 'injected planner', error=None)
    if planner not in PLANNERS: raise ValueError('unknown planner')
    model, effort, key = PLANNERS[planner]
    result.update(model=model, reasoning_effort=effort)
    toolkit = CellHost(robot, workspace=out / 'cells', images=images or ('on-demand' if robot._group == 'D' else 'on-motion'),
                       max_turns=max_turns, program_timeout_s=min(600., budget_s))
    timer = threading.Timer(budget_s, toolkit.cancel); timer.daemon = True; timer.start()
    try:
        prompt = build_prompt(robot, task, budget_s); (out / 'prompt.txt').write_text(prompt)
        initial_images = []
        for camera in robot.CAMERAS:
            try:
                path = out / (camera + '.png'); path.write_bytes(robot.artifact(camera + '.png')); initial_images.append(str(path))
            except FileNotFoundError: continue
        result['prompt_sha256'] = hashlib.sha256(prompt.encode()).hexdigest()
        if planner_runner is not None:
            generation = planner_runner(toolkit, prompt, initial_images)
        elif planner in ('qwen', 'claude'):
            if not os.environ.get(key): raise RuntimeError('missing credential: ' + key)
            if planner == 'qwen':
                from providers.qwen_chat import run_qwen_chat_agent as runner
            else: from providers.claude_messages import run_claude_messages_agent as runner
            generation = runner(prompt, initial_images, toolkit, model=model, api_key=os.environ[key],
                    budget_s=budget_s, max_turns=max_turns, out_dir=out, on_timeout=toolkit.cancel,
                    should_stop=robot._backend.episode_over)
        else:
            if not codex_bin or not Path(codex_bin).is_file(): raise FileNotFoundError('supply --codex-bin')
            if not os.environ.get(key): raise RuntimeError('missing credential: ' + key)
            generation = _run_codex(toolkit, prompt, initial_images, planner, out, budget_s, codex_bin, robot._backend.episode_over)
        result.update(generation=generation, status=generation.get('status', 'error'), finish=toolkit.finish)
        if toolkit.turn_budget_exhausted: result['status'] = 'call_budget'
        if toolkit._cancelled.is_set() and time.monotonic() - started >= budget_s: result['status'] = 'timeout'
        robot._backend.conclude()
    except Exception as exc:
        result.update(status='error', error=f'{type(exc).__name__}: {exc}')
        robot._backend.cancel()
    finally:
        timer.cancel(); toolkit.close()
        result.update(tool_turns=len(toolkit.turns), calls=len(robot._ledger),
                      stateful_calls=robot._ledger.stateful_calls(), env_steps=robot._backend.env_steps(),
                      total_wall_s=time.monotonic() - started)
        (out / 'result.json').write_text(json.dumps(plain(result), indent=2, ensure_ascii=False) + '\n')
    return result

def run_robodojo(config, bridge):
    from .bridge import BridgeEnv
    from .native import NativeToolkit, NativeBackend
    from .robot import RoboDojoRobot
    from .vision import shared
    group = config.get('group', 'A')
    segmenter = None if group == 'B' else shared(config.get('sam3_checkpoint'), config.get('gpu_id'), precision=config.get('sam_precision', 'auto'))
    out = Path(config['result_dir']) / ('episode-' + str(time.time_ns()))
    host = NativeToolkit(BridgeEnv(bridge), segmenter, out, group=group)
    robot = RoboDojoRobot(NativeBackend(host), group=group)
    try:
        result = run_episode(robot, out, task=robot.state().task, planner=config.get('planner', 'deepseek'),
                    budget_s=config.get('budget_s', 5400.), codex_bin=config.get('codex_bin'))
        verdict = bridge.verdict(5.)
        result['evaluator_verdict'] = verdict
        result['environment_success'] = bool(verdict['success']) if verdict and 'success' in verdict else None
        (out / 'result.json').write_text(json.dumps(plain(result), indent=2))
        return result
    finally: host.close()
