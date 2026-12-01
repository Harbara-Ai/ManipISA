"""WSL Codex Astra/high native tools. No credentials leave the existing agent."""
import argparse
import hashlib
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import queue
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from policy_protocol import PolicyClient, CAMERAS, decode_action

MODEL = 'gpt-6-astra'
CODEX = os.environ.get('MANIPISA_CODEX_BIN', 'codex')
VERSION = 'codex-cli 0.165.0'
ENDPOINT = 'WSL Ubuntu-22.04 Codex app-server, existing ChatGPT login'
DISABLED = ('shell_tool', 'multi_agent', 'multi_agent_v2', 'plugins', 'apps', 'skill_search',
            'view_image', 'browser_use', 'browser_use_external', 'computer_use', 'image_generation',
            'hooks', 'memories', 'workspace_dependencies', 'code_mode',
            'code_mode_only', 'tool_suggest', 'sleep_tool')


def linux_path(path):
    path = Path(path).resolve().as_posix()
    return '/mnt/' + path[0].lower() + path[2:] if len(path) > 1 and path[1] == ':' else path


def usage_fields(raw):
    result = {'prompt_tokens': raw['inputTokens'], 'completion_tokens': raw['outputTokens'],
              'total_tokens': raw['totalTokens'],
              'prompt_tokens_details': {'cached_tokens': raw['cachedInputTokens']},
              'prompt_cache_miss_tokens': raw['inputTokens'] - raw['cachedInputTokens'],
              'completion_tokens_details': {'reasoning_tokens': raw['reasoningOutputTokens']}}
    if any(type(result[k]) is not int or result[k] < 0 for k in
           ('prompt_tokens', 'completion_tokens', 'total_tokens')) or (
            result['total_tokens'] != result['prompt_tokens'] + result['completion_tokens']):
        raise RuntimeError('Invalid native Astra usage')
    return result


class AstraClient(PolicyClient):
    def __init__(self, key, prompt, bowls, output):
        super().__init__(key, prompt, bowls)
        self.output = output
        self.feedback_data = None
        self.stderr = (output / 'astra-agent-stderr.log').open('w', encoding='utf-8')
        command=[sys.executable,'-u',__file__,'--worker','--output',str(output)]
        if os.name=='nt':
            command=['wsl','-d',os.environ.get('MANIPISA_WSL_DISTRO','Ubuntu-22.04'),'--','/usr/bin/python3','-u',linux_path(__file__),'--worker','--output',linux_path(output)]
            os.environ['WSLENV']=':'.join(filter(None,[os.environ.get('WSLENV',''),'MANIPISA_CODEX_BIN']))
        self.proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=self.stderr, text=True, encoding='utf-8', bufsize=1)
        self.send({'prompt': self.messages[0]['content'], 'tools': self.tools})
        self.inbox = queue.Queue()
        def read():
            for line in self.proc.stdout:
                self.inbox.put(line)
            self.inbox.put(None)
        threading.Thread(target=read, daemon=True).start()

    def send(self, data):
        self.proc.stdin.write(json.dumps(data, ensure_ascii=False) + '\n')
        self.proc.stdin.flush()

    def decide(self, instruction, obs, history, budget, record, turn):
        self.last_observation_steps = obs.get('steps', 0)
        can_check = self.last_observation_steps != self.last_rejected_completion_steps
        data = {'instruction': instruction, 'regions': obs['regions'], 'robot': obs['arms'],
                'registered_grasps': obs['registered_grasps'], 'image_sizes': obs['image_sizes'],
                'budget': budget, 'completion_check_available': can_check}
        if not can_check:
            data['completion_feedback'] = 'The previous check failed. Execute a corrective physical command before done.'
        record('model_input', turn=turn, observation_and_history=data)
        self.send({'data': data, 'images': obs['images'], 'feedback': self.feedback_data, 'turn': turn})
        deadline = time.monotonic() + 600
        while True:
            try:
                line = self.inbox.get(timeout=max(.01, deadline - time.monotonic()))
            except queue.Empty:
                raise RuntimeError('WSL Astra response timeout; inspect preserved agent records')
            if line is None:
                raise RuntimeError('WSL Astra agent exited; inspect astra-agent-stderr.log')
            message = json.loads(line)
            if message.get('event'):
                record(message.pop('event'), turn=turn, **message)
                continue
            if 'error' in message:
                raise RuntimeError(message['error'])
            result = message['result']
            action = decode_action(result['message'], result['finish_reason'], {
                tool['function']['name'] for tool in self.tools
                if can_check or tool['function']['name'] != 'done'})
            return action, result['usage'], result['metadata']

    def feedback(self, outcome):
        if outcome.get('completion_claim_rejected'):
            self.last_rejected_completion_steps = self.last_observation_steps
        self.feedback_data = outcome

    def close(self):
        if self.proc.poll() is None:
            try:
                self.send({'close': True})
                self.proc.wait(timeout=15)
            except (OSError, subprocess.TimeoutExpired):
                self.proc.terminate()
        self.stderr.close()


def emit(data):
    print(json.dumps(data, ensure_ascii=False), flush=True)


class Agent:
    def __init__(self, output, setup):
        self.output, self.setup = output, setup
        self.counter, self.pending, self.thread_id = 0, [], None
        self.inbox, self.telemetry = queue.Queue(), []
        self.telemetry_lock = threading.Lock()
        self.telemetry_cursor = 0
        self.native_generations = 0
        self.task_request_epoch = None
        owner = self
        class Receiver(BaseHTTPRequestHandler):
            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                records = []
                for resource in payload.get('resourceLogs', []):
                    for scope in resource.get('scopeLogs', []):
                        for row in scope.get('logRecords', []):
                            attrs = {x['key']: next(iter(x['value'].values()), None) for x in row.get('attributes', [])}
                            allowed = ('event.', 'model', 'reasoning', 'input_token', 'output_token', 'cached_token',
                                       'reasoning_token', 'conversation.id', 'request_id', 'response_id', 'success',
                                       'error', 'duration', 'app.version', 'endpoint', 'http.')
                            records.append({k: v for k, v in attrs.items() if k.startswith(allowed)})
                with owner.telemetry_lock:
                    owner.telemetry.extend(records)
                    with (output / 'astra-telemetry.jsonl').open('a', encoding='utf-8') as stream:
                        for row in records:
                            stream.write(json.dumps(row) + '\n')
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{}')
            def log_message(self, *args):
                pass
        class LocalServer(ThreadingHTTPServer):
            address_family = socket.AF_INET6
        self.server = LocalServer(('::1', 0), Receiver)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        version = subprocess.check_output([CODEX, '--version'], text=True).strip()
        if version != VERSION:
            raise RuntimeError(f'WSL agent version drift: {version}')
        work = output / 'agent-workspace'
        work.mkdir(exist_ok=True)
        overrides = {'model': MODEL, 'model_reasoning_effort': 'high', 'web_search': 'disabled',
                     'project_doc_max_bytes': 0, 'forced_login_method': 'chatgpt',
                     'otel.log_user_prompt': False, 'approval_policy': 'never', 'sandbox_mode': 'read-only'}
        command = [CODEX, 'app-server', '--stdio']
        for k, v in overrides.items():
            command += ['-c', k + '=' + json.dumps(v)]
        command += ['-c', 'mcp_servers={}', '-c',
                    f'otel.exporter={{otlp-http={{endpoint="http://[::1]:{self.server.server_port}/v1/logs",protocol="json"}}}}']
        for feature in DISABLED:
            command += ['--disable', feature]
        self.log = (output / 'astra-server-stderr.log').open('w', encoding='utf-8')
        env = dict(os.environ)
        for name in ('NO_PROXY', 'no_proxy'):
            env[name] = ','.join(filter(None, (env.get(name), '127.0.0.1', 'localhost', '::1')))
        (output / 'astra-command.json').write_text(json.dumps(command, indent=2), encoding='utf-8')
        self.proc = subprocess.Popen(command, cwd=work, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=self.log, text=True, encoding='utf-8', bufsize=1, env=env)
        def read():
            for line in self.proc.stdout:
                self.inbox.put(json.loads(line))
            self.inbox.put(None)
        threading.Thread(target=read, daemon=True).start()
        self.rpc('initialize', {'clientInfo': {'name': 'manipisa_robotwin', 'version': '1.0'},
                               'capabilities': {'experimentalApi': True}})
        self.send({'method': 'initialized', 'params': {}})
        started = self.rpc('thread/start', {'model': MODEL, 'modelProvider': 'openai',
            'allowProviderModelFallback': False, 'cwd': str(work), 'ephemeral': True,
            'approvalPolicy': 'never', 'sandbox': 'read-only', 'environments': [],
            'baseInstructions': setup['prompt'], 'developerInstructions':
                'Only the supplied robot action tools are available. Call exactly one at a time. '
                'After each result, inspect the fresh observation and budgets. Do not use external tools. '
                'Completion is decided exclusively by the official task checker.',
            'config': overrides,
            'dynamicTools': [{'type': 'function', 'name': x['function']['name'],
                              'description': x['function']['description'],
                              'inputSchema': x['function']['parameters']} for x in setup['tools']]})
        if started['model'] != MODEL or started.get('reasoningEffort') != 'high':
            raise RuntimeError('Astra/high identity mismatch: ' + json.dumps(started))
        self.thread_id = started['thread']['id']
        identity = {k: started.get(k) for k in ('model', 'modelProvider', 'reasoningEffort', 'serviceTier', 'instructionSources')}
        identity.update(codex_version=version, codex_path=CODEX, thread_id=self.thread_id,
                        codex_binary_sha256=hashlib.sha256(Path(CODEX).read_bytes()).hexdigest(),
                        worker_python=sys.executable, worker_source=str(Path(__file__).resolve()),
                        context='native WSL agent persistent history and model-native automatic compaction',
                        image_history='native agent retains earlier image history; DeepSeek latest-image-only is not reproduced')
        (output / 'astra-runtime.json').write_text(json.dumps(identity, indent=2), encoding='utf-8')
        emit({'event': 'model_identity', **identity})

    def send(self, message):
        self.proc.stdin.write(json.dumps(message, ensure_ascii=False) + '\n')
        self.proc.stdin.flush()

    def read(self, timeout=600):
        row = self.inbox.get(timeout=timeout)
        if row is None:
            raise RuntimeError('Codex app-server exited')
        return row

    def rpc(self, method, params):
        self.counter += 1
        call = self.counter
        self.send({'id': call, 'method': method, 'params': params})
        while True:
            row = self.read()
            if row.get('id') == call and not row.get('method'):
                if 'error' in row:
                    raise RuntimeError(f'{method}: {row["error"]}')
                return row['result']

    def decide(self, data):
        request_epoch = time.time()
        if self.task_request_epoch is None:
            self.task_request_epoch = request_epoch
            (self.output / 'astra-metering-boundary.json').write_text(json.dumps({
                'task_request_epoch': request_epoch, 'thread_id': self.thread_id}))
        initial = not self.pending
        payload = json.dumps({'feedback': data['feedback'], 'observation': data['data']}, ensure_ascii=False)
        if initial:
            content = [{'type': 'text', 'text': payload}]
            for camera in CAMERAS:
                content += [{'type': 'text', 'text': camera},
                            {'type': 'image', 'url': 'data:image/png;base64,' + data['images'][camera]}]
            self.counter += 1
            self.send({'id': self.counter, 'method': 'turn/start', 'params': {
                'threadId': self.thread_id, 'model': MODEL, 'effort': 'high', 'input': content}})
        else:
            content = [{'type': 'inputText', 'text': payload}]
            for camera in CAMERAS:
                content += [{'type': 'inputText', 'text': camera},
                            {'type': 'inputImage', 'imageUrl': 'data:image/png;base64,' + data['images'][camera]}]
            for pending in self.pending:
                self.send({'id': pending['id'], 'result': {'success': True, 'contentItems': content}})
        self.pending = []
        started = time.monotonic()
        usage, final_text, ended = None, [], False
        while True:
            row = self.read(max(.01, 600 - (time.monotonic() - started)))
            method, p = row.get('method'), row.get('params', {})
            if method == 'item/tool/call':
                self.pending.append(row)
            elif method == 'thread/tokenUsage/updated':
                usage = p['tokenUsage']['last']
                emit({'event': 'native_usage', 'usage': p})
            elif method == 'item/completed' and p.get('item', {}).get('type') == 'agentMessage':
                final_text.append(p['item'].get('text', ''))
            elif method == 'turn/completed':
                ended = True
                if p.get('turn', {}).get('status') == 'failed':
                    raise RuntimeError('Astra turn failed: ' + json.dumps(p['turn'].get('error')))
            elif method == 'error':
                emit({'event': 'agent_error', 'detail': p})
                if not p.get('willRetry', False):
                    raise RuntimeError('Astra agent error: ' + json.dumps(p))
            elif row.get('error'):
                raise RuntimeError('Astra protocol error: ' + json.dumps(row['error']))
            elif 'id' in row and method:
                raise RuntimeError('Unexpected agent tool/approval request: ' + method)
            # Returning the robot call promptly avoids forcing Codex's native
            # code-mode wrapper to yield while waiting for its tool response.
            if self.pending or ended:
                break
        calls = [{'id': x['params']['callId'], 'type': 'function', 'function': {
            'name': x['params']['tool'], 'arguments': json.dumps(x['params']['arguments'])}} for x in self.pending]
        response_id = calls[0]['id'] if calls else f'{self.thread_id}-final-{data["turn"]}'
        # OTel export batches lag the native token notification. Wait for the real
        # response completion, then pair it with the actual serial transport sends.
        deadline = time.monotonic() + 15
        while True:
            with self.telemetry_lock:
                records = [r for r in self.telemetry[self.telemetry_cursor:]
                           if r.get('conversation.id') == self.thread_id]
                completions = [r for r in records if r.get('event.name') == 'codex.sse_event'
                               and r.get('event.kind') == 'response.completed'
                               and r.get('model_reasoning_effort') == 'high']
                if completions:
                    last = completions[-1]
                    self.telemetry_cursor = max(i for i, r in enumerate(self.telemetry)
                                                if r is last) + 1
                    break
            if time.monotonic() >= deadline:
                raise RuntimeError('Native transport telemetry missing; refusing unmetered formal actions')
            time.sleep(.1)
        sends = [r for r in records if (r.get('event.name') == 'codex.websocket_request' or (
            r.get('event.name') == 'codex.api_request' and r.get('endpoint') == '/responses'))
            and self.task_request_epoch <= datetime.fromisoformat(r['event.timestamp'].replace('Z', '+00:00')).timestamp()
            <= datetime.fromisoformat(completions[-1]['event.timestamp'].replace('Z', '+00:00')).timestamp()]
        prompts = [datetime.fromisoformat(r['event.timestamp'].replace('Z', '+00:00')).timestamp()
                   for r in self.telemetry if r.get('event.name') == 'codex.user_prompt'
                   and r.get('conversation.id') == self.thread_id]
        if prompts:
            self.task_request_epoch = min(prompts)
            sends = [r for r in sends if datetime.fromisoformat(
                r['event.timestamp'].replace('Z', '+00:00')).timestamp() >= self.task_request_epoch]
            (self.output / 'astra-metering-boundary.json').write_text(json.dumps({
                'task_request_epoch': self.task_request_epoch, 'thread_id': self.thread_id,
                'boundary_source': 'native codex.user_prompt delivery'}))
        if not sends:
            raise RuntimeError('Ambiguous native request/usage pairing; preserved telemetry for review')
        usage = dict.fromkeys(('inputTokens', 'outputTokens', 'cachedInputTokens', 'reasoningOutputTokens'), 0)
        for completed in completions:
            if completed.get('model') != MODEL or completed.get('model_reasoning_effort') != 'high':
                raise RuntimeError('Native response did not confirm Astra/high')
            self.native_generations += 1
            emit({'event': 'native_response', 'generation': self.native_generations, 'telemetry': completed})
            for key, field in (('inputTokens', 'input_token_count'), ('outputTokens', 'output_token_count'),
                               ('cachedInputTokens', 'cached_token_count'), ('reasoningOutputTokens', 'reasoning_token_count')):
                usage[key] += int(completed[field])
        usage['totalTokens'] = usage['inputTokens'] + usage['outputTokens']
        for index, attempt in enumerate(sends):
            ok = attempt.get('success') in (True, 'true')
            emit({'event': 'model_attempt', 'attempt': index + 1,
                  'started_at_utc': attempt.get('event.timestamp'),
                  'elapsed_s': round(time.monotonic() - started, 6), 'status': 'response' if ok else 'error',
                  'error': None if ok else attempt.get('error', 'transport send not confirmed'),
                  'request_id': response_id if index == len(sends) - 1 else None,
                  'native_transport': attempt, 'scope': 'actual Codex transport request event'})
        emit({'result': {'message': {'tool_calls': calls, 'content': '\n'.join(final_text)},
            'finish_reason': 'tool_calls' if calls else 'stop', 'usage': usage_fields(usage),
            'metadata': {'request_id': response_id, 'response_model': MODEL, 'reasoning_effort': 'high',
                         'finish_reason': 'tool_calls' if calls else 'stop', 'tool_calls': calls,
                         'protocol': 'wsl_codex_native_dynamic_tools_v1', 'context_epoch': 0,
                         'native_model_calls': len(completions),
                         'agent_thread_id': self.thread_id}}})

    def close(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.server.shutdown()
        self.server.server_close()
        self.log.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    agent = None
    try:
        agent = Agent.__new__(Agent)
        agent.__init__(args.output, json.loads(sys.stdin.readline()))
        for line in sys.stdin:
            data = json.loads(line)
            if data.get('close'):
                break
            agent.decide(data)
    except Exception as exc:
        emit({'error': f'{type(exc).__name__}: {exc}'})
        raise
    finally:
        if agent and hasattr(agent, 'proc'):
            agent.close()


if __name__ == '__main__':
    main()
