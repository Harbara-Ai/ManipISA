import argparse
import base64
import hashlib
import io
import json
import os
import sys
import traceback
from pathlib import Path
from unittest.mock import patch

from task_catalog import BOWL_COUNTS, task_limits
from public_instruction import build_public_instruction


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--task', choices=task_limits(), required=True)
    parser.add_argument('--profile', choices=['demo_clean', 'demo_randomized'], required=True)
    args = parser.parse_args()
    wire = os.fdopen(os.dup(sys.stdout.fileno()), 'w', buffering=1, encoding='utf-8')
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())

    def reply(**data):
        wire.write(json.dumps(data, allow_nan=False) + '\n')

    import numpy as np
    import torch
    from PIL import Image
    from scipy.ndimage import label
    from scipy.spatial.transform import Rotation

    torch.cuda.init()
    torch.zeros(1, device='cuda')
    import curobo
    import mplib
    import sapien
    from scripts import eval_policy_xpolicylab as evaluator

    root = Path(__file__).resolve().parent
    pins = json.loads((root / 'source-manifest.json').read_text(encoding='utf-8-sig'))
    from portable_assets import verify_benchmark
    verify_benchmark(Path.cwd(),pins)
    task_name = args.task
    task_args, embodiment = evaluator.load_task_args({
        'task_name': task_name, 'task_config': args.profile, 'policy_name': 'ManipISA',
    })
    task_args['data_type']['depth'] = True
    env = evaluator.class_decorator(task_name)
    shader = sapien.render.set_camera_shader_dir
    try:
        with patch.object(sapien.render, 'set_camera_shader_dir', lambda name: shader('default' if name == 'rt' else name)):
            env.setup_demo(seed=args.seed, now_ep_num=0, is_test=True, eval_mode=True, **task_args)
    except evaluator.UnStableError:
        reply(ok=False, error='unstable_seed')
        return
    robot = env.robot
    arms = ('left', 'right')
    planned = {}
    next_plan = 0
    physics_ticks = 0
    timestep = float(env.scene.get_timestep())
    bowl_task = task_name in BOWL_COUNTS
    cameras = None
    success = bool(env.check_success())
    native_step = env.scene.step
    language = build_public_instruction(Path.cwd(), task_name, env, args.seed)

    class TaskComplete(Exception):
        pass

    def scored_step():
        nonlocal physics_ticks, success
        native_step()
        physics_ticks += 1
        if not bowl_task and env.check_success():
            success = True
            raise TaskComplete

    def proprioception():
        state = {}
        for arm in arms:
            joint = getattr(robot, f'{arm}_gripper')[0][0]
            parent = getattr(robot, f'{arm}_entity')
            index = parent.get_active_joints().index(joint)
            lower, upper = getattr(robot, f'{arm}_gripper_scale')
            position = float(np.clip((parent.get_qpos()[index] - lower) / (upper - lower), 0, 1))
            velocity = float(parent.get_qvel()[index] / (upper - lower))
            link = getattr(robot, f'{arm}_ee').get_child_link()
            pose = getattr(robot, f'get_{arm}_tcp_pose')()
            angular = np.asarray(link.get_angular_velocity())
            linear = np.asarray(link.get_linear_velocity()) + np.cross(angular, np.asarray(pose[:3]) - link.entity_pose.p)
            state[arm] = {'tcp': pose, 'jaw': position, 'jaw_speed': velocity,
                          'linear': linear.tolist(), 'angular': angular.tolist()}
        qpos = {arm: list(map(float, getattr(robot, f'get_{arm}_arm_jointState')()[:-1])) for arm in arms}
        return {'timestamp': physics_ticks * timestep, 'arms': state, 'qpos': qpos,
                'steps': env.take_action_cnt, 'task_success': success}

    def measure_bowls(camera):
        depth = camera['depth'] / 1000.0
        v, u = np.indices(depth.shape)
        k = camera['intrinsic_cv']
        view = np.stack(((u - k[0, 2]) * depth / k[0, 0], (v - k[1, 2]) * depth / k[1, 1], depth), axis=-1)
        extrinsic = camera['extrinsic_cv']
        xyz = (view - extrinsic[:3, 3]) @ extrinsic[:3, :3]
        red, green, blue = camera['rgb'].astype(np.int16).transpose(2, 0, 1)
        valid = (depth > 0.15) & (depth < 1.3) & (xyz[..., 2] > 0.73) & (xyz[..., 2] < 1.25)
        groups, count = label(valid & (blue - red > 12) & (green - red > 8))
        found = []
        for index in range(1, count + 1):
            mask = groups == index
            points = xyz[mask]
            # Thin disconnected highlights on the same rim do not form their own bowl.
            if len(points) < 400:
                continue
            xy = (np.percentile(points[:, :2], 4, axis=0) + np.percentile(points[:, :2], 96, axis=0)) / 2
            radius = float(np.percentile(np.linalg.norm(points[:, :2] - xy, axis=1), 93))
            if not 0.023 < radius < 0.10:
                continue
            found.append({'pixel': [round(float(np.median(u[mask]))), round(float(np.median(v[mask])))],
                          'center_xy': np.round(xy, 4).tolist(), 'radius': round(radius, 4),
                          'rim_z': round(float(np.percentile(points[:, 2], 96)), 4), 'pixels': len(points)})
        return sorted(found, key=lambda item: item['center_xy'][0])

    def observe():
        nonlocal cameras
        cameras = env.get_obs()['observation']
        images = {}
        for name in evaluator.CAMERA_NAME_MAP:
            buf = io.BytesIO()
            Image.fromarray(cameras[name]['rgb']).save(buf, format='PNG')
            images[name] = base64.b64encode(buf.getvalue()).decode('ascii')
        return {'images': images, 'regions': measure_bowls(cameras['head_camera']) if bowl_task else [], **proprioception()}

    def sample_pixels(request):
        camera = cameras[request['camera']]
        points = request['points']
        if not 1 <= len(points) <= 16:
            raise ValueError('Request one to sixteen image pixels')
        depth = camera['depth']
        inverse_intrinsic = np.linalg.inv(camera['intrinsic_cv'])
        extrinsic = camera['extrinsic_cv']
        samples = []
        for point in points:
            if len(point) != 2 or any(type(coord) is not int for coord in point):
                raise ValueError('Image pixels must be integer [u, v] pairs')
            u, v = point
            if not (0 <= v < depth.shape[0] and 0 <= u < depth.shape[1]):
                raise ValueError(f'Pixel outside camera image: {point}')
            distance = float(depth[v, u]) / 1000.0
            world = None
            if np.isfinite(distance) and .03 <= distance <= 3.0:
                xyz = extrinsic[:3, :3].T @ (inverse_intrinsic @ [u, v, 1] * distance - extrinsic[:3, 3])
                world = np.round(xyz, 4).tolist()
            samples.append({'pixel': point, 'xyz': world})
        return {'camera': request['camera'], 'samples': samples}

    def prepare(request):
        arm = request['arm']
        if request['kind'] == 'grip':
            current = getattr(robot, f'get_{arm}_gripper_val')()
            return getattr(robot, f'{arm}_plan_grippers')(current, request['target'])
        pose = request['pose']
        orientation = Rotation.from_quat(pose[4:] + pose[3:4])
        end_link_target = (np.asarray(pose[:3]) - orientation.apply([0.12, 0, 0])).tolist() + pose[3:]
        return getattr(robot, f'{arm}_plan_path')(end_link_target, constraint_pose=request.get('constraint'))

    def dispatch(request):
        nonlocal next_plan, physics_ticks
        method = request['method']
        if method == 'state':
            return proprioception()
        if method == 'observe':
            return observe()
        if method == 'sample_pixels':
            return sample_pixels(request)
        if method == 'score':
            return {'success': bool(env.check_success()) if bowl_task else success, 'steps': env.take_action_cnt,
                    'step_limit': env.step_lim, 'physics_ticks': physics_ticks}
        if method == 'prepare':
            if env.take_action_cnt >= env.step_lim:
                return {'ready': False, 'status': 'native_action_budget_exhausted'}
            if success and not bowl_task:
                return {'ready': False, 'status': 'task_already_succeeded'}
            trajectory = prepare(request)
            if request['kind'] == 'move' and trajectory['status'] != 'Success':
                return {'ready': False, 'status': str(trajectory['status'])}
            next_plan += 1
            planned[next_plan] = (request['arm'], request['kind'], trajectory)
            return {'ready': True, 'plan_id': next_plan}
        if method == 'discard':
            for plan_id in request['plans']:
                planned.pop(plan_id, None)
            return {'discarded': True}
        if method == 'settle':
            if not success or bowl_task:
                try:
                    for _ in range(12):
                        scored_step()
                except TaskComplete:
                    pass
            return proprioception()
        if method == 'execute':
            ids = request['plans']
            if not ids or len(ids) != len(set(ids)) or any(i not in planned for i in ids) or env.take_action_cnt >= env.step_lim:
                raise RuntimeError('No prepared trajectory or action budget exhausted')
            controls = {f'{side}_{channel}': None for side in arms for channel in ('arm', 'gripper')}
            for plan_id in ids:
                arm, kind, trajectory = planned.pop(plan_id)
                key = f'{arm}_{"arm" if kind == "move" else "gripper"}'
                if controls[key] is not None:
                    raise ValueError('Two trajectories target the same control channel')
                controls[key] = trajectory
            try:
                with patch.object(env.scene, 'step', scored_step):
                    env.take_dense_action(controls, save_freq=None)
            except TaskComplete:
                pass
            env.take_action_cnt += 1
            return proprioception()
        raise ValueError(f'Unknown method {method}')

    try:
        reply(ok=True, result={'simulator': str(Path.cwd()), 'evaluator': evaluator.__file__,
                               'packages': {'sapien': sapien.__file__, 'curobo': curobo.__file__, 'mplib': mplib.__file__},
                               'pins': pins, 'embodiment': embodiment, 'step_limit': env.step_lim,
                               'task': task_name,
                               'task_source_sha256': hashlib.sha256(Path(f'envs/{task_name}.py').read_bytes()).hexdigest(),
                               'public_language': language,
                               'control_period_s': timestep, 'clock': 'physics_ticks_times_control_period',
                               'profile': args.profile, 'seed': args.seed})
        for line in sys.stdin:
            try:
                reply(ok=True, result=dispatch(json.loads(line)))
            except Exception as exc:
                traceback.print_exc(file=sys.stderr)
                reply(ok=False, error=f'{type(exc).__name__}: {exc}')
    finally:
        env.close_env(clear_cache=True)


if __name__ == '__main__':
    main()
