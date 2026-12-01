"""RoboDojo tool host and immutable public observation snapshots."""
from functools import partial
from pathlib import Path
from types import SimpleNamespace
import io
import json
import threading
import numpy as np
from . import kinematics as kin
from .robot_backend import NativeRobotBackend
from .vision import rgb, calibration

CAMERAS = ('cam_head', 'cam_left_wrist', 'cam_right_wrist')
STATEFUL = frozenset({'move_pose', 'move_points', 'grip', 'home'})

def plain(value):
    if isinstance(value, dict): return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)): return [plain(v) for v in value]
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, np.generic): return value.item()
    return value

def png(image):
    from PIL import Image
    stream = io.BytesIO(); Image.fromarray(rgb(image)).save(stream, format='PNG')
    return stream.getvalue()

class Steps:
    def __init__(self, destination):
        self.root = Path(destination) / 'steps'; self.root.mkdir(parents=True, exist_ok=True)
        self.records = []
    def record(self, observation, status):
        index = len(self.records); folder = self.root / f'{index:04d}'; folder.mkdir()
        raw = observation['state']; public = {}; cameras = {}
        for arm in kin.ARMS:
            q = kin.joints(raw[f'{arm}_arm_joint_state']); wrist = kin.fk(arm, q)
            public[arm + '_joints'] = q.tolist(); public[arm + '_tcp'] = kin.tcp(wrist).tolist()
            public[arm + '_rotation'] = wrist[:3, :3].tolist()
            public[arm + '_opening'] = float(np.asarray(raw[f'{arm}_ee_joint_state']).ravel()[0])
        for camera in CAMERAS:
            meta = observation.get('vision', {}).get(camera, {})
            if meta.get('color') is None: continue
            pixels = rgb(meta['color']); (folder / (camera + '.png')).write_bytes(png(pixels))
            try:
                cameras[camera] = calibration(camera, meta, observation.get('image_state', raw), pixels.shape)
            except ValueError as exc:
                cameras[camera] = {'shape': list(pixels.shape[:2]), 'calibration_error': str(exc)}
        public.update(step=index, native_step=int(status.get('step', 0)),
                      task=str(observation.get('instruction', observation.get('instructions', ''))))
        record = dict(state=public, instruction=public['task'], cameras=cameras,
                      truncated=bool(status.get('over') or status.get('step', 0) >= status.get('step_limit', 2**31)))
        self.records.append(record)
        (folder / 'state.json').write_text(json.dumps(plain(record), indent=2))
        return index
    def index(self, step=-1):
        index = len(self.records) + int(step) if step < 0 else int(step)
        if not 0 <= index < len(self.records): raise IndexError('observation step not recorded')
        return index
    def record_at(self, step=-1): return self.records[self.index(step)]
    def artifact_path(self, name, step=-1):
        if name not in [c + '.png' for c in CAMERAS]: raise ValueError('only public RGB artifacts are accessible')
        return self.root / f'{self.index(step):04d}' / name
    def load_bytes(self, name, step=-1): return self.artifact_path(name, step).read_bytes()

class NativeToolkit:
    def __init__(self, env, sam3_client, out_dir, verdict=None, colour_only=True, *, group='A', backend=None):
        if not colour_only: raise ValueError('this host exposes RGB only')
        self.env = env; self.segmenter = None if group == 'B' else sam3_client
        self.cancelled = threading.Event(); self._lock = threading.Lock(); self._verdict = verdict
        self._primitives = SimpleNamespace(env=env, _check_cancelled=self.check_cancelled)
        self.backend = backend if backend is not None else NativeRobotBackend(self._primitives)
        start = {arm: self.backend.joints(env.get_obs()['state'], arm).copy() for arm in kin.ARMS}
        from manipisa_robodojo.point_executor import PointExecutor
        from manipisa_robodojo.execution_checks import ExecutionLimits
        limits = ExecutionLimits(tracking_stops=group not in ('C', 'E'), settling=group not in ('C', 'F'))
        executor = PointExecutor(self._primitives, start, Path(out_dir) / 'point-execution.jsonl', backend=self.backend, limits=limits)
        self._tools = dict(move_pose=executor.move_pose, move_points=executor.move_points,
                           grip=self.backend.grip, home=partial(self.backend.home, start))
        self.state = Steps(out_dir); self.state.record(env.get_obs(), self._status())
    def check_cancelled(self):
        if self.cancelled.is_set(): raise InterruptedError('episode cancelled')
    def _status(self):
        method = getattr(self.env, 'get_status', None)
        return dict(method()) if method else {}
    def execute_tool(self, name, arguments):
        if name == 'view_env_state': return self.state.record_at(arguments.get('step', -1))
        if name not in self._tools: raise ValueError('unknown robot primitive: ' + name)
        with self._lock:
            self.check_cancelled()
            try: payload = self._tools[name](**arguments)
            finally:
                # Even an error after partial motion must expose its fresh observation.
                index = self.state.record(self.env.get_obs(), self._status())
            return dict(step=index, state=self.state.record_at()['state'], log={'result': plain(payload)})
    def cancel_active_and_wait(self):
        self.cancelled.set()
        bridge = getattr(self.env, 'bridge', None)
        if bridge is not None: bridge.abandon()
    def close(self): self.cancelled.set()
    def conclude(self):
        if hasattr(self.env, 'conclude'): self.env.conclude()
    def solved(self): return bool(self._verdict()) if self._verdict else False
    def episode_over(self): return bool(getattr(self.env, 'episode_over', lambda: False)())

class NativeBackend:
    def __init__(self, toolkit): self.toolkit = toolkit
    def execute_tool(self, name, arguments): return self.toolkit.execute_tool(name, arguments)
    def artifact(self, name, step=-1): return self.toolkit.state.load_bytes(name, step)
    def env_steps(self): return int(self.toolkit._status().get('step', 0))
    def cancel(self): self.toolkit.cancel_active_and_wait()
    def close(self): self.toolkit.close()
    def conclude(self): self.toolkit.conclude()
    def solved(self): return self.toolkit.solved()
    def episode_over(self): return self.toolkit.episode_over()
