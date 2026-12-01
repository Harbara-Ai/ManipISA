"""Public robot facade, action accounting and RGB artifacts owned by ManipISA."""
from dataclasses import dataclass, field
import io
import numpy as np

class Record(dict):
    def __getattr__(self, key):
        try: return self[key]
        except KeyError as exc: raise AttributeError(key) from exc

def record(value):
    if isinstance(value, dict): return Record({k: record(v) for k, v in value.items()})
    if isinstance(value, list): return [record(v) for v in value]
    return value

@dataclass
class Call:
    tool: str
    kwargs: dict
    stateful: bool
    summary: dict = field(default_factory=dict)
    ok: bool = True
    error: str | None = None

class Ledger:
    def __init__(self): self.records = []
    def __len__(self): return len(self.records)
    def stateful_calls(self): return sum(r.stateful for r in self.records)
    def env_steps(self): return sum(r.summary.get('steps_used', 0) for r in self.records)

class RobotBase:
    CAMERAS = ()
    ON_MOTION_IMAGES = ()
    ABSENT_MEMBERS = frozenset({'done', 'world_map'})
    def __init__(self, backend, *, ledger=None, primitives='no-vla', group='A'):
        if primitives != 'no-vla': raise ValueError('this interface has no VLA primitives')
        self._backend = backend; self._ledger = ledger if ledger is not None else Ledger()
        self._motion_used = False; self._shows = []; self._group = group

    @property
    def done(self): raise AttributeError('task success belongs to the evaluator')

    def state(self, step=-1):
        result = self._backend.execute_tool('view_env_state', {'step': step})
        if result.get('error'): raise RuntimeError(result['error'])
        return self._state_from_envelope(result)

    def _state_from_envelope(self, envelope): return record(envelope.get('state', envelope))

    def _stateful(self, name, arguments, convert=lambda value: value):
        if self._motion_used: raise RuntimeError('One action per Python cell; inspect current images before another action')
        self._motion_used = True
        call = Call(name, arguments, True); self._ledger.records.append(call)
        try:
            envelope = self._backend.execute_tool(name, arguments)
            if envelope.get('error'): raise RuntimeError(envelope['error'])
            payload = envelope.get('log', {}).get('result', envelope)
            if payload.get('error'): raise RuntimeError(payload['error'])
            public = dict(payload)
            if self._group == 'G' and name in ('move_pose', 'move_points', 'home'):
                from manipisa_robodojo.feedback_ablation import HIDDEN
                public = {k: v for k, v in public.items() if k not in HIDDEN}
            call.summary = public
            return convert(record(public))
        except Exception as exc:
            call.ok = False; call.error = str(exc)
            raise

    def _summary_dict(self): return dict(self.state())
    def artifact(self, name, step=-1): return self._backend.artifact(name, step)
    def image(self, camera=None, step=-1):
        from PIL import Image
        camera = camera or self.CAMERAS[0]
        if camera not in self.CAMERAS: raise ValueError('unknown camera')
        return np.array(Image.open(io.BytesIO(self.artifact(camera + '.png', step))).convert('RGB'))
    def show(self, camera=None):
        names = self.CAMERAS if camera is None else (camera,)
        if any(name not in self.CAMERAS for name in names): raise ValueError('unknown camera')
        self._shows.extend(name + '.png' for name in names)
        return {'requested': list(names)}
    def _take_show_requests(self):
        requested, self._shows = self._shows, []
        return list(dict.fromkeys(requested))
    def _stop_episode(self, reason): self._backend.cancel()

class RoboDojoRobot(RobotBase):
    """RGB-only dual X5 interface. No task predicate or hidden scene state."""
    CAMERAS = ('cam_head', 'cam_left_wrist', 'cam_right_wrist')
    ON_MOTION_IMAGES = tuple(c + '.png' for c in CAMERAS)
    def move_points(self, p0, p1, back, arm='right', gripper=0, path='auto'):
        from manipisa_robodojo.point_geometry import pose_from_points
        pose_from_points(p0, p1, back)
        return self._stateful('move_points', dict(p0=list(p0), p1=list(p1), back=list(back), arm=arm, gripper=gripper, path=path))
    def move_to(self, xyz, arm='right', gripper=0, pitch=None, yaw=None, roll=None, path='auto'):
        return self._stateful('move_pose', dict(xyz=list(xyz), arm=arm, gripper=gripper,
                              pitch=pitch, yaw=yaw, roll=roll, path=path))
    move_pose = move_to
    def home(self, arm='both', **options): return self._stateful('home', dict(arm=arm, **options))
    def gripper(self, command, arm='right', opening=None):
        return self._stateful('grip', dict(arm=arm, gripper=command, opening=opening))
    def pose_points(self, arm='right', step=-1):
        from manipisa_robodojo.point_geometry import points_from_pose
        state = self.state(step)
        if arm not in ('left', 'right'): raise ValueError('unknown arm')
        return points_from_pose(state[arm + '_tcp'], state[arm + '_rotation'])
    def camera_meta(self, camera='cam_head', step=-1):
        return self._backend.toolkit.state.record_at(step)['cameras'][camera]
    def pixel_to_plane(self, row, col, z, camera='cam_head', step=-1):
        from manipisa_robodojo.point_geometry import camera_ray, at_height
        return at_height(*camera_ray(self.camera_meta(camera, step), row, col), z)
    def project_point(self, xyz, camera='cam_head', step=-1):
        from manipisa_robodojo.point_geometry import project
        return project(self.camera_meta(camera, step), xyz)
    def segment(self, text=None, point=None, camera='cam_head', step=-1, min_score=.2):
        if self._group == 'B': raise AttributeError('SAM disabled in group B')
        service = self._backend.toolkit.segmenter
        if service is None: raise RuntimeError('SAM service was not configured')
        result = service.segment(self.image(camera, step), text_prompt=text, point=point, min_score=min_score)
        return record(dict(found=result.found, mask=result.mask, box=result.box, score=result.score, reason=result.reason))
    def locate(self, text, *, height=None, camera='cam_head', cameras=None, step=-1, min_score=.2, voxel_m=.01):
        """Own RGB estimate: explicit plane intersection, or multi-view silhouette volume."""
        if height is None:
            from .vision import visual_hull
            views = []
            # Resolve -1 once so every view refers to one recorded observation.
            index = self._backend.toolkit.state.index(step)
            for name in cameras or self.CAMERAS:
                result = self.segment(text, camera=name, step=index, min_score=min_score)
                if result.found:
                    views.append(dict(camera=name, mask=result.mask, calibration=self.camera_meta(name, index)))
            return record(visual_hull(views, voxel_m=voxel_m))
        result = self.segment(text, camera=camera, step=step, min_score=min_score)
        if not result.found: return result
        rows, cols = np.nonzero(result.mask)
        rc = [float(rows.mean()), float(cols.mean())]
        return record(dict(found=True, centroid_rc=rc, xyz=self.pixel_to_plane(*rc, height, camera, step),
                           assumed_height_m=float(height), measurement='RGB mask plus assumed plane', score=result.score))
