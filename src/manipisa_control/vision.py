"""RGB observation utilities and direct, lazy official SAM3 integration."""
from dataclasses import dataclass
from contextlib import nullcontext
import hashlib
import os
from pathlib import Path
import threading
import numpy as np

@dataclass(frozen=True)
class Segmented:
    found: bool
    mask: object = None
    score: float | None = None
    box: object = None
    reason: str | None = None

def rgb(image):
    data = np.asarray(image)
    if data.ndim != 3 or data.shape[2] not in (3, 4) or min(data.shape[:2]) < 1:
        raise ValueError('H x W x RGB(A) image required')
    if not np.isfinite(data).all() or data.min() < 0 or data.max() > 255:
        raise ValueError('RGB values must be finite and within 0..255')
    return np.ascontiguousarray(data[:, :, :3], dtype=np.uint8)

def _array(value):
    if hasattr(value, 'detach'): value = value.detach().float().cpu().numpy()
    return np.asarray(value)

def select_top(masks, scores, boxes=None, min_score=.2):
    if not np.isfinite(min_score) or not 0 <= min_score <= 1: raise ValueError('score threshold must be in [0,1]')
    if masks is None or scores is None: return Segmented(False, reason='no candidates')
    confidence = _array(scores).ravel(); candidates = _array(masks)
    if not len(confidence) or not candidates.size: return Segmented(False, reason='no candidates')
    if candidates.ndim == 4 and candidates.shape[1] == 1: candidates = candidates[:, 0]
    if candidates.ndim == 2: candidates = candidates[None]
    if candidates.ndim != 3 or len(candidates) != len(confidence) or not np.isfinite(confidence).all():
        raise ValueError('invalid SAM candidate dimensions or scores')
    i = int(confidence.argmax()); score = float(confidence[i])
    if score < min_score: return Segmented(False, score=score, reason='confidence below threshold')
    mask = candidates[i] > 0
    if not mask.any(): return Segmented(False, score=score, reason='empty selected mask')
    rows, cols = np.nonzero(mask)
    box = [float(cols.min()), float(rows.min()), float(cols.max() + 1), float(rows.max() + 1)]
    if boxes is not None:
        values = _array(boxes)
        if values.shape != (len(confidence), 4) or not np.isfinite(values).all(): raise ValueError('invalid SAM boxes')
        box = values[i].astype(float).tolist()
    return Segmented(True, mask.copy(), score, box)

class LocalSam3:
    """Own adapter around the official SAM3 API. Loading never downloads weights.

    processor/model injection supports offline contract tests without torch.
    """
    def __init__(self, checkpoint=None, cuda_device=None, *, precision='auto', processor=None, model=None):
        if precision not in ('auto', 'float32', 'float16', 'bfloat16'):
            raise ValueError('SAM precision must be auto, float32, float16 or bfloat16')
        self._lock = threading.Lock(); self._features = None; self._digest = None
        self._context = nullcontext
        if processor is not None:
            self.processor, self.model = processor, model
            return
        path = Path(checkpoint or os.environ.get('SAM3_CHECKPOINT_PATH', '')).expanduser()
        if not path.is_file(): raise FileNotFoundError('Supply a local SAM3 checkpoint via --sam3-checkpoint or SAM3_CHECKPOINT_PATH')
        import torch
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model
        device = f'cuda:{0 if cuda_device is None else int(cuda_device)}'
        if not torch.cuda.is_available(): raise RuntimeError('Real SAM3 inference requires CUDA; offline tests inject a fixture')
        with torch.cuda.device(device):
            supports_bfloat16 = torch.cuda.is_bf16_supported()
        if precision == 'auto': precision = 'bfloat16' if supports_bfloat16 else 'float16'
        if precision == 'bfloat16' and not supports_bfloat16:
            raise ValueError('selected CUDA device does not support bfloat16; select auto, float16 or float32')
        self.model = build_sam3_image_model(device=device, checkpoint_path=str(path.resolve()),
                                          load_from_HF=False, enable_inst_interactivity=True)
        self.processor = Sam3Processor(self.model, device=device, confidence_threshold=0.)
        from contextlib import contextmanager
        @contextmanager
        def inference():
            dtype = torch.bfloat16 if precision == 'bfloat16' else torch.float16
            with torch.cuda.device(device), torch.inference_mode(), torch.autocast('cuda', dtype=dtype, enabled=precision != 'float32'): yield
        self._context = inference

    def segment(self, image, *, text_prompt=None, point=None, min_score=.2):
        pixels = rgb(image)
        text = text_prompt.strip() if isinstance(text_prompt, str) else ''
        if bool(text) == (point is not None): raise ValueError('supply exactly one text prompt or [row,col] point')
        if not np.isfinite(min_score) or not 0 <= min_score <= 1: raise ValueError('invalid score threshold')
        if point is not None:
            rc = np.asarray(point, float)
            if rc.shape != (2,) or not np.isfinite(rc).all() or np.any(rc < 0) or np.any(rc >= pixels.shape[:2]):
                raise ValueError('point lies outside the RGB image')
        digest = hashlib.sha256(str(pixels.shape).encode() + pixels.tobytes()).digest()
        from PIL import Image
        with self._lock, self._context():
            if self._digest != digest:
                self._features = self.processor.set_image(Image.fromarray(pixels))
                self._digest = digest
            # SAM prompt state is mutable; clear old text/box prompts between calls.
            if hasattr(self.processor, 'reset_all_prompts'):
                self.processor.reset_all_prompts(self._features)
            if text:
                result = self.processor.set_text_prompt(prompt=text, state=self._features)
                return select_top(result.get('masks'), result.get('scores'), result.get('boxes'), min_score)
            masks, scores, _ = self.model.predict_inst(
                self._features, point_coords=np.asarray([[rc[1], rc[0]]], np.float32),
                point_labels=np.ones(1, np.int64), multimask_output=True)
            return select_top(masks, scores, min_score=min_score)

_instances = {}
_instance_lock = threading.Lock()
def shared(checkpoint=None, cuda_device=None, *, precision='auto'):
    path = str(Path(checkpoint or os.environ.get('SAM3_CHECKPOINT_PATH', '')).expanduser().resolve())
    key = (path, cuda_device, precision, os.environ.get('CUDA_VISIBLE_DEVICES'))
    with _instance_lock:
        if key not in _instances: _instances[key] = LocalSam3(path, cuda_device, precision=precision)
        return _instances[key]

def calibration(camera, metadata, image_state, shape):
    """Use observation calibration, or the supplied X5 calibration at 640x480."""
    intrinsic = metadata.get('intrinsic_matrix')
    extrinsic = metadata.get('extrinsic_matrix', metadata.get('extrinsics_matrix'))
    source = 'observation'
    if intrinsic is None or extrinsic is None:
        if tuple(shape[:2]) != (480, 640):
            raise ValueError('explicit camera calibration required for non-640x480 RGB')
        from . import kinematics as kin
        if camera == 'cam_head':
            focal = 288.1325; transform = np.eye(4)
            from scipy.spatial.transform import Rotation
            transform[:3, :3] = Rotation.from_euler('x', 30, degrees=True).as_matrix()
            transform[:3, 3] = [0, -.41, 1.308]
        elif camera in ('cam_left_wrist', 'cam_right_wrist'):
            arm = camera.split('_')[1]; focal = 397.0413
            mount = np.array([[0, .5, -.8660254, .084842], [-1, 0, 0, 0],
                              [0, .8660254, .5, .05094], [0, 0, 0, 1]])
            wrist_pose = image_state.get(f'{arm}_ee_pose')
            if wrist_pose is not None:
                wrist = np.eye(4); wrist[:3, 3] = wrist_pose[:3]; wrist[:3, :3] = kin.rot_from_quat(wrist_pose[3:7])
            else: wrist = kin.fk(arm, image_state[f'{arm}_arm_joint_state'])
            transform = wrist @ mount
        else: raise ValueError('unknown camera requires explicit calibration')
        if intrinsic is None: intrinsic = [[focal, 0, 320], [0, focal, 240], [0, 0, 1]]
        if extrinsic is None: extrinsic = transform
        source = 'supplied-X5-calibration'
    return dict(intrinsic_matrix=np.asarray(intrinsic).tolist(), extrinsic_matrix=np.asarray(extrinsic).tolist(),
                shape=list(shape[:2]), calibration_source=source)

def visual_hull(views, *, bounds=((- .7, .7), (-.6, .5), (.765, 1.125)), voxel_m=.01):
    """Estimate an object's occupied volume from calibrated RGB silhouettes.

    No depth or simulator object state is read. All views must describe the same
    object at the same time. Occlusion, poor masks and voxel size limit accuracy.
    """
    if len(views) < 2: return {'found': False, 'reason': 'at least two calibrated masks or an explicit height are required'}
    box = np.asarray(bounds, float)
    if (box.shape != (3, 2) or not np.isfinite(box).all() or np.any(box[:, 1] <= box[:, 0])
            or not np.isfinite(voxel_m) or voxel_m <= 0): raise ValueError('invalid visual-hull bounds or resolution')
    counts = np.ceil((box[:, 1] - box[:, 0]) / voxel_m).astype(int)
    if np.prod(counts.astype(float)) > 1_000_000: raise ValueError('visual hull exceeds one million cells; coarsen voxel_m')
    coordinates = [box[i, 0] + (np.arange(counts[i]) + .5) * voxel_m for i in range(3)]
    points = np.stack(np.meshgrid(*coordinates, indexing='ij'), axis=-1).reshape(-1, 3)
    names = []
    for view in views:
        mask = np.asarray(view['mask'], bool)
        if mask.ndim != 2 or not mask.any(): return {'found': False, 'reason': 'empty object silhouette'}
        from manipisa_robodojo.point_geometry import camera_ray
        metadata = view['calibration']; camera_ray(metadata, 0, 0)
        transform = np.asarray(metadata['extrinsic_matrix'], float)
        intrinsic = np.asarray(metadata['intrinsic_matrix'], float)
        local = np.linalg.solve(transform, np.column_stack((points, np.ones(len(points)))).T).T[:, :3]
        depth = -local[:, 2]
        front = depth > 1e-9
        denominator = np.where(front, depth, 1.)
        cols = np.rint(intrinsic[0, 2] + intrinsic[0, 0] * local[:, 0] / denominator).astype(int)
        rows = np.rint(intrinsic[1, 2] - intrinsic[1, 1] * local[:, 1] / denominator).astype(int)
        inside = front & (cols >= 0) & (rows >= 0) & (cols < mask.shape[1]) & (rows < mask.shape[0])
        selected = np.flatnonzero(inside)
        points = points[selected[mask[rows[selected], cols[selected]]]]
        names.append(view.get('camera', str(len(names))))
        if not len(points): return {'found': False, 'reason': 'calibrated silhouettes have no consistent volume'}
    low = np.maximum(points.min(axis=0) - voxel_m / 2, box[:, 0])
    high = np.minimum(points.max(axis=0) + voxel_m / 2, box[:, 1])
    return dict(found=True, xyz=points.mean(axis=0).tolist(), bounds_world_m=np.stack((low, high), axis=1).tolist(),
                size_m=(high - low).tolist(), voxel_m=float(voxel_m), occupied_cells=len(points), cameras=names,
                measurement='RGB silhouette visual-hull estimate, not measured depth', task_success_verified=False)
