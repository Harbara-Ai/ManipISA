"""PandaOmron binding of ManipISA's ordered three-point pose interface.

Uses the benchmark's unmodified OSC_POSE controller and public robot pose.
No object poses, depth, task predicates, task-specific trajectories, or VLA.
"""
import numpy as np
from scipy.spatial.transform import Rotation

# Panda grip-site +Z is approach; +Y is signed jaw axis. ManipISA uses +X/+Y.
PANDA_TO_POINTS = np.array([[0., 0., -1.], [0., 1., 0.], [1., 0., 0.]])


def finite_vector(value, size, label):
    a = np.asarray(value, dtype=float)
    if a.shape != (size,) or not np.isfinite(a).all():
        raise ValueError(f'{label}: expected {size} finite numbers')
    return a


def pose_errors(target_pos, target_rot, actual_pos, actual_rot):
    delta = np.asarray(target_pos) - actual_pos
    rot = Rotation.from_matrix(target_rot @ actual_rot.T).as_rotvec()
    return delta, rot


def osc_command(target_pos, target_rot, actual_pos, actual_rot, origin_rot):
    """Convert a world pose error to the stock controller's base-frame delta."""
    delta, rot = pose_errors(target_pos, target_rot, actual_pos, actual_rot)
    # Bounded physical increments, independent of task, observed objects or score.
    delta *= min(1., .015 / max(float(np.linalg.norm(delta)), 1e-12))
    rot *= min(1., .10 / max(float(np.linalg.norm(rot)), 1e-12))
    return np.clip(origin_rot.T @ delta / .05, -1, 1), np.clip(origin_rot.T @ rot / .5, -1, 1)
