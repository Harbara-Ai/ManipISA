"""ARX-X5 FK and bounded full-pose IK, implemented with NumPy/SciPy.

Robot dimensions and fitted mounting transforms are fixed calibration data.
"""
from dataclasses import dataclass
import math
import numpy as np
from scipy.spatial.transform import Rotation

ARMS = ('left', 'right')
TCP_OFFSET = .145
TIP_OFFSET = .158
JOINT_LIMITS = ((-3.1, 3.1), (-.2, 3.1), (0., 3.1), (-1.75, 1.75), (-1.52, 1.52), (-3.1, 3.1))
BASES = {'left': ((-.3, -.45, .765), 1.5710982518),
         'right': ((.3, -.45, .765), 1.5710982518)}
_TRANSLATIONS = ((0, 0, .0605), (.02, 0, .04), (-.264, 0, 0),
                 (.245, 0, -.056), (.06775, .0005, -.0865), (.02895, 0, .0865))
_ROLLS = (0, 0, 3.1416, 0, 0, -3.1416)
_AXES = np.eye(3)[[2, 1, 1, 1, 2, 0]]

def joints(value):
    q = np.asarray(value, dtype=float)
    if q.shape != (6,) or not np.isfinite(q).all():
        raise ValueError('six finite joint angles in radians required')
    return q

def pose(value):
    t = np.asarray(value, dtype=float)
    if (t.shape != (4, 4) or not np.isfinite(t).all()
            or not np.allclose(t[3], [0, 0, 0, 1])
            or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(t[:3, :3]), 1, atol=1e-6)):
        raise ValueError('proper finite rigid 4x4 transform required')
    return t

def frames(arm, q):
    if arm not in ARMS:
        raise ValueError('arm must be left or right')
    q = joints(q)
    xyz, yaw = BASES[arm]
    rotation = Rotation.from_rotvec([0, 0, yaw]).as_matrix()
    translation = np.array(xyz)
    result = []
    for delta, roll, axis, angle in zip(_TRANSLATIONS, _ROLLS, _AXES, q):
        translation = translation + rotation @ delta
        rotation = rotation @ Rotation.from_rotvec([roll, 0, 0]).as_matrix()
        rotation = rotation @ Rotation.from_rotvec(axis * angle).as_matrix()
        t = np.eye(4); t[:3, :3] = rotation; t[:3, 3] = translation
        result.append(t)
    return result

def fk(arm, q):
    return frames(arm, q)[-1]

def tcp(wrist, offset=TCP_OFFSET):
    return np.asarray(wrist)[:3, 3] + np.asarray(wrist)[:3, 0] * offset

def quat_wxyz(rotation):
    return tuple(np.roll(Rotation.from_matrix(rotation).as_quat(canonical=True), 1))

def rot_from_quat(quaternion):
    q = np.asarray(quaternion, dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-12:
        raise ValueError('nonzero finite wxyz quaternion required')
    return Rotation.from_quat(np.roll(q, -1)).as_matrix()

def orientation(pitch, yaw, roll):
    angles_ = np.asarray([90 + yaw, pitch, roll], float)
    if not np.isfinite(angles_).all():
        raise ValueError('finite orientation angles required')
    return Rotation.from_euler('ZYX', angles_, degrees=True).as_matrix()

def angles(rotation):
    r = np.asarray(rotation)
    pitch = np.degrees(np.arcsin(np.clip(-r[2, 0], -1, 1)))
    if np.hypot(r[0, 0], r[1, 0]) < np.sin(np.deg2rad(1)):
        yaw, roll = np.degrees(np.arctan2(-r[1, 1], -r[0, 1])), 0.
    else:
        yaw = np.degrees(np.arctan2(r[1, 0], r[0, 0])) - 90
        roll = np.degrees(np.arctan2(r[2, 1], r[2, 2]))
    return float(pitch), float((yaw + 180) % 360 - 180), float((roll + 180) % 360 - 180)

def rotation_error(a, b):
    return float(np.degrees(Rotation.from_matrix(np.asarray(a).T @ b).magnitude()))

def jacobian(arm, q, offset=0.):
    chain = frames(arm, q)
    axes = np.stack([t[:3, :3] @ a for t, a in zip(chain, _AXES)])
    origins = np.stack([t[:3, 3] for t in chain])
    linear = np.cross(axes, tcp(chain[-1], offset) - origins)
    return np.concatenate((linear.T, axes.T)), chain[-1]

@dataclass(frozen=True)
class IKResult:
    q: tuple
    pos_err_m: float
    rot_err_deg: float
    ok: bool
    collides: bool

def clearance_violations(arm, q, offset=TCP_OFFSET):
    from .collision import clearance_violations as check
    return check(arm, q, offset)

def solve(arm, target, seed, *, offset=TCP_OFFSET, rot_weight=.2,
          pos_tol=.002, rot_tol_deg=1., iterations=150):
    """Joint-limited damped least squares with a fixed 0.02 damping factor."""
    target, initial = pose(target), joints(seed)
    if min(rot_weight, pos_tol, rot_tol_deg, iterations) <= 0:
        raise ValueError('positive solver weights, tolerances and iterations required')
    bounds = np.array(JOINT_LIMITS).T
    q = initial.copy()
    regularizer = .02**2 * np.eye(6)
    for _ in range(int(iterations)):
        derivative, end = jacobian(arm, q, offset)
        translation = target[:3, 3] - tcp(end, offset)
        rotation = Rotation.from_matrix(target[:3, :3] @ end[:3, :3].T).as_rotvec()
        if (np.linalg.norm(translation) < pos_tol * .25
                and np.degrees(np.linalg.norm(rotation)) < rot_tol_deg * .25):
            break
        derivative[3:] *= rot_weight
        error = np.r_[translation, rot_weight * rotation]
        update = derivative.T @ np.linalg.solve(derivative @ derivative.T + regularizer, error)
        length = np.linalg.norm(update)
        if length > .25:
            update *= .25 / length
        q = np.clip(q + update, *bounds)
    final = fk(arm, q)
    distance = float(np.linalg.norm(tcp(final, offset) - target[:3, 3]))
    angle = rotation_error(final[:3, :3], target[:3, :3])
    return IKResult(tuple(q), distance, angle,
                    distance <= pos_tol and angle <= rot_tol_deg,
                    bool(clearance_violations(arm, q, offset)))

def best_solution(arm, target, current, *, offset=TCP_OFFSET, extra_seeds=(), **options):
    current = joints(current)
    seeds = [current, *(joints(q) for q in extra_seeds)]
    for sign in (-1, 1):
        q = current.copy(); q[5] += sign * np.pi
        if JOINT_LIMITS[5][0] <= q[5] <= JOINT_LIMITS[5][1]: seeds.append(q)
    seeds.extend(current + np.random.default_rng(0).normal(0, .6, (6, 6)))
    results = [solve(arm, target, q, offset=offset, **options) for q in seeds]
    good = [r for r in results if r.ok and not r.collides]
    if good:
        return min(good, key=lambda r: np.dot([2, 2, 1.5, 1, 1, .5], np.abs(r.q - current)))
    return min(results, key=lambda r: (r.collides, r.pos_err_m + .1 * np.deg2rad(r.rot_err_deg)))

def slerp(a, b, fraction):
    delta = Rotation.from_matrix(np.asarray(a).T @ b).as_rotvec()
    return np.asarray(a) @ Rotation.from_rotvec(float(fraction) * delta).as_matrix()

def line_path(arm, start_q, target, *, offset=TCP_OFFSET, step_m=.02, step_deg=8.):
    target = pose(target)
    if step_m <= 0 or step_deg <= 0: raise ValueError('positive path spacing required')
    start = fk(arm, start_q); origin = tcp(start, offset)
    distance = np.linalg.norm(target[:3, 3] - origin)
    count = max(1, math.ceil(distance / step_m), math.ceil(rotation_error(start[:3, :3], target[:3, :3]) / step_deg))
    if count > 1000: return [], 'requested line exceeds planning horizon'
    current = joints(start_q); path = []
    for fraction in np.arange(1, count + 1) / count:
        goal = np.eye(4)
        goal[:3, 3] = origin + fraction * (target[:3, 3] - origin)
        goal[:3, :3] = slerp(start[:3, :3], target[:3, :3], fraction)
        result = solve(arm, goal, current, offset=offset)
        if not result.ok: return path, 'line contains unreachable pose'
        if result.collides: return path, 'line violates table clearance'
        if np.max(np.abs(result.q - current)) > .6: return path, 'line crosses a discontinuous IK branch'
        current = np.asarray(result.q); path.append(result.q)
    return path, None
