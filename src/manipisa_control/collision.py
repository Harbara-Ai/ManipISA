"""Sampled X5/table clearance; not mesh, self, inter-arm or object collision."""
import numpy as np
from . import kinematics as kin

TABLE_Z = .765
TABLE_X = (-.70, .70)
TABLE_Y = (-.60, .50)

def clearance_violations(arm, q, offset=kin.TCP_OFFSET):
    chain = kin.frames(arm, q)
    points = np.stack([t[:3, 3] for t in chain[1:]] + [kin.tcp(chain[-1], max(offset, kin.TIP_OFFSET))])
    over = ((points[:, 0] >= TABLE_X[0] - .03) & (points[:, 0] <= TABLE_X[1] + .03)
            & (points[:, 1] >= TABLE_Y[0] - .03) & (points[:, 1] <= TABLE_Y[1] + .03))
    clearance = np.array([.015] * 5 + [.002])
    labels = ['joint2', 'joint3', 'joint4', 'joint5', 'joint6', 'fingertips']
    return [label for label, bad in zip(labels, over & (points[:, 2] < TABLE_Z + clearance)) if bad]

def joint_path_clear(arm, start, goal, samples=10):
    a, b = kin.joints(start), kin.joints(goal)
    if samples < 1: raise ValueError('at least one collision sample required')
    return all(not clearance_violations(arm, a + t * (b - a))
               for t in np.arange(1, samples + 1) / samples)

def interpolate(start, waypoints, max_joint_step=.15):
    if not np.isfinite(max_joint_step) or max_joint_step <= 0:
        raise ValueError('positive joint step required')
    previous = kin.joints(start); result = []
    for value in waypoints:
        goal = kin.joints(value)
        count = max(1, int(np.ceil(np.max(np.abs(goal - previous)) / max_joint_step)))
        result.extend(previous + (goal - previous) * t for t in np.arange(1, count + 1) / count)
        previous = goal
    return result
