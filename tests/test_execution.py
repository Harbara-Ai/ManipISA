import tempfile
import unittest
from pathlib import Path

import numpy as np

from manipisa_robodojo.backend import IKSolution
from manipisa_robodojo.execution_checks import ExecutionLimits, PoseMeasurement, TrackingMonitor
from manipisa_robodojo.point_executor import PointExecutor
from manipisa_robodojo.point_geometry import pose_from_points, points_from_pose, camera_ray, project, at_height


class FixtureBackend:
    """Synthetic one-dimensional robot."""
    arms = ("left", "right")

    def __init__(self, ways=(0.1,), actual=None, budget=1000, reachable=True,
                 collides=False, line_error=None, joint_clear=True, rotation=None):
        self.ways = [np.array([x, 0, 0, 0, 0, 0], dtype=float) for x in ways]
        self.actual = actual
        self.budget = budget
        self.reachable, self.collides = reachable, collides
        self.line_error, self.joint_clear = line_error, joint_clear
        self.rotation = np.eye(3) if rotation is None else rotation
        self.state = np.zeros(6)
        self.actions = []
        self.targets = []
        self.cancellations = 0

    def observe(self): return self.state.copy()
    def joints(self, state, arm): return state
    def measured_pose(self, state, arm): return np.array([state[0], 0, 1]), self.rotation
    def angles(self, rotation): return (0., 0., 0.)
    def target_pose(self, arm, joints, xyz, pitch, yaw, roll):
        target = np.eye(4); target[:3, 3] = xyz
        return target
    def solve(self, arm, target, current, seed):
        self.targets.append(target.copy())
        return IKSolution(self.ways[-1] if self.ways else np.zeros(6), self.reachable, self.collides)
    def line_path(self, arm, current, target): return self.ways, self.line_error
    def joint_path_clear(self, arm, current, goal): return self.joint_clear
    def interpolate(self, current, waypoints): return list(waypoints)
    def command(self, gripper): return gripper
    def step(self, state, arm, joints, command):
        self.actions.append((arm, np.asarray(joints).tolist(), command))
        self.state = np.asarray(joints).copy()
        if self.actual is not None:
            self.state[0] = self.actual[min(len(self.actions)-1, len(self.actual)-1)] if isinstance(self.actual, list) else self.actual
        return self.state.copy(), {"count": len(self.actions)}
    def spent(self, status): return status.get("count", 0) >= self.budget
    def check_cancelled(self): self.cancellations += 1


def target_at(x):
    target = np.eye(4); target[:3, 3] = [x, 0, 1]
    return target


class GeometryTests(unittest.TestCase):
    def test_frame_roundtrips_and_endpoint_order(self):
        rng = np.random.default_rng(139)
        for _ in range(200):
            r, _ = np.linalg.qr(rng.normal(size=(3, 3)))
            r[:, 2] *= np.linalg.det(r)
            c = rng.normal(size=3)
            points = points_from_pose(c, r)
            pose = pose_from_points(**points)
            np.testing.assert_allclose(pose[:3, :3], r, atol=1e-12)
            np.testing.assert_allclose(pose[:3, 3], c, atol=1e-12)
            reverse = pose_from_points(points['p1'], points['p0'], points['back'])
            np.testing.assert_allclose(reverse[:3, :3], r @ np.diag([1, -1, -1]), atol=1e-12)

    def test_invalid_geometry(self):
        for args in [([0, 0, 0], [0, 0, 0], [-1, 0, 0]),
                     ([0, -.02, 0], [0, .02, 0], [0, 0, 0]),
                     ([0, -.02, 0], [0, .02, 0], [0, -.1, 0]),
                     ([float('nan'), 0, 0], [0, .02, 0], [-1, 0, 0])]:
            with self.assertRaises(ValueError): pose_from_points(*args)

    def test_camera_roundtrip(self):
        meta = dict(intrinsic_matrix=[[500, 0, 320], [0, 500, 240], [0, 0, 1]], extrinsic_matrix=np.eye(4))
        for row, col in [(190, 420), (240, 320), (-20, 800)]:
            origin, direction = camera_ray(meta, row, col)
            np.testing.assert_allclose(project(meta, at_height(origin, direction, -2)), [row, col], atol=1e-10)
        with self.assertRaises(ValueError): project(meta, [0, 0, 1])
        with self.assertRaises(ValueError): at_height([0, 0, 0], [1, 0, 0], 1)


class CheckTests(unittest.TestCase):
    def test_tracking_thresholds_and_reset(self):
        m = TrackingMonitor(ExecutionLimits())
        for value, expected in [(0.2, False), (.21, False), (.21, False), (.2, False),
                                (.21, False), (.21, False), (.21, True)]:
            self.assertEqual(m.observe([value], [0]), expected)
        self.assertFalse(TrackingMonitor(ExecutionLimits()).observe([.5], [0]))
        self.assertTrue(TrackingMonitor(ExecutionLimits()).observe([.50001], [0]))

    def test_pose_checks_include_orientation(self):
        rotation = np.diag([1, -1, -1])
        m = PoseMeasurement.compare([0, 0, 1], rotation, target_at(0))
        self.assertEqual(m.angle, 180)
        self.assertFalse(m.within(.005, 5))
        m = PoseMeasurement.compare([.005, 0, 1], np.eye(3), target_at(0))
        self.assertTrue(m.within(.005, 5))


class ControllerTests(unittest.TestCase):
    def run_case(self, backend, target=None, path='line', limits=None):
        with tempfile.TemporaryDirectory() as tmp:
            ex = PointExecutor(None, {'left': np.zeros(6), 'right': np.zeros(6)}, Path(tmp)/'trace.jsonl', backend=backend, limits=limits)
            result = ex.execute(target_at(.1) if target is None else target, 'right', 0, path)
        return result

    def test_exact_target_reaches_backend_unchanged(self):
        backend = FixtureBackend()
        target = target_at(.1)
        result = self.run_case(backend, target)
        self.assertEqual(result['status'], 'arrived')
        self.assertFalse(result['task_success_verified'])
        np.testing.assert_array_equal(backend.targets[0], target)

    def test_failed_ik_and_collision_never_act(self):
        for kw in ({'reachable': False}, {'collides': True}, {'line_error': 'blocked'}):
            backend = FixtureBackend(**kw)
            result = self.run_case(backend)
            self.assertEqual(result['status'], 'replan')
            self.assertEqual(backend.actions, [])

    def test_path_fallback_and_horizon(self):
        backend = FixtureBackend(line_error='line blocked')
        self.assertEqual(self.run_case(backend, path='auto')['path'], 'joint')
        backend = FixtureBackend(ways=[.1] * 76)
        self.assertEqual(self.run_case(backend)['status'], 'replan')
        self.assertEqual(backend.actions, [])

    def test_ablations_change_only_execution_phases(self):
        for tracking, settling, count in [(True, True, 1), (False, True, 15), (True, False, 1), (False, False, 3)]:
            backend = FixtureBackend(ways=[.7, .8, .9], actual=0)
            result = self.run_case(backend, target_at(.9), limits=ExecutionLimits(tracking_stops=tracking, settling=settling))
            self.assertEqual(len(backend.actions), count)
            self.assertFalse(result['reached'])
            self.assertAlmostEqual(result['dist_to_target_m'], .9)

    def test_budget_and_cancellation(self):
        backend = FixtureBackend(ways=[.1, .2, .3], actual=0, budget=2)
        result = self.run_case(backend)
        self.assertEqual(result['status'], 'budget_end')
        self.assertEqual(len(backend.actions), 2)
        self.assertEqual(backend.cancellations, 2)
        backend = FixtureBackend()
        def cancelled(): raise InterruptedError('cancelled')
        backend.check_cancelled = cancelled
        with self.assertRaises(InterruptedError): self.run_case(backend)
        self.assertEqual(backend.actions, [])

    def test_invalid_input_has_no_side_effect(self):
        backend = FixtureBackend()
        with self.assertRaises(ValueError): self.run_case(backend, np.zeros((3, 3)))
        self.assertEqual(backend.actions, [])
        self.assertEqual(backend.targets, [])


if __name__ == '__main__': unittest.main()
