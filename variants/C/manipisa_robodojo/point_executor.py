"""Plan, track, settle and measure one requested target.

The controller consumes robot services through RobotBackend. Geometric checks
and phase transitions do not call a language model.
"""
from dataclasses import dataclass, field
import json
from pathlib import Path

import numpy as np

from .backend import RobotBackend
from .execution_checks import ExecutionLimits, PoseMeasurement, TrackingMonitor
from .point_geometry import pose_from_points


@dataclass
class _Plan:
    waypoints: list = field(default_factory=list)
    path: str | None = None
    error: str | None = None


class PointExecutor:
    def __init__(self, primitives, start_joints, trace_path, *,
                 backend: RobotBackend | None = None, limits: ExecutionLimits | None = None):
        if backend is None:
            from manipisa_control.robot_backend import NativeRobotBackend
            backend = NativeRobotBackend(primitives)
        self.backend = backend
        self.start = start_joints
        self.trace_path = Path(trace_path)
        self.limits = limits if limits is not None else ExecutionLimits(tracking_stops=False, settling=False)

    def move_points(self, p0, p1, back, arm="right", gripper=0, path="auto"):
        pose = pose_from_points(p0, p1, back)
        return self.execute(pose, arm, gripper, path)

    def move_pose(self, xyz, arm="right", gripper=0, pitch=None, yaw=None, roll=None, path="auto"):
        if arm not in self.backend.arms:
            raise ValueError("arm must be left or right")
        current = self.backend.joints(self.backend.observe(), arm)
        pose = self.backend.target_pose(arm, current, xyz, pitch, yaw, roll)
        return self.execute(pose, arm, gripper, path)

    def _plan(self, arm, target, current, path):
        backend = self.backend
        solution = backend.solve(arm, target, current, self.start[arm])
        if not solution.reachable or solution.collides:
            return _Plan(error="exact pose unreachable or table clearance failed")
        plan = _Plan()
        if path != "joint":
            raw, reason = backend.line_path(arm, current, target)
            if reason is None:
                plan = _Plan(backend.interpolate(current, raw), "line")
            elif path == "line":
                return _Plan(error=reason)
        if path == "joint" or plan.path is None:
            if not backend.joint_path_clear(arm, current, solution.joints):
                return _Plan(error="joint path table clearance failed")
            plan = _Plan(backend.interpolate(current, [solution.joints]), "joint")
        if len(plan.waypoints) > self.limits.max_motion_steps:
            plan.waypoints = []
            plan.error = (f"target needs more than {self.limits.max_motion_steps} motion steps; "
                          "choose an intermediate pose")
        return plan

    def _measurement(self, state, arm, target):
        xyz, rotation = self.backend.measured_pose(state, arm)
        return PoseMeasurement.compare(xyz, rotation, target)

    def _step(self, state, arm, waypoint, command, result):
        self.backend.check_cancelled()
        state, status = self.backend.step(state, arm, waypoint, command)
        result["steps_used"] += 1
        return state, status

    def _run(self, plan, state, arm, target, command, result):
        monitor = TrackingMonitor(self.limits)
        status = {}
        for waypoint in plan.waypoints:
            state, status = self._step(state, arm, waypoint, command, result)
            if self.limits.tracking_stops and monitor.observe(self.backend.joints(state, arm), waypoint):
                result.update(status="replan", blocked="joint tracking deviation; inspect new images")
                return state
            if self.backend.spent(status):
                result["status"] = "budget_end"
                return state
        if not plan.waypoints:
            return state
        if self.limits.settling:
            for _ in range(self.limits.max_settling_steps):
                sample = self._measurement(state, arm, target)
                if sample.within(self.limits.settle_distance_m, self.limits.settle_angle_deg):
                    break
                if self.backend.spent(status):
                    break
                state, status = self._step(state, arm, plan.waypoints[-1], command, result)
        # A completed trajectory is classified only after measuring the final pose.
        result["status"] = "measuring"
        return state

    def execute(self, target, arm, gripper, path):
        target = np.asarray(target, dtype=float)
        if arm not in self.backend.arms or path not in ("auto", "line", "joint") or gripper not in (-1, 0, 1):
            raise ValueError("invalid arm, path, or signed gripper command")
        if target.shape != (4, 4) or not np.isfinite(target).all():
            raise ValueError("finite target pose required")
        state = self.backend.observe()
        current = self.backend.joints(state, arm)
        start_xyz, _ = self.backend.measured_pose(state, arm)
        result = {"arm": arm, "target_xyz": target[:3, 3].tolist(),
                  "start_xyz": np.asarray(start_xyz).tolist(), "steps_used": 0,
                  "reached": False, "status": "planning", "ordered_pose": True,
                  "task_success_verified": False,
                  "target_angles": self._angles(target[:3, :3])}
        plan = self._plan(arm, target, current, path)
        result.update(path=plan.path, ik_error=plan.error)
        if plan.error is not None:
            result["status"] = "replan"
        state = self._run(plan, state, arm, target, self.backend.command(gripper), result)
        final = self._measurement(state, arm, target)
        reached = bool(final.within(self.limits.arrival_distance_m, self.limits.arrival_angle_deg))
        result.update(final_xyz=final.xyz.tolist(), final_angles=self._angles(final.rotation),
                      dist_to_target_m=final.distance, orientation_error_deg=final.angle,
                      remaining_translation_world_m=final.residual.tolist(), reached=reached)
        if result["status"] == "measuring":
            result["status"] = "arrived" if reached else "replan"
            if not reached:
                result["blocked"] = "arrival mismatch; inspect current images before another action"
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        with self.trace_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"target_pose": target.tolist(), **result}) + "\n")
        return result

    def _angles(self, rotation):
        return dict(zip(("pitch", "yaw", "roll"), self.backend.angles(rotation)))
