"""Synchronous runtime: the host advances physics with step(), independent of Agent calls."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, replace
import math
import numbers
from uuid import uuid4

import numpy as np
from scipy.optimize import linprog
from scipy.spatial.transform import Rotation

from .adapters.base import Adapter
from .evidence import evaluate_goal
from .feedback import summarize_feedback
from .types import (
    AdapterError, Evidence, ExecutionReport, Instruction, Mode, PreparedTask,
    StateSnapshot, Status, TERMINAL, Truth, validate_instruction,
    ContactGoal, GraspGoal, GraspHoldGoal, GoalCheck, WrenchGoal, json_safe,
)


class _PreparationRejected(AdapterError):
    """Carry the checked public evidence into a rejected submission report."""
    def __init__(self, reason, detail, *, evidence, goal):
        super().__init__(reason, detail)
        self.evidence = evidence
        self.goal = goal


@dataclass
class _Call:
    instruction: Instruction
    prepared: PreparedTask
    started: float
    report: ExecutionReport
    satisfied_since: float | None = None
    commanded: bool = False
    path: _LinePath | None = None
    delivered_at: float | None = None


class _LinePath:
    """One immutable geometric anchor and persistent, tracking-gated reference."""

    def __init__(self, command, state, period):
        self.contract = command.path
        self.goal = command.goal
        pose = state.frames[self.contract.tcp_frame]
        self.start_position = np.asarray(pose.position, dtype=float)
        self.delta = np.asarray(self.goal.position, dtype=float) - self.start_position
        self.length = float(np.linalg.norm(self.delta))
        self.start_rotation = self.rotation(pose.orientation_wxyz)
        end_rotation = self.rotation(self.goal.orientation_wxyz)
        self.rotvec = (self.start_rotation.inv() * end_rotation).as_rotvec()
        self.angle = float(np.linalg.norm(self.rotvec))
        if self.contract.orientation_policy == 'hold':
            if self.angle > self.goal.orientation_tolerance:
                raise AdapterError('INVALID_ARGUMENT', 'Hold orientation conflicts with the endpoint orientation tolerance')
            self.rotvec = np.zeros(3)
            self.angle = 0.
        self.period = period
        self.reference_u = self.actual_u = self.best_u = 0.
        self.last_progress = self.started = pose.timestamp
        self.last_pose, self.last_stamp = pose, pose.timestamp
        self.last_command_stamp = None
        self.position_error = self.orientation_error = 0.
        self.linear_speed = self.angular_speed = 0.
        self.peak_position_error = self.peak_orientation_error = 0.
        self.peak_linear_speed = self.peak_angular_speed = 0.
        self.reference_v = self.reference_a = self.reference_j = 0.
        self.phase = 'CRUISE'
        self.recovery_started = self.stable_since = None
        self.overspeed_since = None
        self.recovery_count = 0
        self.paused_progress_time = 0.
        self.endpoint_reached = False
        self.observation_valid = True
        self.violations = []
        self.overspeed_samples = []
        self.fatal_reason = self.fatal_detail = None
        self.reference_segment = None
        dimensions = [(self.length, self.contract.max_linear_speed,
                       self.contract.max_linear_acceleration, self.contract.max_linear_jerk),
                      (self.angle, self.contract.max_angular_speed,
                       self.contract.max_angular_acceleration, self.contract.max_angular_jerk)]
        moving = [d for d in dimensions if d[0] > 1e-12]
        self.v_limit = min((v / d for d, v, a, j in moving), default=1.)
        self.a_limit = min((a / d for d, v, a, j in moving), default=1.)
        self.j_limit = min((j / d for d, v, a, j in moving), default=1.)
        self.lead = min([1.] + ([self.contract.tracking_position_tolerance / self.length]
                               if self.length > 1e-12 else [])
                       + ([self.contract.tracking_orientation_tolerance / self.angle]
                          if self.angle > 1e-12 else []))
        # A terminal stop in every plan makes a stationary tracking boundary
        # reachable without clipping position, velocity or acceleration.
        self.horizon = max(24, math.ceil((2 * self.v_limit / self.a_limit
                                         + 4 * self.a_limit / self.j_limit) / self.period))
        self._governor_matrices = None
        # Keep spatial braking room as well as velocity headroom. Normal plans
        # stop inside the tracking envelope; disturbances may use the reserved
        # part only while braking, without changing the accepted envelope.
        self.tracking_reserve_fraction = .2
        self.tracking_braking = False
        self.tracking_brake_count = 0
        self.position_progress = self.rotation_progress = 0.
        self.ik_started = self.ik_last_stamp = None
        self.ik_available = False
        self.ik_failure_count = 0
        self.join = None

    def _tracking_stop(self, fraction=1.):
        bounds = [1.]
        if self.length > 1e-12:
            bounds.append(self.position_progress + fraction * self.contract.tracking_position_tolerance / self.length)
        if self.angle > 1e-12:
            bounds.append(self.rotation_progress + fraction * self.contract.tracking_orientation_tolerance / self.angle)
        return min(bounds)

    @property
    def recovering(self):
        return self.phase in ('BRAKING', 'SETTLING', 'IK_BRAKING', 'IK_WAITING', 'IK_REJOIN')

    @property
    def ik_paused(self):
        return self.phase in ('IK_BRAKING', 'IK_WAITING', 'IK_REJOIN')

    def execution_feedback(self, status, stamp):
        """Consume one fresh backend result; queries cannot restart a deadline."""
        if self.ik_last_stamp is not None and stamp <= self.ik_last_stamp:
            return
        self.ik_last_stamp = stamp
        self.ik_available = status in ('ACCEPTED', 'NORMALIZED', 'PROBE_ACCEPTED')
        if status != 'SOLVER_FAILED':
            return
        self.ik_failure_count += 1
        if self.phase == 'IK_REJOIN':
            self.fail('PATH_IK_RECOVERY_FAILED', 'IK failed again during bounded rejoin')
        elif not self.ik_paused:
            was_recovering = self.recovering
            self.phase = 'IK_BRAKING'
            self.ik_started = self.recovery_started if was_recovering and self.recovery_started is not None else stamp
            self.stable_since = None
            if not was_recovering:
                self.recovery_count += 1

    def _inspect_ik_pause(self, pose, position, actual_rotation):
        if self._tracking_stop() < self.reference_u - 1e-9:
            self.fail('PATH_IK_RECOVERY_FAILED', 'Paused reference is outside the retained hard tracking envelope')
            return
        if self.phase == 'IK_BRAKING' and self.stopped:
            self.phase = 'IK_WAITING'
            self.stable_since = None
        slow = (self.linear_speed <= self.contract.max_linear_speed * self.contract.recovery_speed_fraction + 1e-5
                and self.angular_speed <= self.contract.max_angular_speed * self.contract.recovery_speed_fraction + 1e-5)
        if self.phase == 'IK_WAITING':
            if self.ik_available and slow:
                if self.stable_since is None:
                    self.stable_since = pose.timestamp
                if pose.timestamp - self.stable_since + 1e-9 >= self.contract.recovery_stable_s:
                    if self.actual_u > self.reference_u + 1e-8:
                        self.fail('PATH_IK_RECOVERY_FAILED', 'Actual progress passed the paused reference; no forward rejoin')
                    else:
                        self.join = _PathRejoin(self)
                        self.phase = 'IK_REJOIN'
            else:
                self.stable_since = None
        elif self.phase == 'IK_REJOIN' and self.join.stopped:
            gate = (self.contract.recovery_position_tolerance if self.contract.recovery_position_tolerance is not None
                    else self.contract.tracking_position_tolerance * self.contract.recovery_tracking_fraction)
            xyz, quat = self.reference_pose(self.reference_u)
            stable = (np.linalg.norm(position - xyz) <= gate
                      and (self.rotation(quat).inv() * actual_rotation).magnitude()
                          <= self.contract.tracking_orientation_tolerance * self.contract.recovery_tracking_fraction)
            if self.join.reference_u >= self.reference_u - 1e-9 and self.ik_available and slow and stable:
                self.phase = 'LOW_SPEED'
                self.join = None
                self.stable_since = None
        if self.ik_paused and self.fatal_reason is None and pose.timestamp - self.ik_started + 1e-9 >= self.contract.recovery_timeout_s:
            self.fail('PATH_IK_RECOVERY_FAILED', 'IK pause/rejoin did not complete before the unchanged recovery deadline')

    @property
    def stopped(self):
        return abs(self.reference_v) <= 1e-8 and abs(self.reference_a) <= 1e-8

    @property
    def ready(self):
        return self.reference_u >= 1. - 1e-9 and self.stopped and not self.recovering

    def invalidate_observation(self, detail):
        self.observation_valid = False
        self.endpoint_reached = None
        self.fatal_reason, self.fatal_detail = 'EVIDENCE_UNAVAILABLE', detail

    def fail(self, reason, detail):
        self.fatal_reason, self.fatal_detail = reason, detail

    def _violation(self, kind, stamp, **values):
        self.violations.append({'kind': kind, 'timestamp': stamp, **values})

    def _advance_reference(self):
        """Receding-horizon, piecewise constant jerk on the *same* scalar path.

        Variables per interval are (u, v*dt, a*dt^2, j*dt^3). Bernstein
        coefficients bound velocity throughout each interval, not just at its
        endpoints. Acceleration is linear, so its endpoint bounds suffice.
        Only the first interval is emitted; no adapter hold/cancel is involved.
        """
        if self.phase in ('IK_WAITING', 'IK_REJOIN'):
            self.reference_segment = {'start_progress': self.reference_u, 'start_velocity': 0.,
                'start_acceleration': 0., 'jerk': 0., 'duration_s': self.period}
            self.reference_j = 0.
            if self.phase == 'IK_REJOIN':
                self.join.advance()
            return
        if self.length <= 1e-12 and self.angle <= 1e-12:
            self.reference_u = 1.
            return
        n, dt = self.horizon, self.period
        if self._governor_matrices is None:
            eq = np.zeros((3 * n + 2, 4 * n))
            ub = np.zeros((2 * n, 4 * n))
            for i in range(n):
                k = 4 * i
                eq[3*i, k:k+4] = (1., 0., 0., -1/6)
                eq[3*i+1, k:k+4] = (0., 1., 0., -.5)
                eq[3*i+2, k:k+4] = (0., 0., 1., -1.)
                if i:
                    eq[3*i, k-4:k] = (-1., -1., -.5, 0.)
                    eq[3*i+1, k-4:k] = (0., -1., -1., 0.)
                    eq[3*i+2, k-4:k] = (0., 0., -1., 0.)
                    ub[2*i, k-3:k-1] = (1., .5)
                    ub[2*i+1, k-3:k-1] = (-1., -.5)
            eq[-2, -3], eq[-1, -2] = 1., 1.
            self._governor_matrices = eq, ub
        eq, ub = self._governor_matrices
        p, w, b = self.reference_u, self.reference_v * dt, self.reference_a * dt**2
        cap = self.v_limit * (self.contract.recovery_speed_fraction if self.phase == 'LOW_SPEED'
                              else self.contract.cruise_speed_fraction) * dt
        stop = self._tracking_stop()
        # An unexpected backwards displacement may remove all feasible braking
        # room. Never conceal this by re-anchoring or snapping to actual pose.
        if stop < p - 1e-9 or not -1e-9 <= w + .5*b <= cap + 1e-9:
            raise AdapterError('PATH_RECOVERY_FAILED' if self.recovering else 'PATH_TRACKING_INFEASIBLE',
                               'No bounded reference continuation inside the tracking lead')
        rhs = np.zeros(3 * n + 2)
        rhs[:3] = (p + w + .5*b, w + b, b)
        upper = np.tile((cap, 0.), n)
        upper[:2] = (cap - w - .5*b, w + .5*b)
        def solve(boundary, braking):
            if boundary < p - 1e-9:
                return None
            bounds = [(p, max(p, boundary)), (0., cap),
                      (-self.a_limit * dt**2, self.a_limit * dt**2),
                      (-self.j_limit * dt**3, self.j_limit * dt**3)] * n
            objective = np.tile((1. if braking else -1., 0., 0., 0.), n)
            return linprog(objective, A_ub=ub, b_ub=upper, A_eq=eq, b_eq=rhs,
                           bounds=bounds, method='highs', options={
                               'primal_feasibility_tolerance': 1e-9,
                               'dual_feasibility_tolerance': 1e-9})

        normal_stop = self._tracking_stop(1. - self.tracking_reserve_fraction)
        solution = solve(stop if self.recovering else normal_stop, self.recovering)
        tracking_braking = not self.recovering and (solution is None or not solution.success)
        if tracking_braking:
            # A smaller soft boundary is not a fault. Use the retained spatial
            # reserve for an acceleration/jerk-bounded stop on this same path.
            solution = solve(stop, True)
        if tracking_braking and not self.tracking_braking:
            self.tracking_brake_count += 1
        self.tracking_braking = tracking_braking
        if solution is None or not solution.success:
            raise AdapterError('PATH_RECOVERY_FAILED' if self.recovering else 'PATH_TRACKING_INFEASIBLE',
                               'No acceleration/jerk-bounded continuation inside the hard tracking envelope')
        end, velocity, acceleration, jerk = solution.x[:4]
        self.reference_segment = {'start_progress': p, 'start_velocity': w / dt,
            'start_acceleration': b / dt**2, 'jerk': jerk / dt**3, 'duration_s': dt}
        self.reference_u = float(end)
        self.reference_v, self.reference_a, self.reference_j = float(velocity/dt), float(acceleration/dt**2), float(jerk/dt**3)

    @staticmethod
    def rotation(wxyz):
        return Rotation.from_quat(np.asarray(wxyz)[[1, 2, 3, 0]])

    def reference_pose(self, u):
        position = self.start_position + self.delta * u
        orientation = (self.start_rotation * Rotation.from_rotvec(self.rotvec * u)).as_quat()[[3, 0, 1, 2]]
        return tuple(float(v) for v in position), tuple(float(v) for v in orientation)

    def inspect(self, state, endpoint_satisfied):
        pose = state.frames[self.contract.tcp_frame]
        self.endpoint_reached = endpoint_satisfied
        if (pose.timestamp < self.last_stamp or
                state.timestamp > self.last_stamp + 1e-9 and pose.timestamp <= self.last_stamp):
            self.invalidate_observation('TCP observation did not advance with the control clock')
            return {'path_observation': Evidence(Truth.UNKNOWN, state.timestamp, 'runtime_fixed_cartesian_path',
                                                 self.fatal_detail, 'EVIDENCE_UNAVAILABLE')}
        fresh = pose.timestamp > self.last_stamp
        actual_rotation = self.rotation(pose.orientation_wxyz)
        position = np.asarray(pose.position, dtype=float)
        relative = (self.start_rotation.inv() * actual_rotation).as_rotvec()
        magnitude = float(np.linalg.norm(relative))
        if magnitude > 1e-12:
            # Near pi, the principal log changes sign even though the physical
            # pose is continuous. Select the equivalent log nearest this path's
            # current reference, without changing its original rotation arc.
            axis = relative / magnitude
            expected = self.rotvec * self.reference_u
            relative = min((relative, relative + 2*np.pi*axis, relative - 2*np.pi*axis),
                           key=lambda vector: float(np.linalg.norm(vector - expected)))
        self.position_progress = (float(np.dot(position - self.start_position, self.delta) / self.length**2)
                                  if self.length > 1e-12 else 0.)
        self.rotation_progress = (float(np.dot(relative, self.rotvec) / self.angle**2)
                                  if self.angle > 1e-12 else 0.)
        # Project in a fixed, tolerance-normalized pose metric. A submillimetre
        # translation must not dominate a large rotation (or vice versa).
        pw = (self.length / self.contract.tracking_position_tolerance)**2
        rw = (self.angle / self.contract.tracking_orientation_tolerance)**2
        u = ((pw * self.position_progress + rw * self.rotation_progress) / (pw + rw)
             if pw + rw > 1e-24 else 1.)
        self.actual_u = max(0., min(1., u))
        line_position, line_orientation = self.reference_pose(self.actual_u)
        self.position_error = float(np.linalg.norm(position - line_position))
        self.orientation_error = float((self.rotation(line_orientation).inv() * actual_rotation).magnitude())
        self.peak_position_error = max(self.peak_position_error, self.position_error)
        self.peak_orientation_error = max(self.peak_orientation_error, self.orientation_error)
        # Check the fixed original curve, never a new segment from the latest pose.
        evidence = {}
        for key, value, limit in (
            ('path_position', self.position_error, self.contract.position_tolerance),
            ('path_orientation', self.orientation_error, self.contract.orientation_tolerance),
        ):
            evidence[key] = Evidence(Truth.SATISFIED if value <= limit + 1e-9 else Truth.VIOLATED,
                pose.timestamp, 'runtime_fixed_cartesian_path', f'{key}={value}; limit={limit}',
                'PATH_DEVIATION')
            if fresh and value > limit + 1e-9:
                self._violation(key, pose.timestamp, value=value, limit=limit)
        elapsed = 0.
        if fresh:
            elapsed = pose.timestamp - self.last_stamp
            self.linear_speed = float(np.linalg.norm(position - self.last_pose.position) / elapsed)
            self.angular_speed = float((self.rotation(self.last_pose.orientation_wxyz).inv()
                                        * actual_rotation).magnitude() / elapsed)
            self.last_pose, self.last_stamp = pose, pose.timestamp
            if self.recovering:
                self.paused_progress_time += elapsed
            if self.actual_u > self.best_u + 1e-6:
                self.best_u, self.last_progress = self.actual_u, pose.timestamp
                self.paused_progress_time = 0.
            self.peak_linear_speed = max(self.peak_linear_speed, self.linear_speed)
            self.peak_angular_speed = max(self.peak_angular_speed, self.angular_speed)
        overspeed = False
        severe = False
        for key, value, limit in (
            ('path_linear_speed', self.linear_speed, self.contract.max_linear_speed),
            ('path_angular_speed', self.angular_speed, self.contract.max_angular_speed),
        ):
            # Public PhysX poses are float32: differencing at 25 Hz can put a
            # reference-speed move a few microunits/s above its exact limit.
            # Keep a small, declared numerical comparison allowance; references
            # themselves remain bounded by the exact requested speed.
            epsilon = 1e-5
            evidence[key] = Evidence(Truth.SATISFIED if value <= limit + epsilon else Truth.VIOLATED,
                pose.timestamp, 'runtime_observed_interval_motion',
                f'{key}={value}; limit={limit}; numerical_epsilon={epsilon}',
                'PATH_MOTION_LIMIT')
            overspeed |= value > limit + epsilon
            severe |= value > limit * self.contract.severe_overspeed_ratio + epsilon
            if fresh and value > limit:
                sample = {'kind': key, 'timestamp': pose.timestamp, 'value': value,
                          'limit': limit, 'numerical_epsilon': epsilon, 'violation': value > limit + epsilon}
                self.overspeed_samples.append(sample)
                if sample['violation']:
                    self.violations.append(dict(sample))
        if fresh:
            if overspeed:
                if self.ik_paused and self.recovery_started is None:
                    # Preserve the observed overspeed origin/deadline even when
                    # IK has already paused this same request.
                    self.recovery_started = pose.timestamp
                if self.overspeed_since is None:
                    self.overspeed_since = pose.timestamp - elapsed
                if not self.recovering:
                    self.phase = 'BRAKING'
                    self.recovery_started = pose.timestamp
                    self.stable_since = None
                    self.recovery_count += 1
            else:
                self.overspeed_since = None
            if severe:
                self.fail('PATH_OVERSPEED_SEVERE', 'Observed speed exceeds the severe overspeed threshold')
            elif (self.overspeed_since is not None and
                  pose.timestamp - self.overspeed_since + 1e-9 >= self.contract.overspeed_timeout_s):
                self.fail('PATH_OVERSPEED_PERSISTENT', 'Observed overspeed persisted through the allowed recovery interval')
            if self.ik_paused:
                self._inspect_ik_pause(pose, position, actual_rotation)
            elif self.recovering:
                if self.phase == 'BRAKING' and self.stopped:
                    self.phase = 'SETTLING'
                ref_position, ref_orientation = self.reference_pose(self.reference_u)
                tracking_stable = (
                    np.linalg.norm(position - ref_position) <= (
                        self.contract.recovery_position_tolerance if self.contract.recovery_position_tolerance is not None
                        else self.contract.tracking_position_tolerance * self.contract.recovery_tracking_fraction)
                    and (self.rotation(ref_orientation).inv() * actual_rotation).magnitude()
                        <= self.contract.tracking_orientation_tolerance * self.contract.recovery_tracking_fraction)
                slow = (self.linear_speed <= self.contract.max_linear_speed * self.contract.recovery_speed_fraction + 1e-5
                        and self.angular_speed <= self.contract.max_angular_speed * self.contract.recovery_speed_fraction + 1e-5)
                if self.phase == 'SETTLING' and slow and tracking_stable:
                    if self.stable_since is None:
                        self.stable_since = pose.timestamp
                    if pose.timestamp - self.stable_since + 1e-9 >= self.contract.recovery_stable_s:
                        self.phase = 'LOW_SPEED'
                        # The recovery deadline replaces stall accounting during
                        # braking/settling, without resetting geometric progress.
                else:
                    self.stable_since = None
                if (self.recovering and self.fatal_reason is None and
                        pose.timestamp - self.recovery_started + 1e-9 >= self.contract.recovery_timeout_s):
                    self.fail('PATH_RECOVERY_FAILED', 'Speed/tracking did not stabilize before the recovery deadline')
        evidence['path_recovery'] = Evidence(Truth.VIOLATED if self.fatal_reason else Truth.SATISFIED,
            pose.timestamp, 'runtime_motion_recovery', self.fatal_detail or self.phase,
            self.fatal_reason or 'PATH_RECOVERY_FAILED')
        pending = not (endpoint_satisfied and self.ready)
        stalled = pending and not self.recovering and self.time_without_progress + 1e-9 >= self.contract.stall_timeout_s
        evidence['path_progress'] = Evidence(Truth.VIOLATED if stalled else Truth.SATISFIED,
            pose.timestamp, 'runtime_fixed_cartesian_path',
            f'actual_progress={self.actual_u}; time_without_progress={self.time_without_progress}',
            'PATH_STALLED')
        return evidence

    def command(self, instruction, stamp):
        # One reference update per observed control timestamp, even if step() is
        # called again on a backend that has not advanced its clock.
        if self.last_command_stamp != stamp:
            self._advance_reference()
            self.last_command_stamp = stamp
        emitted_u = self.join.reference_u if self.phase == 'IK_REJOIN' else self.reference_u
        position, orientation = self.reference_pose(emitted_u)
        return replace(instruction, goal=replace(instruction.goal, position=position,
                                                orientation_wxyz=orientation))

    @property
    def time_without_progress(self):
        return max(0., self.last_stamp - self.last_progress - self.paused_progress_time)

    def feedback(self):
        position, orientation = self.reference_pose(self.reference_u)
        start_position, start_orientation = self.reference_pose(0.)
        return {'type': 'cartesian_line', 'contract': asdict(self.contract),
            'start': {'position': start_position, 'orientation_wxyz': start_orientation},
            'end': {'position': self.goal.position, 'orientation_wxyz': self.goal.orientation_wxyz},
            'accepted_timestamp': self.started, 'actual_progress': self.actual_u,
            'reference_progress': self.reference_u,
            'progress_metric': 'tracking_tolerance_normalized_pose_projection',
            'tracking_governor': {'braking': self.tracking_braking, 'brake_count': self.tracking_brake_count,
                'reserve_fraction': self.tracking_reserve_fraction,
                'normal_stop_position_budget_m': (1. - self.tracking_reserve_fraction) * self.contract.tracking_position_tolerance,
                'hard_stop_position_budget_m': self.contract.tracking_position_tolerance,
                'normal_stop_progress': self._tracking_stop(1. - self.tracking_reserve_fraction),
                'hard_stop_progress': self._tracking_stop()},
            'reference': {'position': position, 'orientation_wxyz': orientation},
            'reference_velocity': self.reference_v, 'reference_acceleration': self.reference_a,
            'reference_jerk': self.reference_j, 'reference_segment': self.reference_segment,
            'reference_linear_speed_m_s': self.length * self.reference_v,
            'reference_angular_speed_rad_s': self.angle * self.reference_v,
            'endpoint_reached': self.endpoint_reached, 'reference_complete': self.ready,
            'path_compliance': ('VIOLATED' if self.violations else
                                'SATISFIED' if self.observation_valid else 'UNKNOWN'),
            'violations': self.violations, 'overspeed_samples': self.overspeed_samples,
            'recovery': {'state': self.phase, 'count': self.recovery_count,
                'position_stability_gate_m': (self.contract.recovery_position_tolerance
                    if self.contract.recovery_position_tolerance is not None
                    else self.contract.tracking_position_tolerance * self.contract.recovery_tracking_fraction),
                'started_at': self.recovery_started, 'stable_since': self.stable_since,
                'overspeed_since': self.overspeed_since,
                'fatal_reason': self.fatal_reason, 'detail': self.fatal_detail},
            'ik_pause': {'started_at': self.ik_started, 'solver_available': self.ik_available,
                'failure_count': self.ik_failure_count, 'probe_only': self.phase in ('IK_BRAKING', 'IK_WAITING'),
                'rejoin': self.join.feedback() if self.join else None},
            'position_deviation_m': self.position_error, 'orientation_deviation_rad': self.orientation_error,
            'peak_position_deviation_m': self.peak_position_error,
            'peak_orientation_deviation_rad': self.peak_orientation_error,
            'observed_linear_speed_m_s': self.linear_speed,
            'observed_angular_speed_rad_s': self.angular_speed,
            'peak_observed_linear_speed_m_s': self.peak_linear_speed,
            'peak_observed_angular_speed_rad_s': self.peak_angular_speed,
            'observed_speed_comparison_epsilon': {'linear_m_s': 1e-5, 'angular_rad_s': 1e-5},
            'time_without_progress_s': self.time_without_progress,
            'observation_valid': self.observation_valid,
            'observation_scope': 'Path compliance covers confirmed observations so far and interval-average speeds only; acceleration/jerk bounds govern the generated reference, not actual substeps or collision clearance'}


class _PathRejoin:
    """Bounded execution target on the SAME original scalar path, no new anchor.

    The primary reference remains parked. Begin only after the actual arm is
    observed slow/stable; deliver small jerk-bounded targets up to that reference.
    This scalar state has no resource ownership, request ID or geometric path.
    """
    def __init__(self, path):
        self.parent = path
        for name in ('contract', 'period', 'length', 'angle', 'horizon', 'v_limit', 'a_limit', 'j_limit',
                     '_governor_matrices', 'tracking_reserve_fraction'):
            setattr(self, name, getattr(path, name))
        self.reference_u = path.actual_u
        self.reference_v = self.reference_a = self.reference_j = 0.
        self.reference_segment = None
        self.phase = 'LOW_SPEED'
        self.recovering = False
        self.tracking_braking = False
        self.tracking_brake_count = 0

    @property
    def stopped(self):
        return abs(self.reference_v) <= 1e-8 and abs(self.reference_a) <= 1e-8

    def _tracking_stop(self, fraction=1.):
        return min(self.parent.reference_u, self.parent._tracking_stop(fraction))

    def advance(self):
        _LinePath._advance_reference(self)

    def feedback(self):
        xyz, quat = self.parent.reference_pose(self.reference_u)
        return {'progress': self.reference_u, 'position': xyz, 'orientation_wxyz': quat,
                'segment': self.reference_segment, 'linear_speed_m_s': self.length * self.reference_v,
                'angular_speed_rad_s': self.angle * self.reference_v,
                'scope': 'Execution rejoin along the original path while the primary reference is parked'}


@dataclass
class _Hold:
    handle: str
    prepared: PreparedTask
    owner: str
    created_at: float
    expires_at: float | None
    state: str = "HOLDING_POSITION"
    detail: str = "Position control retained; this does not certify a grasp"


class Runtime:
    def __init__(self, adapter: Adapter, rgb=None):
        self.adapter = adapter
        self.rgb = rgb
        self._calls: dict[str, _Call] = {}
        self._rejections: dict[str, ExecutionReport] = {}
        self._holds: dict[str, _Hold] = {}
        # Historical query records; physical ownership remains exclusively in
        # _calls/_holds. These records never constitute an object certificate.
        self._grasp_holds: dict[str, dict] = {}
        self._state_error: str | None = None
        self._snapshot = adapter.observe()
        self._check_clock(self._snapshot)

    def _check_clock(self, state):
        if not math.isfinite(state.timestamp):
            raise AdapterError("EVIDENCE_UNAVAILABLE", "Invalid simulation timestamp")
        if hasattr(self, "_last_time") and state.timestamp < self._last_time - 1e-9:
            raise AdapterError("CLOCK_RESET", "Create a new Runtime after resetting simulation")
        self._last_time = state.timestamp

    def _observe(self):
        try:
            state = self.adapter.observe()
            self._check_clock(state)
        except Exception as exc:
            self._state_error = str(exc)
            self._fault_grasps(getattr(exc, 'reason', 'BACKEND_ERROR'), str(exc))
            raise
        self._state_error = None
        self._snapshot = state
        return state

    def _predicates(self, names, command, state):
        result = {}
        for name in names:
            e = state.predicates.get(name, Evidence(Truth.UNKNOWN, state.timestamp, "runtime", "Missing predicate"))
            if not isinstance(e.truth, Truth) or not e.fresh(state.timestamp, command.max_observation_age_s):
                e = Evidence(Truth.UNKNOWN, e.timestamp, e.source, "Stale or future-dated predicate")
            result[name] = e
        return result

    def _adapter_evidence(self, command, prepared, state, entering=False):
        if not hasattr(self.adapter, "check"):
            return {}
        evidence = self.adapter.check(command, prepared, state, entering=entering)
        result = {}
        for key, e in evidence.items():
            if not isinstance(e, Evidence) or not isinstance(e.truth, Truth) or not e.fresh(state.timestamp, command.max_observation_age_s):
                e = Evidence(Truth.UNKNOWN, state.timestamp, "runtime", "Invalid adapter evidence")
            result[key] = e
        return result

    def _joint_speed_evidence(self, command, state):
        if command.max_joint_speed is None:
            return {}
        result = {}
        for actor in command.actors:
            joint = state.joints.get(actor)
            if joint is None or not joint.valid or not joint.velocity or not all(math.isfinite(v) for v in joint.velocity):
                result[f"joint_speed:{actor}"] = Evidence(Truth.UNKNOWN, state.timestamp, "runtime", "Joint speed unavailable")
                continue
            speed = max(abs(v) for v in joint.velocity)
            evidence = Evidence(Truth.SATISFIED if speed <= command.max_joint_speed + 1e-6 else Truth.VIOLATED,
                                joint.timestamp, joint.source, f"Observed max joint speed={speed}")
            if not evidence.fresh(state.timestamp, command.max_observation_age_s):
                evidence = Evidence(Truth.UNKNOWN, joint.timestamp, joint.source, "Joint speed observation stale")
            result[f"joint_speed:{actor}"] = evidence
        return result

    @staticmethod
    def _conflict(a, b):
        return bool(a.resources & b.resources or a.coupling_keys & b.coupling_keys)

    def _require_call_id(self, value, operation):
        if not isinstance(value, str):
            hint = "Use report.call_id" if isinstance(value, ExecutionReport) else (
                "Use report['call_id'] for a serialized report" if isinstance(value, dict)
                else "Pass the call_id string from the submission report")
            raise TypeError(f"{operation}(call_id) expects a call_id string; received {type(value).__name__}. {hint}.")
        if value in self._holds or value.startswith("hold_"):
            raise ValueError(f"{operation}(call_id) received a control_handle. Use the owning report.call_id; "
                             "control_handle is only for submit(..., replace_handle=...).")
        if value not in self._calls and value not in self._rejections:
            raise KeyError(f"Unknown call_id {value!r}; use a call_id returned by this Runtime.submit().")
        return value

    def _require_replace_handle(self, value):
        if not isinstance(value, str):
            hint = "Use report.control_handle" if isinstance(value, ExecutionReport) else (
                "Use report['control_handle'] for a serialized report" if isinstance(value, dict)
                else "Pass a retained control_handle string")
            raise AdapterError("INVALID_ARGUMENT", f"replace_handle expects a control_handle string; "
                               f"received {type(value).__name__}. {hint}.")
        if value in self._calls or value in self._rejections:
            report = self.query(value)
            if report.control_handle is not None:
                detail = f"Use runtime.query(call_id).control_handle ({report.control_handle!r})."
            else:
                detail = f"This call is {report.status} and has no retained control_handle. No call was canceled."
            raise AdapterError("RESOURCE_CONFLICT", "replace_handle received a call_id. " + detail)
        if value not in self._holds:
            raise AdapterError("RESOURCE_CONFLICT", f"Unknown or already replaced control_handle {value!r}; "
                               "inspect runtime.feedback()['control_handles'] for current ownership.")

    def _prepare(self, instruction, replace_handle=None, exclude_call=None):
        validate_instruction(instruction)
        if isinstance(instruction.goal, GraspHoldGoal) and not getattr(self.adapter, 'supports_grasp_hold', False):
            raise AdapterError('UNSUPPORTED_CAPABILITY', 'Adapter does not support persistent hand targets')
        if instruction.path is not None:
            period = getattr(self.adapter, 'dt', None)
            if (not getattr(self.adapter, 'supports_cartesian_line', False)
                    or isinstance(period, bool) or not isinstance(period, numbers.Real)
                    or not math.isfinite(period) or period <= 0):
                raise AdapterError('UNSUPPORTED_CAPABILITY', 'Adapter must support Cartesian references and expose a finite control period dt')
        if replace_handle is not None:
            self._require_replace_handle(replace_handle)
        state = self._observe()
        if instruction.env_id != state.env_id:
            raise AdapterError("UNSUPPORTED_CAPABILITY", "Adapter and instruction env_id differ")
        try:
            prepared = self.adapter.prepare(instruction, state)
        except AdapterError as exc:
            if exc.reason == "UNREACHABLE":
                raise AdapterError(exc.reason, "Requested goal rejected by adapter before execution: " + str(exc)) from exc
            raise
        if not prepared.resources:
            raise AdapterError("BACKEND_ERROR", "Prepared task has no physical resources")
        if replace_handle is not None:
            old = self._holds.get(replace_handle)
            if old is None or old.prepared.resources != prepared.resources or old.prepared.coupling_keys != prepared.coupling_keys:
                raise AdapterError("RESOURCE_CONFLICT", "Handoff must replace exactly the retained resource set")
        for call_id, call in self._calls.items():
            if call_id != exclude_call and call.report.status not in TERMINAL and self._conflict(prepared, call.prepared):
                raise AdapterError("RESOURCE_CONFLICT", f"Resources or coupling domain owned by {call_id}")
        for handle, hold in self._holds.items():
            if handle != replace_handle and self._conflict(prepared, hold.prepared):
                raise AdapterError("RESOURCE_CONFLICT", f"Resources retained by {handle}; explicit handoff required")
        # Recheck immediately before taking control; preparation is not authorization to move.
        state = self._observe()
        predicates = self._predicates((*instruction.entry_guard, *instruction.invariants,
                                      *prepared.mandatory_invariants), instruction, state)
        predicates.update(self._joint_speed_evidence(instruction, state))
        predicates.update(self._adapter_evidence(instruction, prepared, state, entering=True))
        goal = self._goal_check(instruction, state)
        if goal.evidence.truth == Truth.UNKNOWN:
            raise _PreparationRejected("EVIDENCE_UNAVAILABLE", "Required goal observation is unavailable",
                                       evidence=predicates, goal=goal)
        if any(e.truth != Truth.SATISFIED for e in predicates.values()):
            detail = "; ".join(f"{k}={v.truth}: {v.detail}" for k, v in predicates.items()
                               if v.truth != Truth.SATISFIED)
            raise _PreparationRejected("PRECONDITION_FAILED", "Current-state preconditions not satisfied: " + detail,
                                       evidence=predicates, goal=goal)
        return prepared, state

    def submit(self, instruction: Instruction, *, replace_handle: str | None = None) -> ExecutionReport:
        call_id = uuid4().hex
        try:
            prepared, state = self._prepare(instruction, replace_handle)
            if instruction.path is not None or isinstance(instruction.goal, GraspHoldGoal):
                # A frozen dataclass may still contain caller-owned lists/arrays.
                # Own the whole accepted request so they cannot rewrite its path
                # or endpoint tolerances while execution is in progress.
                instruction = deepcopy(instruction)
            path = _LinePath(instruction, state, self.adapter.dt) if instruction.path is not None else None
        except Exception as exc:
            fallback = "INVALID_ARGUMENT" if isinstance(exc, (ValueError, TypeError)) else "BACKEND_ERROR"
            report = ExecutionReport(call_id, instruction.operation, Status.REJECTED, self._snapshot.timestamp,
                                     getattr(exc, "reason", fallback), str(exc),
                                     goal=getattr(exc, "goal", None), evidence=getattr(exc, "evidence", {}))
            self._rejections[call_id] = report
            return deepcopy(report)
        report = ExecutionReport(call_id, instruction.operation, Status.RUNNING, state.timestamp,
                                 path=path.feedback() if path else None)
        self._calls[call_id] = _Call(instruction, prepared, state.timestamp, report, path=path)
        if isinstance(instruction.goal, GraspHoldGoal):
            handle = 'hold_' + call_id
            self._grasp_holds[handle] = {
                'control_handle': handle, 'owner': call_id, 'actor': instruction.actors[0],
                'requested_configuration': tuple(instruction.goal.configuration),
                'state': 'PENDING', 'hold_control_enabled': False, 'delivery': 'NOT_SENT',
                'last_confirmed_at': None, 'created_at': state.timestamp,
                'reason': None, 'detail': 'Acquisition request accepted; target not installed yet',
                'object_hold': {'truth': Truth.UNKNOWN, 'source': 'control_hold_has_no_object_measurement',
                    'detail': 'No physical object retention is certified by this controller'},
                'physical_success_verified': False,
            }
        if replace_handle is not None:
            del self._holds[replace_handle]
            grasp = self._grasp_holds.get(replace_handle)
            if grasp is not None:
                grasp.update(state='TRANSFERRED', hold_control_enabled=False,
                             detail='Explicit handoff accepted; last target remains until the new owner commands')
                if grasp.get('release_delivery') == 'QUEUED':
                    grasp['release_delivery'] = 'SUPERSEDED'
        return deepcopy(report)

    def _goal_check(self, instruction, state, call=None):
        if not isinstance(instruction.goal, GraspHoldGoal):
            return evaluate_goal(instruction, state)
        delivered = call is not None and call.delivered_at is not None
        return GoalCheck(Evidence(Truth.SATISFIED if delivered else Truth.VIOLATED,
            state.timestamp, 'runtime_control_delivery',
            'Hand target installed and action exchange returned a follow-up; not finger arrival or object retention'
            if delivered else 'Waiting for hand target delivery with a new follow-up observation'))

    def query_grasp(self, call_id_or_handle: str) -> dict:
        """Query persistent control independently of acquisition request status.

        No observation or physics is triggered. Historical released/transferred
        records remain queryable; only current _calls/_holds reserve resources.
        """
        if not isinstance(call_id_or_handle, str):
            raise TypeError('query_grasp expects a CONTROL_GRASP call_id or control_handle string')
        handle = call_id_or_handle if call_id_or_handle.startswith('hold_') else 'hold_' + call_id_or_handle
        if handle not in self._grasp_holds:
            raise KeyError('No persistent grasp control for this call_id/control_handle')
        record = deepcopy(self._grasp_holds[handle])
        record['request_status'] = self._calls[record['owner']].report.status.value
        record['resources_reserved'] = handle in self._holds or record['request_status'] not in TERMINAL
        return json_safe(record)

    def release_grasp(self, control_handle: str, configuration: tuple[float, ...]) -> dict:
        """Explicitly queue a release target, retaining ownership until follow-up.

        Configuration is mandatory: the adapter defines opening coordinates.
        Release confirms command delivery, never physical opening/object release.
        A fault retains the last target/resources and requires explicit recovery.
        """
        if not isinstance(control_handle, str) or control_handle not in self._grasp_holds:
            raise AdapterError('RESOURCE_CONFLICT', 'Use the persistent grasp control_handle from query_grasp')
        record = self._grasp_holds[control_handle]
        call = self._calls[record['owner']]
        command = replace(call.instruction, goal=GraspHoldGoal(tuple(configuration)))
        validate_instruction(command)
        if call.report.status not in TERMINAL:
            raise AdapterError('REQUEST_ACTIVE', 'Cancel or finish the acquisition request before explicit release')
        if record['state'] in ('RELEASING', 'RELEASED') and record.get('release_configuration') == tuple(configuration):
            return self.query_grasp(control_handle)
        if control_handle not in self._holds:
            raise AdapterError('RESOURCE_CONFLICT', 'Grasp control already released or transferred')
        prepared = self.adapter.prepare(command, self._snapshot)
        if (prepared.resources, prepared.coupling_keys) != (call.prepared.resources, call.prepared.coupling_keys):
            raise AdapterError('RESOURCE_CONFLICT', 'Release changes hand resources')
        # Record the explicitly accepted release target before backend I/O. A
        # partial write must never cause fallback to silently reclose the hand.
        record.update(state='RELEASING', hold_control_enabled=False,
            release_configuration=tuple(configuration), release_delivery='QUEUED',
            detail='Explicit release target queued; resources retained until a new follow-up')
        try:
            self.adapter.command(command, prepared)
        except Exception as exc:
            self._fault_grasp(record, getattr(exc, 'reason', 'BACKEND_ERROR'), str(exc), unconfirmed=True)
            raise
        return self.query_grasp(control_handle)

    def _fault_grasp(self, record, reason, detail, *, unconfirmed=False):
        record.update(state='FAULTED', reason=reason, detail=detail)
        if unconfirmed:
            record.update(hold_control_enabled=None, delivery='UNCONFIRMED')
            if record.get('release_delivery') == 'QUEUED':
                record['release_delivery'] = 'UNCONFIRMED'
        hold = self._holds.get(record['control_handle'])
        if hold is not None:
            hold.state, hold.detail = 'FAULTED', detail

    def _fault_grasps(self, reason, detail):
        for record in self._grasp_holds.values():
            if record['control_handle'] in self._holds or self._calls[record['owner']].report.status not in TERMINAL:
                self._fault_grasp(record, reason, detail, unconfirmed=True)

    def _monitor_grasp(self, record, state):
        call = self._calls[record['owner']]
        names = call.prepared.mandatory_invariants
        # Explicit release ends grasp obligations (e.g. keep contact), but does
        # not waive adapter safety invariants on the releasing hand.
        if record['state'] != 'RELEASING':
            names += (*call.instruction.invariants, *call.instruction.active_invariants)
        try:
            evidence = self._predicates(names, call.instruction, state)
            if record['state'] != 'RELEASING':
                evidence.update(self._adapter_evidence(call.instruction, call.prepared, state))
                evidence.update(self._joint_speed_evidence(call.instruction, state))
        except Exception as exc:
            self._fault_grasp(record, getattr(exc, 'reason', 'BACKEND_ERROR'), str(exc), unconfirmed=True)
            return
        failure = next((e for e in evidence.values() if e.truth != Truth.SATISFIED), None)
        if failure is not None:
            self._fault_grasp(record, failure.failure_reason if failure.truth == Truth.VIOLATED else 'EVIDENCE_UNAVAILABLE',
                              'Persistent control lost safety evidence: ' + failure.detail)

    def query(self, call_id: str) -> ExecutionReport:
        self._require_call_id(call_id, "query")
        if call_id in self._rejections:
            return deepcopy(self._rejections[call_id])
        return deepcopy(self._calls[call_id].report)

    def _finish(self, call, status, state, reason=None, detail=""):
        if call.report.status in TERMINAL:
            return
        handle = "hold_" + call.report.call_id
        hold = _Hold(handle, call.prepared, call.report.call_id, state.timestamp,
                     None if call.instruction.hold_for_s is None else state.timestamp + call.instruction.hold_for_s)
        grasp = self._grasp_holds.get(handle)
        try:
            if grasp is not None and call.commanded:
                # Retain the requested closing target, including its PD offset;
                # never latch actual finger angles on request completion/cancel.
                self.adapter.command(call.instruction, call.prepared)
            else:
                self.adapter.hold(call.prepared)
        except Exception as exc:
            hold.state = "FAULTED"
            hold.detail = f"Position hold could not be established: {exc}"
            detail = (detail + "; " + hold.detail).strip("; ")
            if status == Status.SUCCEEDED:
                status, reason = Status.FAILED, "CONTINUATION_FAILED"
        self._holds[handle] = hold
        if grasp is not None:
            hold.expires_at = None
            hold.detail = 'Persistent hand target retained; explicit release/handoff required; object retention unknown'
            if hold.state == 'FAULTED' or status == Status.FAILED:
                self._fault_grasp(grasp, reason or 'CONTINUATION_FAILED', detail or hold.detail,
                                  unconfirmed=hold.state == 'FAULTED')
            elif grasp['state'] != 'FAULTED':
                grasp.update(state='HOLDING' if call.commanded else 'NOT_ENABLED',
                    detail=hold.detail if call.commanded else 'Request ended before any closing target was installed')
        if isinstance(call.instruction.goal, (ContactGoal, GraspGoal, WrenchGoal)) and hold.state == "HOLDING_POSITION":
            hold.detail = "Last bounded position targets retained; no continuing grasp or wrench certification"
        if call.path is not None:
            if status == Status.FAILED:
                call.path.fail(reason, detail)
                if reason in ('EVIDENCE_UNAVAILABLE', 'BACKEND_ERROR', 'CLOCK_RESET'):
                    call.path.invalidate_observation(detail)
            elif status == Status.SUCCEEDED:
                detail = ('Endpoint reached; historical path violations remain recorded'
                          if call.path.violations else 'Endpoint reached; sampled path checks satisfied')
            call.report = replace(call.report, path=call.path.feedback())
        call.report = replace(call.report, status=status, timestamp=state.timestamp,
                              reason=reason, detail=detail, control_handle=handle)

    def cancel(self, call_id: str) -> ExecutionReport:
        self._require_call_id(call_id, "cancel")
        call = self._calls.get(call_id)
        if call is None or call.report.status in TERMINAL:
            return self.query(call_id)
        state = self._observe()
        # A pending violation takes precedence over cancellation.
        self._assess(call, state)
        if call.report.status not in TERMINAL:
            self._finish(call, Status.CANCELED, state, "CANCELED", "Caller canceled; position control retained")
        return self.query(call_id)

    def update(self, call_id: str, instruction: Instruction) -> dict:
        try:
            self._require_call_id(call_id, "update")
            if not isinstance(instruction, Instruction):
                raise TypeError("update(call_id, instruction) expects an Instruction instance as its second argument.")
        except (TypeError, ValueError, KeyError) as exc:
            return {"accepted": False, "reason": "INVALID_ARGUMENT", "detail": str(exc)}
        call = self._calls.get(call_id)
        if call is None or call.report.status in TERMINAL:
            return {"accepted": False, "reason": "TERMINAL_CALL", "detail": "Submit a new instruction"}
        self._assess(call, self._observe())
        if call.report.status in TERMINAL:
            return {"accepted": False, "reason": "TERMINAL_CALL", "detail": "Existing contract already ended"}
        try:
            old = call.instruction
            if call.path is not None:
                raise AdapterError('UNSUPPORTED_CAPABILITY', 'An accepted Cartesian path is immutable; cancel and hand off explicitly to request a new path')
            if isinstance(old.goal, (ContactGoal, GraspGoal, GraspHoldGoal, WrenchGoal)):
                raise AdapterError("UNSUPPORTED_CAPABILITY", "Interaction updates require a new call and explicit handoff; acquisition anchors cannot be reset")
            if (instruction.operation, instruction.actors, instruction.mode, instruction.env_id) != (
                    old.operation, old.actors, old.mode, old.env_id):
                raise AdapterError("UNSUPPORTED_CAPABILITY", "Update cannot change operation, actors, mode or environment")
            # This slice supports goal-only updates; obligations and deadlines are unchanged.
            if replace(instruction, goal=old.goal) != old:
                raise AdapterError("UNSUPPORTED_CAPABILITY", "Only goal updates are implemented")
            prepared, state = self._prepare(instruction, exclude_call=call_id)
            if prepared.resources != call.prepared.resources or prepared.coupling_keys != call.prepared.coupling_keys:
                raise AdapterError("RESOURCE_CONFLICT", "Update changes resource ownership")
            if call.report.status == Status.ACTIVE and evaluate_goal(instruction, state).evidence.truth != Truth.SATISFIED:
                raise AdapterError("PRECONDITION_FAILED", "Updated SUSTAIN goal must already hold")
        except (AdapterError, ValueError, TypeError) as exc:
            result = {"accepted": False, "reason": getattr(exc, "reason", "INVALID_ARGUMENT"), "detail": str(exc)}
            if isinstance(exc, _PreparationRejected):
                result["evidence"] = {key: json_safe(asdict(value)) for key, value in exc.evidence.items()}
                result["goal"] = json_safe(asdict(exc.goal))
            return result
        call.instruction, call.prepared, call.satisfied_since = instruction, prepared, None
        return {"accepted": True, "reason": None, "detail": "Original time budget preserved"}

    def _assess(self, call, state):
        if call.report.status in TERMINAL:
            return
        command = call.instruction
        names = (*command.invariants, *call.prepared.mandatory_invariants)
        if call.report.status == Status.ACTIVE:
            names += command.active_invariants
        if not call.commanded:
            names += command.entry_guard
        evidence = self._predicates(names, command, state)
        evidence.update(self._joint_speed_evidence(command, state))
        try:
            evidence.update(self._adapter_evidence(command, call.prepared, state, entering=not call.commanded))
        except Exception as exc:
            if not isinstance(command.goal, GraspHoldGoal):
                raise
            self._finish(call, Status.FAILED, state, getattr(exc, 'reason', 'BACKEND_ERROR'), str(exc))
            self._fault_grasp(self._grasp_holds['hold_' + call.report.call_id],
                              getattr(exc, 'reason', 'BACKEND_ERROR'), str(exc), unconfirmed=True)
            return
        goal = self._goal_check(command, state, call)
        if call.path is not None and goal.evidence.truth != Truth.UNKNOWN:
            if call.commanded and hasattr(call.path, 'execution_feedback') and hasattr(self.adapter, 'path_execution_feedback'):
                execution = self.adapter.path_execution_feedback(call.prepared)
                if execution is not None:
                    call.path.execution_feedback(execution, state.timestamp)
            evidence.update(call.path.inspect(state, goal.evidence.truth == Truth.SATISFIED))
        elif call.path is not None:
            call.path.invalidate_observation(goal.evidence.detail)
        call.report = replace(call.report, timestamp=state.timestamp, goal=goal, evidence=evidence,
                              path=call.path.feedback() if call.path else None)
        # Raw overspeed evidence remains VIOLATED. Only its termination policy
        # moves to path_recovery; all other safety evidence keeps its semantics.
        enforced = [e for key, e in evidence.items() if not
                    (call.path is not None and key in ('path_linear_speed', 'path_angular_speed'))]
        if any(e.truth == Truth.VIOLATED for e in enforced):
            failure = next(e for e in enforced if e.truth == Truth.VIOLATED)
            return self._finish(call, Status.FAILED, state, failure.failure_reason, "An execution invariant was violated: " + failure.detail)
        if any(e.truth == Truth.UNKNOWN for e in evidence.values()) or goal.evidence.truth == Truth.UNKNOWN:
            call.satisfied_since = None
            return self._finish(call, Status.FAILED, state, "EVIDENCE_UNAVAILABLE", "Required evidence became unknown")
        elapsed = state.timestamp - call.started
        if command.timeout_s is not None and elapsed > command.timeout_s + 1e-9:
            return self._finish(call, Status.FAILED, state, "TIMEOUT", "Total execution budget exceeded")
        if (command.mode == Mode.SUSTAIN and call.report.status == Status.RUNNING
                and command.activation_timeout_s is not None and elapsed > command.activation_timeout_s + 1e-9):
            return self._finish(call, Status.FAILED, state, "ACTIVATION_TIMEOUT", "SUSTAIN was not activated in time")
        if call.report.status == Status.ACTIVE:
            if goal.evidence.truth != Truth.SATISFIED:
                reason = "GRASP_INVALID" if isinstance(command.goal, GraspGoal) else "CONSTRAINT_VIOLATED"
                return self._finish(call, Status.FAILED, state, reason, "Active SUSTAIN target was lost")
            if hasattr(self.adapter, "relation"):
                call.report = replace(call.report, relation=self.adapter.relation(command, call.prepared, state))
        elif (goal.evidence.truth == Truth.SATISFIED
              and (call.path is None or call.path.ready)):
            if call.satisfied_since is None:
                call.satisfied_since = goal.evidence.timestamp
            # Reusing a cached observation cannot manufacture dwell time.
            if goal.evidence.timestamp - call.satisfied_since + 1e-9 >= command.dwell_s:
                if hasattr(self.adapter, "relation"):
                    call.report = replace(call.report, relation=self.adapter.relation(command, call.prepared, state))
                if command.mode == Mode.REACH:
                    return self._finish(call, Status.SUCCEEDED, state)
                active_evidence = self._predicates(command.active_invariants, command, state)
                if any(e.truth != Truth.SATISFIED for e in active_evidence.values()):
                    call.report = replace(call.report, evidence={**evidence, **active_evidence})
                    reason = "CONSTRAINT_VIOLATED" if any(e.truth == Truth.VIOLATED for e in active_evidence.values()) else "EVIDENCE_UNAVAILABLE"
                    return self._finish(call, Status.FAILED, state, reason, "Activation constraints not satisfied")
                call.report = replace(call.report, status=Status.ACTIVE, active_since=state.timestamp,
                                      evidence={**evidence, **active_evidence})
        else:
            call.satisfied_since = None
        if call.report.status == Status.ACTIVE and command.sustain_s is not None:
            if state.timestamp - call.report.active_since + 1e-9 >= command.sustain_s:
                self._finish(call, Status.SUCCEEDED, state)

    def step(self, *, return_snapshot: bool = True) -> StateSnapshot | None:
        """Advance one tick; hosts may skip the otherwise unused return copy.

        Observations, contract checks, commands and retained-control checks are
        identical in both paths. The default still returns an isolated snapshot.
        """
        try:
            state = self._observe()
        except Exception as exc:
            for call in self._calls.values():
                self._finish(call, Status.FAILED, self._snapshot, getattr(exc, "reason", "BACKEND_ERROR"), str(exc))
            self._fault_grasps(getattr(exc, 'reason', 'BACKEND_ERROR'), str(exc))
            raise
        for call in self._calls.values():
            self._assess(call, state)
        sent_grasps = []
        for handle, record in self._grasp_holds.items():
            if handle not in self._holds:
                continue
            call = self._calls[record['owner']]
            self._monitor_grasp(record, state)
            if record['state'] == 'NOT_ENABLED':
                continue  # Cancel-before-command must never acquire a grasp later.
            if not call.commanded and 'release_configuration' not in record:
                continue
            configuration = record.get('release_configuration', record['requested_configuration'])
            command = replace(call.instruction, goal=GraspHoldGoal(configuration))
            try:
                self.adapter.command(command, call.prepared)
                sent_grasps.append(record)
            except Exception as exc:
                self._fault_grasp(record, getattr(exc, 'reason', 'BACKEND_ERROR'), str(exc), unconfirmed=True)
        for call in self._calls.values():
            if call.report.status not in TERMINAL:
                try:
                    command = (call.path.command(call.instruction, state.timestamp)
                               if call.path else call.instruction)
                    if call.path and hasattr(self.adapter, 'command_path'):
                        self.adapter.command_path(command, call.prepared, call.path.feedback())
                    else:
                        self.adapter.command(command, call.prepared)
                    if call.path:
                        call.report = replace(call.report, path=call.path.feedback())
                    call.commanded = True
                    record = self._grasp_holds.get('hold_' + call.report.call_id)
                    if record is not None:
                        record.update(state='ACQUIRING', hold_control_enabled=True, delivery='QUEUED',
                                      detail='Closing target installed; waiting for action follow-up')
                        sent_grasps.append(record)
                except Exception as exc:
                    self._finish(call, Status.FAILED, state, getattr(exc, "reason", "BACKEND_ERROR"), str(exc))
                    record = self._grasp_holds.get('hold_' + call.report.call_id)
                    if record is not None:
                        self._fault_grasp(record, getattr(exc, 'reason', 'BACKEND_ERROR'), str(exc), unconfirmed=True)
        try:
            previous_step_stamp = state.timestamp
            self.adapter.step()
            state = self._observe()
        except Exception as exc:
            self._state_error = str(exc)
            for call in self._calls.values():
                self._finish(call, Status.FAILED, state, getattr(exc, "reason", "BACKEND_ERROR"), str(exc))
            self._fault_grasps(getattr(exc, 'reason', 'BACKEND_ERROR'), str(exc))
            # Do not claim that a failed or reset simulator produced a new valid snapshot.
            raise
        for record in sent_grasps:
            call = self._calls[record['owner']]
            # A cached clock cannot confirm delivery or manufacture dwell.
            if state.timestamp <= (record['last_confirmed_at'] if record['last_confirmed_at'] is not None else call.started):
                continue
            record.update(delivery='SENT_WITH_FOLLOWUP', last_confirmed_at=state.timestamp)
            call.delivered_at = state.timestamp
            if record['state'] == 'RELEASING':
                record.update(state='RELEASED', release_delivery='SENT_WITH_FOLLOWUP',
                              detail='Release target sent with follow-up; physical opening/object release unverified')
                self._holds.pop(record['control_handle'], None)
        for call in self._calls.values():
            if call.path is not None and call.report.status not in TERMINAL and state.timestamp <= previous_step_stamp:
                call.path.invalidate_observation('Control step returned no fresh observation')
                self._finish(call, Status.FAILED, state, 'EVIDENCE_UNAVAILABLE', call.path.fatal_detail)
            self._assess(call, state)
        for hold in self._holds.values():
            if hold.state == "HOLDING_POSITION":
                owner = self._calls[hold.owner]
                e = self._predicates(hold.prepared.mandatory_invariants, owner.instruction, state)
                if any(v.truth != Truth.SATISFIED for v in e.values()):
                    hold.state, hold.detail = "FAULTED", "Retained position control lost required state evidence"
                elif hold.expires_at is not None and state.timestamp >= hold.expires_at:
                    hold.state, hold.detail = "EXPIRED", "Hold interval ended; FAULT_AND_HOLD retains resources pending explicit handoff"
        # Also check the new observation, so a fault on the last interval cannot
        # remain hidden behind the terminal acquisition report.
        for handle, record in self._grasp_holds.items():
            if handle not in self._holds or record['state'] == 'FAULTED':
                continue
            self._monitor_grasp(record, state)
        if self.rgb is not None:
            self.rgb.sample(state.timestamp)
        return deepcopy(state) if return_snapshot else None

    def set_rgb_enabled(self, enabled: bool):
        if self.rgb is None and enabled:
            raise AdapterError("UNSUPPORTED_CAPABILITY", "No RGB source was attached")
        if self.rgb is not None:
            self.rgb.set_enabled(enabled)

    def feedback(self) -> dict:
        """Structured feedback; RGB pixel arrays are obtained separately from rgb.frames()."""
        return {
            "state": self._snapshot.to_dict(),
            "state_valid": self._state_error is None,
            "state_error": self._state_error,
            "instructions": [self.query(k).to_dict() for k in (*self._calls, *self._rejections)],
            "control_handles": {key: {"owner": h.owner, "state": h.state, "created_at": h.created_at,
                "expires_at": h.expires_at, "resources": sorted(h.prepared.resources), "detail": h.detail}
                for key,h in self._holds.items()},
            "grasp_holds": {key: self.query_grasp(key) for key in self._grasp_holds},
            "rgb": self.rgb.metadata(self._snapshot.timestamp) if self.rgb is not None else {"enabled": False, "frames": {}},
        }

    def feedback_summary(self, *, previous_reports=None) -> dict:
        """Current state plus active/changed reports, without consuming a cursor.

        No observation or physics is triggered. Explicit ``query`` and full
        ``feedback`` calls remain independent of the caller-owned report baseline.
        """
        # Serialize non-contact state once; do not materialize a complete
        # StateSnapshot.to_dict() before compacting the contact collection.
        state = json_safe(asdict(replace(self._snapshot, contacts={})))
        state["contacts"] = self._snapshot.contacts
        return summarize_feedback({
            "state": state,
            "state_valid": self._state_error is None,
            "state_error": self._state_error,
            "instructions": [call.report for call in self._calls.values()] + list(self._rejections.values()),
            "control_handles": {key: {"owner": h.owner, "state": h.state, "created_at": h.created_at,
                "expires_at": h.expires_at, "resources": sorted(h.prepared.resources), "detail": h.detail}
                for key, h in self._holds.items()},
            "grasp_holds": {key: self.query_grasp(key) for key in self._grasp_holds},
            "rgb": self.rgb.metadata(self._snapshot.timestamp) if self.rgb is not None else {"enabled": False, "frames": {}},
        }, previous_reports=previous_reports)

    def images(self):
        """Optional RGB attachments; separate from the JSON-serializable feedback."""
        return self.rgb.frames(self._snapshot.timestamp) if self.rgb is not None else {}
