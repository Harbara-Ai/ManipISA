"""RobotBackend implementation using native observations and joint commands."""
import numpy as np
from . import kinematics as kin
from .collision import interpolate, joint_path_clear

class NativeRobotBackend:
    arms = kin.ARMS
    def __init__(self, primitives):
        self.primitives = primitives
        self.commands = {}

    def observe(self):
        return self.primitives.env.get_obs()['state']

    def joints(self, state, arm):
        if arm not in self.arms: raise ValueError('unknown arm')
        return kin.joints(state[f'{arm}_arm_joint_state'])

    def measured_pose(self, state, arm):
        wrist = kin.fk(arm, self.joints(state, arm))
        return kin.tcp(wrist), wrist[:3, :3]

    def angles(self, rotation): return kin.angles(rotation)

    def target_pose(self, arm, joints, xyz, pitch, yaw, roll):
        current = kin.angles(kin.fk(arm, joints)[:3, :3])
        requested = [old if new is None else float(new) for old, new in zip(current, (pitch, yaw, roll))]
        target = np.eye(4); target[:3, :3] = kin.orientation(*requested)
        xyz = np.asarray(xyz, float)
        if xyz.shape != (3,) or not np.isfinite(xyz).all(): raise ValueError('three finite TCP coordinates required')
        target[:3, 3] = xyz
        return target

    def solve(self, arm, target, current, seed):
        from manipisa_robodojo.backend import IKSolution
        answer = kin.best_solution(arm, target, current, extra_seeds=[seed])
        return IKSolution(np.asarray(answer.q), answer.ok, answer.collides)

    def line_path(self, arm, current, target): return kin.line_path(arm, current, target)
    def joint_path_clear(self, arm, current, goal): return joint_path_clear(arm, current, goal)
    def interpolate(self, current, waypoints): return interpolate(current, waypoints)
    def command(self, gripper):
        if gripper not in (-1, 0, 1): raise ValueError('gripper must be -1, 0, or 1')
        return {-1: 1., 0: None, 1: 0.}[gripper]

    def opening(self, state, arm):
        value = np.asarray(state.get(f'{arm}_ee_joint_state', [0.]), dtype=float).ravel()
        if not len(value) or not np.isfinite(value[0]): raise ValueError('invalid gripper observation')
        return float(value[0])

    def _keep(self, state, arm):
        measured = self.opening(state, arm)
        previous = self.commands.get(arm)
        if previous is None: return measured
        if previous <= .05: return 0. if measured < .95 else measured
        if abs(measured - previous) <= .08: return previous
        return 0. if measured < previous else measured

    def act(self, state, targets, grippers):
        self.check_cancelled()
        get_status = getattr(self.primitives.env, 'get_status', None)
        if get_status and self.spent(get_status()):
            raise InterruptedError('native action budget is exhausted')
        packet = {}
        for arm in self.arms:
            packet[f'{arm}_arm_joint_state'] = kin.joints(targets.get(arm, self.joints(state, arm))).tolist()
            value = grippers.get(arm)
            command = self._keep(state, arm) if value is None else float(value)
            if not np.isfinite(command) or not 0 <= command <= 1: raise ValueError('invalid gripper target')
            self.commands[arm] = command
            packet[f'{arm}_ee_joint_state'] = [command]
        obs, _, done, info = self.primitives.env.step(packet)
        status = dict((info or {}).get('status') or {})
        if done: status['over'] = True
        return obs['state'], status

    def step(self, state, arm, joints, command):
        return self.act(state, {arm: joints}, {arm: command})

    def spent(self, status):
        if status.get('over'): return True
        return int(status.get('step', 0)) >= int(status.get('step_limit', 2**31))

    def check_cancelled(self): self.primitives._check_cancelled()

    def grip(self, arm='right', gripper=1, opening=None):
        if arm not in self.arms or gripper not in (-1, 1): raise ValueError('arm and signed open/close required')
        command = self.command(gripper)
        if opening is not None:
            if gripper != -1 or not 0 < float(opening) <= 1: raise ValueError('opening requires an open command and 0 < value <= 1')
            command = float(opening)
        state = self.observe(); before = previous = self.opening(state, arm)
        hold = {a: self.joints(state, a) for a in self.arms}
        for count in range(1, 11):
            state, status = self.act(state, hold, {arm: command})
            measured = self.opening(state, arm)
            if self.spent(status) or (count >= 2 and abs(measured - previous) < .004): break
            previous = measured
        holding = command == 0 and measured > .01
        return dict(arm=arm, gripper='closed' if command == 0 else 'open', opening=measured,
                    opening_before=before, holding=holding, width_m=(.0023 + .1091 * measured if holding else 0.) if command == 0 else None,
                    steps_used=count, task_success_verified=False)

    def home(self, start, arm='both', tol=.01, max_steps=25, lift=True):
        if arm not in (*self.arms, 'both'): raise ValueError('unknown arm')
        if not np.isfinite(tol) or tol <= 0 or not 1 <= int(max_steps) <= 75: raise ValueError('invalid home limits')
        selected = self.arms if arm == 'both' else (arm,)
        state = self.observe(); steps = 0; status = {}; lifted = {}
        # A vertical retreat is a best-effort clearance aid, never a new orientation.
        for a in selected if lift else ():
            q = self.joints(state, a)
            if np.max(np.abs(q - kin.joints(start[a]))) <= tol: continue
            wrist = kin.fk(a, q); target = wrist.copy(); target[:3, 3] = kin.tcp(wrist)
            if target[2, 3] >= .95: continue
            for dz in (.09, .06, .03):
                up = target.copy(); up[2, 3] += dz
                ways, error = self.line_path(a, q, up)
                if error is not None: continue
                for way in self.interpolate(q, ways):
                    if steps >= 75 or self.spent(status): break
                    state, status = self.step(state, a, way, None); steps += 1
                lifted[a] = dz
                break
        paths = {}
        for a in selected:
            q = self.joints(state, a)
            if not self.joint_path_clear(a, q, start[a]):
                return dict(arm=arm, reached=False, steps_used=steps, blocked='home path violates table clearance')
            paths[a] = self.interpolate(q, [start[a]])
        def error(): return max(float(np.max(np.abs(self.joints(state, a) - kin.joints(start[a])))) for a in selected)
        for index in range(int(max_steps)):
            if error() <= tol or self.spent(status) or steps >= 75: break
            targets = {a: paths[a][min(index, len(paths[a]) - 1)] for a in selected}
            state, status = self.act(state, targets, {}); steps += 1
        return dict(arm=arm, reached=error() <= tol, max_joint_error_rad=error(),
                    steps_used=steps, lifted_m=lifted, task_success_verified=False)
