"""One local DeepSeek + ManipISA episode against the pinned RoboTwin simulator."""

import argparse
import base64
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation
from bowl_grasp import BowlPickup, near_rim
from episode_records import summarize
from task_catalog import BOWL_COUNTS, SIMULATOR, task_limits
from policy_protocol import (PolicyClient, MODEL, ENDPOINT, MAX_ACTIONS, MAX_CALLS, MAX_QUERIES,
                             MAX_PROTOCOL_ERRORS, MAX_WALL_S)

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parents[1]
sys.path.insert(0, str(WORKSPACE / "src"))
from manipisa import (GraspHoldGoal, Instruction, JointState, Opcode, Pose, PoseGoal, Runtime, ShapeGoal,
                      StateSnapshot, Status)
from manipisa.types import AdapterError, PreparedTask, TERMINAL

ARMS = ('left', 'right')
CAMERAS = ('head_camera', 'left_camera', 'right_camera')
BOWL_PROMPT = '''Control the simulated dual-arm robot to nest all bowls specified by the task instruction into a single upright stack and open both grippers. The three images are head, left wrist, right wrist. The RGB-D estimates are camera measurements in meters, not ground truth. Use the latest region centers, pixels and rim heights, plus your observations, to decide what to do.

Use the supplied native action tools with the following parameter conventions:
* {"action":"pick","arm":"left","region":0,"edge_deg":180,"height_offset":-0.006,"tilt_deg":0}. Pick a rim from the current regions (zero-based list), then lift 0.10 m. edge_deg is the radial direction from the bowl center (0 is +world X, 90 is +Y, 180 is -X). Choose a reachable rim on the same side as the arm and grip radially. Aim the TCP a few mm below the upper rim; optionally tilt the approach inward, 0 to 30 degrees. Arms are named by world X, left negative/right positive. If a centered grasp does not retain the bowl, reassess the image and vary the rim point or the height.
* {"action":"place","arm":"left","center_xy":[0.0,0.0],"base_z":0.74}. Use an arm listed in registered_grasps. Move the held bowl upright above your desired XY center, lower its estimated underside to base_z, open the gripper and retreat. Table surface is at approximately z=0.74 for the clean scene. To stack, release the upper bowl with its base a little below the lower bowl's rim, allowing it to nest. If the destination is out of reach or close to another arm, stage the base bowl in the shared workspace first. Do not topple bowls. The pickup offset comes from the camera measurement.
* {"action":"move","arm":"left","xyz":[0,0,0.9]} or add "quat_wxyz":[w,x,y,z] to change orientation. This is the gripper-center TCP; local +X points along approach and local Y is the jaw separation axis. "straight":true requests a straight translation. Use this to recover or park an arm.
* {"action":"grip","arm":"left","value":1.0}. 0 closes, 1 opens. This command does not certify retention. Visually check after lifting.
* {"action":"done"} requests a completion check after you have verified the result visually. Continue if the evaluator reports incomplete.

Use a pick and a place when the images support them. If a rim blocks closing before the shape target is reached, a small straight upward move can check retention. Camera evidence can register that manual pickup. After every command you will get fresh images, robot state and execution feedback. Leave the other arm clear of the path. Never assume that the command succeeded just because it was requested.'''

GENERAL_PROMPT = '''Control the RoboTwin simulated dual-arm robot to complete the supplied instruction. Use the three RGB views in order: head, left wrist, right wrist. Robot positions and sampled depth coordinates are world meters. The clean table is approximately z=0.74. Left is negative world X and right is positive. Keep the other arm clear, watch for contacts, and verify progress from new observations.

Use the supplied native action tools with the following parameter conventions:
* {"action":"sample","camera":"head_camera","points":[[120,80],[124,80]]} gives world XYZ for up to 16 pixels from the latest public depth image. Use original [column,row] coordinates and the provided image dimensions. Sample landmarks around the object and destination. A surface point is not necessarily the center of an object. Preserve useful coordinates while reasoning across turns.
* {"action":"move","arm":"left","xyz":[-0.2,0,0.9]} moves the gripper-center TCP with its current orientation. Supply "yaw_deg":0 (jaw-separation axis along world +X), "yaw_deg":90 (along +Y), and optional "tilt_deg":0 to 90 (0 approaches straight down, positive tilts toward negative yaw direction), or supply "quat_wxyz":[w,x,y,z]. Local +X is the approach direction, local +Y is the jaw-separation axis. Use "straight":true for a short linear motion.
* {"action":"grip","arm":"left","value":0} closes the gripper, 1 opens it. A shape-target miss after closing can be contact. Verify any grasp by lifting or inspecting the views.
* {"action":"pick_point","arm":"left","xyz":[-0.2,0,0.79],"yaw_deg":90} opens, approaches from 8 cm back along the approach axis, moves in, closes and lifts 8 cm. Optional tilt or quaternion as above. Choose the TCP grasp center relative to the sampled surfaces. A thin object may require a horizontal pinch or separate move and grip commands.
* {"action":"place_point","arm":"left","xyz":[-0.1,0,0.79]} moves above the desired TCP, lowers, opens and retreats. The coordinates describe the TCP when releasing, accounting for the object's offset in the gripper. Its current orientation is used unless specified.
* {"action":"done"} requests a completion check after visual verification. Continue if the evaluator reports incomplete.

After each command you will see current views, robot state and the last actions and feedback. Use single moves and gripper commands for pressing, rotating, inserting, or coordinated handovers. Check the plan feedback and vary the approach or choose the other arm when it is unreachable.'''


class Simulator:
    def __init__(self, log, task, seed, profile):
        env = {name: value for name, value in os.environ.items() if name != 'DEEPSEEK_API_KEY'}
        command = ['bash', str(ROOT/'policy-worker.sh')]
        if os.name=='nt':
            script='/mnt/'+ROOT.drive[0].lower()+(ROOT/'policy-worker.sh').as_posix()[2:]
            command=['wsl.exe','-d',os.environ.get('MANIPISA_WSL_DISTRO','Ubuntu-22.04'),'--','bash',script]
            names=[x for x in env.get('WSLENV','').split(':') if x and not x.split('/')[0].startswith('MANIPISA_ROBOTWIN_')]
            env['WSLENV']=':'.join(names+['MANIPISA_ROBOTWIN_ROOT/p','MANIPISA_ROBOTWIN_PYTHON'])
        self.process = subprocess.Popen(
            command+['--task',task,'--seed',str(seed),'--profile',profile],
            cwd=WORKSPACE, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, env=env,
        )

    def receive(self):
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError('RoboTwin worker exited. See simulator.log')
        response = json.loads(line)
        if not response['ok']:
            raise RuntimeError(response['error'])
        return response['result']

    def call(self, method, **params):
        self.process.stdin.write((json.dumps({'method': method, **params}, allow_nan=False) + '\n').encode())
        self.process.stdin.flush()
        return self.receive()

    def close(self):
        self.process.stdin.close()
        try:
            self.process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            self.process.wait(timeout=10)


class RoboTwinAdapter:
    supports_grasp_hold = True

    def __init__(self, simulator):
        self.simulator = simulator
        self.state = simulator.call('state')
        self.pending = {}
        self.straight = False

    def observe(self):
        t = self.state['timestamp']
        arms = self.state['arms']
        return StateSnapshot(t, 0, state_source='public_robot_proprioception',
            frames={side: Pose(tuple(a['tcp'][:3]), tuple(a['tcp'][3:]), tuple(a['linear']),
                               tuple(a['angular']), t, source='public_robot_tcp') for side, a in arms.items()},
            joints={f'{side}_hand': JointState((a['jaw'],), (a['jaw_speed'],), t,
                    source='public_gripper_joint') for side, a in arms.items()})

    def prepare(self, command, snapshot):
        actor = command.actors[0]
        if command.operation == Opcode.MOVE:
            target = command.goal
            params = {'arm': actor, 'kind': 'move', 'pose': [*target.position, *target.orientation_wxyz]}
            if self.straight:
                params['constraint'] = [1, 1, 1, 0, 0, 0]
        elif command.operation in (Opcode.SHAPE_HAND, Opcode.CONTROL_GRASP):
            params = {'arm': actor.removesuffix('_hand'), 'kind': 'grip', 'target': command.goal.configuration[0]}
        else:
            raise AdapterError('UNSUPPORTED_CAPABILITY', str(command.operation))
        # A wide object can hold the jaw near the open goal while a closing drive
        # is still installed. Hand targets always need an actual native write;
        # only already-reached arm poses can skip planning.
        from manipisa.evidence import evaluate_goal
        plan_id = None
        if command.operation in (Opcode.CONTROL_GRASP, Opcode.SHAPE_HAND) or evaluate_goal(command, snapshot).evidence.truth.value != 'SATISFIED':
            plan = self.simulator.call('prepare', **params)
            if not plan['ready']:
                raise AdapterError('UNREACHABLE', f"cuRobo returned {plan['status']}")
            plan_id = plan['plan_id']
        return PreparedTask(frozenset([actor]), frozenset(), binding={'sent': False, 'plan_id': plan_id})

    def command(self, command, prepared):
        if not prepared.binding['sent'] and prepared.binding['plan_id'] is not None:
            self.pending[command.actors[0]] = prepared

    def hold(self, prepared):
        # SAPIEN retains the last installed arm and gripper drive targets during dwell.
        self.pending = {actor: item for actor, item in self.pending.items() if item is not prepared}
        if not prepared.binding['sent'] and prepared.binding['plan_id'] is not None:
            self.simulator.call('discard', plans=[prepared.binding['plan_id']])
            prepared.binding['plan_id'] = None

    def step(self):
        pending, self.pending = self.pending, {}
        if not pending:
            self.state = self.simulator.call('settle')
        else:
            self.state = self.simulator.call('execute', plans=[item.binding['plan_id'] for item in pending.values()])
            for item in pending.values():
                item.binding['sent'] = True


def finite_vector(values, size):
    data = np.asarray(values, dtype=float)
    if data.shape != (size,) or not np.isfinite(data).all():
        raise ValueError(f'Expected {size} finite numbers')
    return data


class Controller:
    def __init__(self, adapter, record, bowl_task):
        self.adapter = adapter
        self.runtime = Runtime(adapter)
        self.record = record
        self.holds = {}
        self.pickups = {}
        self.bowl_task = bowl_task

    def run(self, instruction, straight=False):
        return self.run_group([instruction], straight)[0]

    def run_group(self, instructions, straight=False):
        self.adapter.straight = straight
        before, started = self.adapter.state, time.monotonic()
        reports = [self.runtime.submit(instruction, replace_handle=self.holds.get(instruction.actors[0]))
                   for instruction in instructions]
        # Validate both plans before dispatching either side of a dual-arm command.
        rejected = any(report.status in TERMINAL and report.status != Status.SUCCEEDED for report in reports)
        for _ in range(400):
            if rejected or all(report.status in TERMINAL for report in reports) or self.adapter.state.get('task_success'):
                break
            self.runtime.step(return_snapshot=False)
            reports = [self.runtime.query(report.call_id) for report in reports]
        outcomes = []
        for instruction, report in zip(instructions, reports):
            actor = instruction.actors[0]
            if report.status not in TERMINAL:
                report = self.runtime.cancel(report.call_id)
            if report.control_handle is not None:
                self.holds[actor] = report.control_handle
            data = report.to_dict()
            self.record('runtime', report=data, target=instruction.goal.__dict__, straight=straight,
                        state_before=before, state=self.adapter.state['arms'], qpos=self.adapter.state.get('qpos'),
                        steps=self.adapter.state['steps'], elapsed_s=round(time.monotonic() - started, 6))
            outcomes.append({'status': report.status.value, 'reason': report.reason, 'detail': report.detail,
                             'task_success': self.adapter.state.get('task_success', False),
                             'errors': None if report.goal is None else report.goal.errors})
        return outcomes

    def move(self, arm, xyz, quat=None, straight=False):
        return self.run(self.move_instruction(arm, xyz, quat), straight)

    def move_instruction(self, arm, xyz, quat=None):
        position = finite_vector(xyz, 3)
        lower, upper = ([-.54, -.48, .735], [.54, .32, 1.23]) if self.bowl_task else (
            [-.65, -.58, .58], [.65, .42, 1.28])
        if not np.all(position >= lower) or not np.all(position <= upper):
            raise ValueError('TCP target outside local table workspace')
        orient = finite_vector(self.adapter.state['arms'][arm]['tcp'][3:] if quat is None else quat, 4)
        if abs(np.linalg.norm(orient) - 1) > 0.02:
            raise ValueError('Expected a unit wxyz quaternion')
        goal = PoseGoal(arm, tuple(position), tuple(orient / np.linalg.norm(orient)), position_tolerance=.010,
                        orientation_tolerance=.15, linear_speed_tolerance=None, angular_speed_tolerance=None)
        return Instruction(Opcode.MOVE, (arm,), goal, dwell_s=0, timeout_s=10,
                           max_joint_speed=None, hold_for_s=None)

    def grip_instruction(self, arm, value):
        value = float(value)
        if not 0 <= value <= 1:
            raise ValueError('Gripper command must be within [0, 1]')
        goal = GraspHoldGoal((value,)) if value <= .2 else ShapeGoal((value,), tolerance=.18, speed_tolerance=.30)
        opcode = Opcode.CONTROL_GRASP if value <= .2 else Opcode.SHAPE_HAND
        # Positive dwell prevents geometric satisfaction from finishing before dispatch.
        # RoboTwin ticks at 0.004 s; 0.001 s requires a fresh physical follow-up.
        return Instruction(opcode, (f'{arm}_hand',), goal,
                           dwell_s=.001 if opcode == Opcode.SHAPE_HAND else 0, timeout_s=10,
                           max_joint_speed=None, hold_for_s=None)

    def grip(self, arm, value, region=None):
        before = self.adapter.state
        outcome = self.run(self.grip_instruction(arm, value))
        return self.track_grip(arm, float(value), region, before, outcome)

    def track_grip(self, arm, value, region, before, outcome):
        dispatched = self.adapter.state['steps'] > before['steps']
        if value >= .8 and self.adapter.state['arms'][arm]['jaw'] >= .75:
            self.pickups.pop(arm, None)
        if value <= .2 and dispatched and region is not None and arm not in self.pickups:
            pickup = BowlPickup(tuple(before['arms'][arm]['tcp']), tuple(region['center_xy']), region['rim_z'], .74)
            self.pickups[arm] = pickup
            self.record('grasp_candidate', arm=arm, steps=self.adapter.state['steps'],
                        grip_status=outcome['status'], reference=pickup.__dict__)
        return {**outcome, 'dispatched': dispatched,
                'confirmation': 'closing_drive_delivered' if value <= .2 and outcome['status'] == Status.SUCCEEDED
                else 'shape_target_status', 'object_retention': 'verify_in_camera'}

    def observe_grasps(self, observed):
        registered = {}
        for arm, state in observed['arms'].items():
            if state['jaw'] >= .75:
                self.pickups.pop(arm, None)
            pickup = self.pickups.get(arm)
            if pickup is not None:
                evidence = pickup.match_lift(state, observed['regions'])
                if evidence is not None:
                    registered[arm] = evidence
        return registered

    def orientation(self, decision, default_yaw=None):
        if 'quat_wxyz' in decision:
            return decision['quat_wxyz']
        if 'yaw_deg' not in decision and default_yaw is None:
            if 'tilt_deg' in decision:
                raise ValueError('Specify yaw_deg with tilt_deg')
            return None
        yaw = float(decision.get('yaw_deg', default_yaw))
        tilt = float(decision.get('tilt_deg', 0))
        if not np.isfinite(yaw) or not 0 <= tilt <= 90:
            raise ValueError('Invalid grasp orientation')
        edge, angle = np.deg2rad([yaw, tilt])
        radial = np.array([np.cos(edge), np.sin(edge), 0.0])
        x = np.array([0, 0, -np.cos(angle)]) - np.sin(angle) * radial
        y = np.cos(angle) * radial + np.array([0, 0, -np.sin(angle)])
        return np.roll(Rotation.from_matrix(np.stack([x, y, np.cross(x, y)], axis=1)).as_quat(), 1)

    def sample(self, decision, observed):
        camera, points = decision['camera'], decision['points']
        if camera not in CAMERAS or not isinstance(points, list) or not 1 <= len(points) <= 16:
            raise ValueError('Specify a camera and one to sixteen pixels')
        width, height = observed['image_sizes'][camera]
        if any(not isinstance(point, list) or len(point) != 2 or any(type(v) is not int for v in point)
               or not (0 <= point[0] < width and 0 <= point[1] < height) for point in points):
            raise ValueError(f'Pixels must be integer [u, v] inside the {width}x{height} image')
        return self.adapter.simulator.call('sample_pixels', camera=camera, points=points)

    def execute(self, decision, observed):
        action = decision['action']
        if action == 'sample' and not self.bowl_task:
            return self.sample(decision, observed)
        if action == 'dual_move':
            instructions = [self.move_instruction(arm, decision[f'{arm}_xyz'], decision.get(f'{arm}_quat_wxyz'))
                            for arm in ARMS]
            return dict(zip(ARMS, self.run_group(instructions, decision.get('straight') is True)))
        if action == 'dual_grip':
            before = self.adapter.state
            instructions = [self.grip_instruction(arm, decision[f'{arm}_value']) for arm in ARMS]
            outcomes = self.run_group(instructions)
            return {arm: self.track_grip(arm, decision[f'{arm}_value'],
                    near_rim(observed['arms'][arm]['tcp'], observed['regions']), before, outcome)
                    for arm, outcome in zip(ARMS, outcomes)}
        arm = decision.get('arm')
        if arm not in ARMS:
            raise ValueError('Specify a left or right arm')
        if action == 'move':
            return self.move(arm, decision['xyz'], self.orientation(decision), decision.get('straight') is True)
        if action == 'grip':
            return self.grip(arm, decision['value'], near_rim(observed['arms'][arm]['tcp'], observed['regions']))
        if action in ('pick_point', 'place_point') and not self.bowl_task:
            goal = finite_vector(decision['xyz'], 3)
            quat = self.orientation(decision, default_yaw=0 if action == 'pick_point' else None)
            above = goal + [0, 0, .08]
            if action == 'pick_point':
                wxyz = finite_vector(quat, 4)
                if abs(np.linalg.norm(wxyz) - 1) > .02:
                    raise ValueError('Expected a unit wxyz quaternion')
                approach = goal - Rotation.from_quat(np.roll(wxyz, -1)).apply([.08, 0, 0])
                program = [('open', lambda: self.grip(arm, 1)), ('approach', lambda: self.move(arm, approach, quat)),
                           ('descend', lambda: self.move(arm, goal, quat, straight=True)),
                           ('close', lambda: self.grip(arm, 0)),
                           ('lift', lambda: self.move(arm, above, quat, straight=True))]
            else:
                program = [('transfer', lambda: self.move(arm, above, quat)),
                           ('lower', lambda: self.move(arm, goal, quat, straight=True)),
                           ('release', lambda: self.grip(arm, 1)),
                           ('retreat', lambda: self.move(arm, above, quat, straight=True))]
        elif action == 'pick' and self.bowl_task:
            region_id = decision['region']
            if type(region_id) is not int or not 0 <= region_id < len(observed['regions']):
                raise ValueError('Select an index in the current RGB-D regions')
            region = observed['regions'][region_id]
            edge = np.deg2rad(float(decision['edge_deg']))
            tilt = float(decision.get('tilt_deg', 0))
            height = float(decision.get('height_offset', -0.006))
            if not 0 <= tilt <= 30 or not -.025 <= height <= .012 or not np.isfinite(edge):
                raise ValueError('Invalid rim approach')
            radial = np.array([np.cos(edge), np.sin(edge), 0.0])
            angle = np.deg2rad(tilt)
            x = np.array([0, 0, -np.cos(angle)]) - np.sin(angle) * radial
            y = np.cos(angle) * radial + np.array([0, 0, -np.sin(angle)])
            quat_xyzw = Rotation.from_matrix(np.stack([x, y, np.cross(x, y)], axis=1)).as_quat()
            quat = np.roll(quat_xyzw, 1)
            rim = np.array([*region['center_xy'], region['rim_z'] + height]) + region['radius'] * radial
            approach = rim - .09 * x
            lift = rim + [0, 0, .10]
            program = [('open', lambda: self.grip(arm, 1)), ('approach', lambda: self.move(arm, approach, quat)),
                       ('descend', lambda: self.move(arm, rim, quat, straight=True)),
                       ('close', lambda: self.grip(arm, 0, region)), ('lift', lambda: self.move(arm, lift, quat, straight=True))]
        elif action == 'place' and self.bowl_task:
            if arm not in observed['registered_grasps']:
                raise ValueError('No camera-confirmed lifted bowl for this arm. Verify retention with an upward move.')
            base = float(decision['base_z'])
            if not 0.735 <= base <= .90:
                raise ValueError('Estimated bowl base must be near the table')
            tcp = observed['arms'][arm]['tcp']
            offset, quat = self.pickups[arm].placement_offset(tcp), tcp[3:]
            goal = np.array([*finite_vector(decision['center_xy'], 2), base]) + offset
            above = goal + [0, 0, .09]
            program = [('transfer', lambda: self.move(arm, above, quat)),
                       ('lower', lambda: self.move(arm, goal, quat, straight=True)),
                       ('release', lambda: self.grip(arm, 1)),
                       ('retreat', lambda: self.move(arm, above, quat, straight=True))]
        else:
            raise ValueError(f'Unknown action {action!r}')
        results = {}
        for name, operation in program:
            outcome = operation()
            results[name] = outcome
            if outcome.get('task_success'):
                break
            if outcome['status'] != Status.SUCCEEDED:
                break
        return results


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def main():
    parser = argparse.ArgumentParser()
    limits = task_limits()
    parser.add_argument('--task', choices=limits, default='stack_bowls_two')
    parser.add_argument('--seed', type=int, default=100000)
    parser.add_argument('--max-turns', type=int, help='Legacy total model-call cap')
    parser.add_argument('--max-actions', type=int, default=MAX_ACTIONS)
    parser.add_argument('--max-calls', type=int, default=MAX_CALLS)
    parser.add_argument('--max-queries', type=int, default=MAX_QUERIES)
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--model', choices=('deepseek-flash', 'gpt-6-astra'), default='deepseek-flash')
    args = parser.parse_args()
    call_limit = args.max_turns or args.max_calls
    bowl_count, step_limit = BOWL_COUNTS.get(args.task), limits[args.task]
    key = os.environ.get('DEEPSEEK_API_KEY')
    if not args.preflight and args.model == 'deepseek-flash' and not key:
        raise RuntimeError('DEEPSEEK_API_KEY is unavailable')
    output = args.output or ROOT / 'policy-runs' / datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    output.mkdir(parents=True, exist_ok=False)
    print(f'Run directory {output}', flush=True)

    def record(kind, **data):
        with (output / 'events.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps({'event': kind, 'utc': utc_now(), 'monotonic': time.monotonic(), **data},
                                    ensure_ascii=False, allow_nan=False) + '\n')

    def capture(simulator, controller, label):
        obs = simulator.call('observe')
        obs['registered_grasps'] = controller.observe_grasps(obs)
        obs['image_sizes'] = {}
        for camera, png in obs['images'].items():
            image = base64.b64decode(png)
            (output / f'{label}-{camera}.png').write_bytes(image)
            obs['image_sizes'][camera] = struct.unpack('>II', image[16:24])
        record('observation', label=label, regions=obs['regions'], arms=obs['arms'], qpos=obs.get('qpos'),
               registered_grasps=obs['registered_grasps'], steps=obs['steps'], simulation_time_s=obs['timestamp'])
        return obs

    with (output / 'simulator.log').open('wb') as log:
        sim = Simulator(log, args.task, args.seed, 'demo_clean')
        history = []
        task_started = None
        client = None
        result = {'task': args.task, 'mode': 'preflight' if args.preflight else 'policy', 'model_calls': 0,
                  'action_decisions': 0, 'depth_queries': 0, 'protocol_errors': 0,
                  'rejected_completion_claims': 0}
        try:
            provenance = sim.receive()
            task_source = SIMULATOR / 'envs' / f'{args.task}.py'
            instruction_source = SIMULATOR / 'description' / 'task_instruction' / f'{args.task}.json'
            if (provenance['task'], provenance['profile'], provenance['seed']) != (args.task, 'demo_clean', args.seed) or (
                hashlib.sha256(task_source.read_bytes()).hexdigest() != provenance['task_source_sha256']
            ):
                raise RuntimeError('RoboTwin task identity or source mismatch')
            files = {str(p.relative_to(WORKSPACE)): hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in [*sorted((WORKSPACE/'src/manipisa').rglob('*.py')), *sorted(ROOT.glob('*.py'))]}
            manifest = {'model': args.model, 'reasoning_effort': 'high', 'runtime': sys.modules['manipisa'].__file__,
                        'controller_python': sys.executable, 'render': 'WSL SAPIEN 3.0.3 software raster',
                        'observation': 'public RGB-D cameras and robot proprioception',
                        'skill_profile': ('RGB-D rim pick and placement with visual registration' if bowl_count else
                                          'public depth pixel sampling and general Cartesian move, pick and place'),
                        'instruction_source': provenance['public_language']['source'],
                        'public_language': provenance['public_language'],
                        'checker_cadence': 'action boundaries' if bowl_count else 'every physics tick during action and settle',
                        'interface': 'ManipISA Runtime, RoboTwin cuRobo, native dense drive, one count per dispatched primitive',
                        'endpoint': ENDPOINT, 'action_protocol': 'native strict function tools, full conversation',
                        'launch_gpu_free_mib': os.environ.get('MANIPISA_ROBOTWIN_START_FREE_MIB'),
                        'budget': {'max_actions': args.max_actions, 'max_model_calls': call_limit,
                                   'max_depth_queries': args.max_queries, 'max_wall_s': MAX_WALL_S},
                        'gripper_control': 'ManipISA CONTROL_GRASP for persistent close, SHAPE_HAND for opening',
                        'gripper_target_delivery': 'All grip targets are prepared; positive opening dwell requires native target dispatch before completion',
                        'completion_policy': 'done requests a checker evaluation; only checker success completes the task',
                        'simulator': provenance,
                        'files': files}
            if args.model == 'gpt-6-astra':
                from astra_policy import AstraClient, ENDPOINT as ASTRA_ENDPOINT
                manifest.update(endpoint=ASTRA_ENDPOINT, action_protocol='WSL Codex native dynamic tools, persistent conversation',
                    context_policy='native agent history and automatic compaction; earlier images retained by native agent',
                    transport_difference='Codex Responses transport and native context replace DeepSeek chat/completions')
            (output / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
            controller = Controller(RoboTwinAdapter(sim), record, bool(bowl_count))
            task_started = time.monotonic()
            result['task_start_utc'] = utc_now()
            observed = capture(sim, controller, 'initial')
            score = sim.call('score')
            record('score', turn=0, **score)
            result.update(score)
            print(f'Initial RGB-D regions {observed["regions"]}, budget {score["step_limit"]}', flush=True)
            if score['steps'] or score['step_limit'] != step_limit:
                raise RuntimeError(f'Unexpected initial scorer state {score}')
            if args.preflight:
                if bowl_count and len(observed['regions']) != bowl_count:
                    raise RuntimeError(f'Expected {bowl_count} visible bowl regions in the clean preflight')
                if sim.call('state')['timestamp'] != observed['timestamp']:
                    raise RuntimeError('Simulation clock advanced without a physics step')
                settled = sim.call('settle')
                if settled['timestamp'] <= observed['timestamp'] or settled['steps'] != 0:
                    raise RuntimeError('Idle physics did not advance the clock independently of commands')
                result['preflight'] = 'passed'
                return
            instruction = provenance['public_language']['instruction']
            prompt = BOWL_PROMPT if bowl_count else GENERAL_PROMPT
            client = (AstraClient(None, prompt, bool(bowl_count), output) if args.model == 'gpt-6-astra'
                      else PolicyClient(key, prompt, bool(bowl_count)))
            consecutive_protocol_errors = 0
            for turn in range(1, call_limit + 1):
                if args.model == 'gpt-6-astra':
                    from astra_metering import read_account
                    native = read_account(output)
                    if native and native['native_model_requests'] >= call_limit:
                        result['termination'] = 'local_model_call_budget'
                        break
                if score['success'] or score['steps'] >= score['step_limit']:
                    break
                if result['action_decisions'] >= args.max_actions:
                    result['termination'] = 'local_action_decision_budget'
                    break
                if time.monotonic() - task_started >= MAX_WALL_S:
                    result['termination'] = 'local_wall_time_budget'
                    break
                print(f'Calling {args.model} high turn {turn}, native commands {score["steps"]}', flush=True)
                result['model_calls'] += 1
                budget = {'actions_remaining': args.max_actions - result['action_decisions'],
                          'depth_queries_remaining': args.max_queries - result['depth_queries'],
                          'api_calls_remaining': call_limit - result['model_calls']}
                decision, usage, request = client.decide(instruction, observed, history, budget, record, turn)
                print(f'Turn {turn}: {decision}', flush=True)
                record('decision', turn=turn, decision=decision, usage=usage, **request)
                result['native_model_calls'] = result.get('native_model_calls', 0) + request.get('native_model_calls', 1)
                if decision.get('action') == 'invalid':
                    result['protocol_errors'] += 1
                    consecutive_protocol_errors += 1
                    feedback = {'protocol_error': decision['protocol_error'],
                                'recovery': 'Call one of the supplied native action tools with complete arguments.'}
                    client.feedback(feedback)
                    record('feedback', turn=turn, feedback=feedback)
                    history.append({'decision': decision, 'feedback': feedback})
                    if consecutive_protocol_errors >= MAX_PROTOCOL_ERRORS:
                        raise RuntimeError('policy_protocol_failure: three consecutive unusable responses')
                    continue
                consecutive_protocol_errors = 0
                if decision.get('action') == 'abort':
                    score = sim.call('score')
                    record('score', turn=turn, **score)
                    result.update(score)
                    result['termination'] = 'task_success' if score['success'] else 'model_aborted'
                    result['abort_note'] = decision.get('note')
                    feedback = {'episode_finished': True, 'task_success': bool(score['success']),
                                'reason': 'model_reported_failure'}
                    client.feedback(feedback)
                    record('feedback', turn=turn, feedback=feedback)
                    break
                if decision.get('action') == 'done':
                    score = sim.call('score')
                    record('score', turn=turn, **score)
                    result.update(score)
                    feedback = {'episode_finished': bool(score['success']), 'task_success': bool(score['success'])}
                    if score['success']:
                        result['termination'] = 'task_success'
                    else:
                        result['rejected_completion_claims'] += 1
                        feedback['completion_claim_rejected'] = True
                        feedback['next_step'] = ('The task evaluator still reports incomplete. Re-examine the images '
                                                 'and execute a corrective action using the remaining budget.')
                    client.feedback(feedback)
                    record('feedback', turn=turn, feedback=feedback)
                    history.append({'decision': decision, 'feedback': feedback})
                    if score['success']:
                        break
                    observed = capture(sim, controller, f'turn-{turn:02}')
                    continue
                try:
                    if decision['action'] == 'sample' and result['depth_queries'] >= args.max_queries:
                        raise ValueError('Depth query budget exhausted. Use measured landmarks and execute a physical action.')
                    feedback = controller.execute(decision, observed)
                    result['depth_queries' if decision['action'] == 'sample' else 'action_decisions'] += 1
                except (ValueError, KeyError, TypeError) as exc:
                    feedback = {'invalid': str(exc)}
                client.feedback(feedback)
                history.append({'decision': decision, 'feedback': feedback})
                record('feedback', turn=turn, feedback=feedback)
                observed = capture(sim, controller, f'turn-{turn:02}')
                score = sim.call('score')
                record('score', turn=turn, **score)
                result.update(score)
                print(f'Feedback {feedback}, registered grasps {list(observed["registered_grasps"])}, score {score}', flush=True)
            default_end = ('initial_task_success' if not result['model_calls'] else 'task_success') if score['success'] else (
                'action_budget' if score['steps'] >= score['step_limit'] else 'local_model_call_budget')
            result.setdefault('termination', default_end)
            capture(sim, controller, 'final')
            result.update(sim.call('score'))
        except Exception as exc:
            result['error'] = f'{type(exc).__name__}: {exc}'
            raise
        finally:
            if client is not None and hasattr(client, 'close'):
                client.close()
            if task_started is not None:
                result.update(task_end_utc=utc_now(), wall_time_s=round(time.monotonic() - task_started, 3))
            (output / 'result.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
            sim.close()
            if (output / 'manifest.json').is_file() and (output / 'events.jsonl').is_file():
                summarize(output)
            print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
