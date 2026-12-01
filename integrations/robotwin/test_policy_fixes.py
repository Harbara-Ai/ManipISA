"""Offline regressions for the failed-batch protocol and execution defects."""

import copy
import base64
from contextlib import redirect_stdout
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from policy_protocol import PolicyClient, action_tools, decode_action
from public_instruction import build_public_instruction


ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('robotwin_policy', ROOT / 'run-policy.py')
host = importlib.util.module_from_spec(spec)
spec.loader.exec_module(host)


class FakeSimulator:
    def __init__(self, reject_arm=None):
        self.state = {'timestamp': 0., 'steps': 0, 'task_success': False, 'qpos': {},
            'arms': {arm: {'tcp': [x, 0., .9, 1., 0., 0., 0.], 'jaw': .8, 'jaw_speed': 0.,
                          'linear': [0., 0., 0.], 'angular': [0., 0., 0.]}
                     for arm, x in [('left', -.2), ('right', .2)]}}
        self.plans, self.dispatched = {}, []
        self.reject_arm = reject_arm
        self.next_plan = 0

    def call(self, method, **params):
        if method == 'prepare':
            if params['arm'] == self.reject_arm:
                return {'ready': False, 'status': 'Fail'}
            self.next_plan += 1
            self.plans[self.next_plan] = params
            return {'ready': True, 'plan_id': self.next_plan}
        if method == 'discard':
            for plan in params['plans']:
                self.plans.pop(plan, None)
            return {'discarded': True}
        if method == 'execute':
            self.dispatched.append(list(params['plans']))
            for plan in params['plans']:
                goal = self.plans.pop(plan)
                arm = self.state['arms'][goal['arm']]
                if goal['kind'] == 'move':
                    arm['tcp'] = list(goal['pose'])
                else:
                    arm['jaw'] = .6 if goal['target'] <= .2 else goal['target']
            self.state['steps'] += 1
            self.state['timestamp'] += 1.
        elif method == 'settle':
            self.state['timestamp'] += .048
        elif method != 'state':
            raise ValueError(method)
        return copy.deepcopy(self.state)


class PolicyFixTests(unittest.TestCase):
    def controller(self, reject_arm=None):
        simulator = FakeSimulator(reject_arm)
        return simulator, host.Controller(host.RoboTwinAdapter(simulator), lambda *a, **k: None, False)

    def test_blocked_close_confirms_delivery_and_preserves_drive(self):
        simulator, controller = self.controller()
        outcome = controller.grip('left', 0)
        self.assertEqual(outcome['status'], 'SUCCEEDED')
        self.assertEqual(outcome['confirmation'], 'closing_drive_delivered')
        self.assertEqual(controller.adapter.state['arms']['left']['jaw'], .6)
        self.assertEqual(outcome['object_retention'], 'verify_in_camera')
        self.assertEqual(len(simulator.dispatched), 1)

    def test_opening_explicitly_transfers_persistent_hold(self):
        simulator, controller = self.controller()
        controller.grip('left', 0)
        old_handle = controller.holds['left_hand']
        self.assertEqual(controller.grip('left', 1)['status'], 'SUCCEEDED')
        self.assertEqual(controller.runtime.query_grasp(old_handle)['state'], 'TRANSFERRED')
        self.assertEqual(controller.adapter.state['arms']['left']['jaw'], 1)

    def test_blocked_open_preserves_candidate_for_subsequent_visual_lift(self):
        class BlockedOpenSimulator(FakeSimulator):
            def call(self, method, **params):
                opening = method == 'execute' and any(
                    self.plans[plan]['kind'] == 'grip' and self.plans[plan]['target'] >= .8
                    for plan in params.get('plans', []))
                result = super().call(method, **params)
                if opening:
                    self.state['arms']['left']['jaw'] = .55
                    result['arms']['left']['jaw'] = .55
                return result
        simulator = BlockedOpenSimulator()
        simulator.state['arms']['left']['tcp'][2] = .78
        controller = host.Controller(host.RoboTwinAdapter(simulator), lambda *a, **k: None, True)
        candidate = host.BowlPickup(tuple(controller.adapter.state['arms']['left']['tcp']), (-.2, 0), .788, .74)
        controller.pickups['left'] = candidate
        opening = controller.grip('left', 1)
        self.assertEqual(opening['reason'], 'TIMEOUT')
        self.assertIs(controller.pickups['left'], candidate)
        self.assertEqual(controller.move('left', [-.2, 0, .88])['status'], 'SUCCEEDED')
        observed = {**controller.adapter.state, 'regions': [
            {'center_xy': [-.2, 0], 'rim_z': .888, 'pixel': [10, 10]}]}
        self.assertIn('left', controller.observe_grasps(observed))

    def test_dual_move_dispatches_both_plans_in_one_dense_action(self):
        simulator, controller = self.controller()
        outcome = controller.execute({'action': 'dual_move', 'left_xyz': [-.3, .1, .95],
                                      'right_xyz': [.3, .1, .95], 'straight': False}, {})
        self.assertTrue(all(value['status'] == 'SUCCEEDED' for value in outcome.values()))
        self.assertEqual(len(simulator.dispatched), 1)
        self.assertEqual(len(simulator.dispatched[0]), 2)
        self.assertEqual(controller.adapter.state['steps'], 1)

    def test_rejected_second_arm_prevents_first_arm_dispatch(self):
        simulator, controller = self.controller('right')
        outcome = controller.execute({'action': 'dual_move', 'left_xyz': [-.3, .1, .95],
                                      'right_xyz': [.3, .1, .95]}, {})
        self.assertEqual(outcome['right']['reason'], 'UNREACHABLE')
        self.assertEqual(simulator.dispatched, [])
        self.assertFalse(simulator.plans)

    def test_native_tool_parses_without_text_content(self):
        message = {'content': None, 'tool_calls': [{'id': 'fixture', 'type': 'function', 'function': {
            'name': 'move', 'arguments': json.dumps({'arm': 'left', 'xyz': [-.2, 0, .9],
                'quat_wxyz': [], 'straight': False, 'note': 'fixture'})}}]}
        decision = decode_action(message, 'tool_calls', {'move'})
        self.assertEqual(decision['action'], 'move')
        self.assertNotIn('quat_wxyz', decision)

    def test_truncated_tool_is_never_dispatched(self):
        self.assertEqual(decode_action({'tool_calls': []}, 'length', {'move'})['action'], 'invalid')

    def test_dsml_response_gets_protocol_error(self):
        decision = decode_action({'content': '</DSML calls>'}, 'stop', {'move'})
        self.assertEqual(decision['action'], 'invalid')
        self.assertIn('protocol_error', decision)

    def test_strict_schemas_require_all_properties(self):
        for tool in action_tools(False) + action_tools(True):
            function = tool['function']
            self.assertTrue(function['strict'])
            schema = function['parameters']
            self.assertEqual(set(schema['required']), set(schema['properties']))
            self.assertFalse(schema['additionalProperties'])

    def test_tool_feedback_and_thinking_roundtrip_without_reasoning_in_logs(self):
        captured, records = [], []
        response = {'id': 'fixture-response', 'model': 'deepseek-flash', 'choices': [{
            'finish_reason': 'tool_calls', 'message': {'role': 'assistant', 'content': None,
                'reasoning_content': 'fixture reasoning',
                'tool_calls': [{'id': 'fixture-call', 'type': 'function', 'function': {'name': 'grip',
                    'arguments': '{"arm":"left","value":0,"note":"fixture"}'}}]}}], 'usage': {}}
        def send(request, **kwargs):
            captured.append(json.loads(request.data))
            return io.BytesIO(json.dumps(response).encode())
        client = PolicyClient('fixture-key', 'fixture prompt', False)
        obs = {'regions': [], 'arms': {}, 'registered_grasps': {}, 'image_sizes': {},
               'images': {camera: 'fixture' for camera in host.CAMERAS}}
        with patch('policy_protocol.urlopen', send):
            client.decide('fixture', obs, [], {}, lambda *a, **k: records.append(k), 1)
            client.feedback({'status': 'SUCCEEDED'})
            client.decide('fixture', obs, [], {}, lambda *a, **k: records.append(k), 2)
        self.assertTrue(any(message.get('reasoning_content') == 'fixture reasoning'
                            for message in captured[1]['messages']))
        self.assertTrue(any(message['role'] == 'tool' for message in captured[1]['messages']))
        self.assertNotIn('reasoning_content', json.dumps(records))
        self.assertNotIn('response_format', captured[0])
        self.assertNotIn('last_commands', json.loads(captured[1]['messages'][-1]['content'][0]['text']))

    def test_context_checkpoint_retains_public_measurements_and_excludes_reasoning(self):
        client = PolicyClient('fixture-key', 'fixture prompt', False)
        client.messages.extend([
            {'role': 'assistant', 'content': None, 'reasoning_content': 'private fixture reasoning',
             'tool_calls': [{'id': 'fixture', 'function': {'name': 'sample', 'arguments': '{}'}}]},
            {'role': 'tool', 'tool_call_id': 'fixture', 'content': '{"xyz":[0.1,0.2,0.8]}'},
        ])
        records = []
        client.last_prompt_tokens = 600000
        client.checkpoint(lambda *a, **k: records.append(k), 12)
        text = json.dumps(client.messages)
        self.assertIn('0.1', text)
        self.assertNotIn('private fixture reasoning', text)
        self.assertNotIn('reasoning_content', json.dumps(records))
        self.assertEqual(client.context_epoch, 1)
        self.assertEqual(client.last_prompt_tokens, 0)

    def test_checkpoint_waits_for_pending_tool_feedback(self):
        client = PolicyClient('fixture-key', 'fixture prompt', False)
        client.pending = [{'id': 'fixture'}]
        with self.assertRaises(RuntimeError):
            client.checkpoint(lambda *a, **k: None, 12)

    def test_rejected_completion_requires_physical_dispatch_before_rechecking(self):
        captured = []
        response = {'id': 'fixture', 'model': 'deepseek-flash', 'choices': [{
            'finish_reason': 'tool_calls', 'message': {'role': 'assistant', 'content': None,
                'reasoning_content': 'fixture', 'tool_calls': [{'id': 'fixture', 'type': 'function',
                    'function': {'name': 'sample', 'arguments': '{"camera":"head_camera","points":[[0,0]],"note":"fixture"}'}}]}}],
            'usage': {'prompt_tokens': 1}}
        def send(request, **kwargs):
            captured.append(json.loads(request.data))
            return io.BytesIO(json.dumps(response).encode())
        client = PolicyClient('fixture-key', 'fixture', False)
        obs = {'regions': [], 'arms': {}, 'registered_grasps': {}, 'image_sizes': {}, 'steps': 5,
               'images': {camera: 'fixture' for camera in host.CAMERAS}}
        client.last_observation_steps = 5
        client.feedback({'completion_claim_rejected': True})
        with patch('policy_protocol.urlopen', send):
            client.decide('fixture', obs, [], {}, lambda *a, **k: None, 1)
            client.feedback({'samples': []})
            obs['steps'] = 6
            client.decide('fixture', obs, [], {}, lambda *a, **k: None, 2)
        self.assertNotIn('done', {tool['function']['name'] for tool in captured[0]['tools']})
        self.assertIn('done', {tool['function']['name'] for tool in captured[1]['tools']})

    def scripted_episode(self, decisions):
        feedback = []
        class EpisodeSimulator(FakeSimulator):
            def __init__(self, log, task, seed, profile):
                super().__init__()
                self.task, self.seed, self.profile = task, seed, profile

            def receive(self):
                source = host.SIMULATOR / 'envs' / f'{self.task}.py'
                return {'task': self.task, 'profile': self.profile, 'seed': self.seed,
                    'task_source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                    'public_language': {'source': 'fixture', 'instruction': 'fixture instruction'},
                    'pins': {'robotwin_commit': 'fixture'}}

            def close(self):
                pass

            def call(self, method, **params):
                if method == 'score':
                    return {'success': self.state['task_success'], 'steps': self.state['steps'],
                            'step_limit': 400, 'physics_ticks': int(self.state['timestamp'] * 250)}
                if method == 'observe':
                    png = base64.b64encode(
                        b'\x89PNG\r\n\x1a\n' + b'\0\0\0\rIHDR' + b'\0\0\0\1\0\0\0\1').decode()
                    return {**copy.deepcopy(self.state), 'regions': [],
                            'images': {camera: png for camera in host.CAMERAS}}
                result = super().call(method, **params)
                if method == 'execute':
                    self.state['task_success'] = True
                    result['task_success'] = True
                return result

        class EpisodeClient:
            def __init__(self, *args):
                pass

            def decide(self, instruction, obs, history, budget, record, turn):
                record('model_input', turn=turn, observation_and_history={'instruction': instruction})
                record('model_attempt', turn=turn, attempt=1, elapsed_s=0, status='response',
                       request_id=f'fixture-{turn}')
                decision = decisions[turn - 1]
                return decision, {'prompt_tokens': 1, 'completion_tokens': 1, 'total_tokens': 2}, {
                    'request_id': f'fixture-{turn}', 'finish_reason': 'tool_calls'}

            def feedback(self, outcome):
                feedback.append(outcome)

        with tempfile.TemporaryDirectory() as temporary:
            benchmark=Path(temporary)/'benchmark';(benchmark/'envs').mkdir(parents=True)
            (benchmark/'envs/adjust_bottle.py').write_text('# Synthetic test task\n')
            self.addCleanup(patch.stopall)
            patch.object(host,'SIMULATOR',benchmark).start()
            patch.object(host,'task_limits',lambda:{'adjust_bottle':400}).start()
            output = Path(temporary) / 'episode'
            with patch.object(host, 'Simulator', EpisodeSimulator), patch.object(host, 'PolicyClient', EpisodeClient), (
                patch.object(host.sys, 'argv', ['run-policy.py', '--task', 'adjust_bottle',
                                               '--max-calls', '4', '--output', str(output)])
            ), patch.dict(host.os.environ, {'DEEPSEEK_API_KEY': 'fixture-key'}), redirect_stdout(io.StringIO()):
                host.main()
            result = json.loads((output / 'result.json').read_text())
        return result, feedback

    def test_false_done_continues_through_normal_episode_entry_point(self):
        result, feedback = self.scripted_episode([
            {'action': 'done'}, {'action': 'move', 'arm': 'left', 'xyz': [-.3, 0., .95]}])
        self.assertTrue(result['success'])
        self.assertEqual(result['termination'], 'task_success')
        self.assertEqual(result['model_calls'], 2)
        self.assertEqual(result['rejected_completion_claims'], 1)
        self.assertTrue(feedback[0]['completion_claim_rejected'])
        self.assertFalse(feedback[0]['episode_finished'])

    def test_explicit_failure_exit_retains_false_official_score(self):
        result, feedback = self.scripted_episode([{'action': 'abort', 'note': 'Fixture has no safe recovery'}])
        self.assertFalse(result['success'])
        self.assertEqual(result['termination'], 'model_aborted')
        self.assertEqual(result['model_calls'], 1)
        self.assertEqual(result['action_decisions'], 0)
        self.assertEqual(feedback[0]['reason'], 'model_reported_failure')

    def test_object_ab_instruction_binds_appearance_without_pose_access(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'envs').mkdir()
            (root / 'description/task_instruction').mkdir(parents=True)
            (root / 'envs/fixture.py').write_text(
                'def play_once(self):\n self.info["info"] = {"{A}": self.name_a, "{B}": self.name_b, "{a}": str(arm)}')
            (root / 'description/task_instruction/fixture.json').write_text(json.dumps({
                'full_description': 'place object A left of object B',
                'seen': ['put {A} left of {B}', 'use {a} to place {A} left of {B}']}))
            result = build_public_instruction(root, 'fixture', SimpleNamespace(name_a='red block', name_b='blue block'), 100000)
            self.assertEqual(result['instruction'], 'put red block left of blue block')
            self.assertNotIn('{a}', result['labels'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
