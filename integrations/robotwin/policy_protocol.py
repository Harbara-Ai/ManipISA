"""DeepSeek native action tools, with the full tool conversation kept in memory."""

import json
import time
from datetime import datetime, timezone
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


MODEL = 'deepseek-flash'
ENDPOINT = 'https://api.deepseek.com/beta/chat/completions'
MAX_CALLS = 256
MAX_ACTIONS = 128
MAX_QUERIES = 64
MAX_PROTOCOL_ERRORS = 3
MAX_WALL_S = 3 * 3600
CONTEXT_CHECKPOINT_TOKENS = 600000
CAMERAS = ('head_camera', 'left_camera', 'right_camera')


def action_tools(bowls):
    number = {'type': 'number'}
    vector = {'type': 'array', 'items': number}
    arm = {'type': 'string', 'enum': ['left', 'right']}
    orientation = {**vector, 'description': 'Unit world wxyz quaternion, or [] to keep current orientation.'}
    specs = {
        'move': ('Move one gripper TCP to world XYZ.', {
            'arm': arm, 'xyz': vector, 'quat_wxyz': orientation, 'straight': {'type': 'boolean'}}),
        'grip': ('Set one gripper opening. Zero installs a persistent closing target, one opens.', {
            'arm': arm, 'value': {**number, 'minimum': 0, 'maximum': 1}}),
        'done': ('Ask the task evaluator to confirm completion. Continue corrective actions if it reports incomplete.', {}),
        'abort': ('Report an unsuccessful task when feasible safe recovery has been exhausted. Explain the failure in note.', {}),
        'dual_move': ('Move both gripper TCPs together using native dual-arm trajectories.', {
            'left_xyz': vector, 'right_xyz': vector, 'left_quat_wxyz': orientation,
            'right_quat_wxyz': orientation, 'straight': {'type': 'boolean'}}),
        'dual_grip': ('Install both gripper targets together. Zero closes, one opens.', {
            'left_value': {**number, 'minimum': 0, 'maximum': 1},
            'right_value': {**number, 'minimum': 0, 'maximum': 1}}),
    }
    if bowls:
        specs.update({
            'pick': ('Pick the indicated current RGB-D bowl rim and lift 10 cm.', {
                'arm': arm, 'region': {'type': 'integer', 'minimum': 0}, 'edge_deg': number,
                'height_offset': {**number, 'minimum': -.025, 'maximum': .012},
                'tilt_deg': {**number, 'minimum': 0, 'maximum': 30}}),
            'place': ('Place a camera-confirmed held bowl, open and retreat.', {
                'arm': arm, 'center_xy': vector, 'base_z': number}),
        })
    else:
        specs.update({
            'sample': ('Sample 1 to 16 integer [column,row] pixels from the latest public depth frame.', {
                'camera': {'type': 'string', 'enum': list(CAMERAS)},
                'points': {'type': 'array', 'items': {'type': 'array', 'items': {'type': 'integer'}}}}),
            'pick_point': ('Open, approach, pinch at world XYZ and lift 8 cm. Yaw sets jaw axis, tilt 0 is down.', {
                'arm': arm, 'xyz': vector, 'yaw_deg': number,
                'tilt_deg': {**number, 'minimum': 0, 'maximum': 90},
                'quat_wxyz': {**vector, 'description': '[] uses yaw and tilt, otherwise a unit world wxyz quaternion.'}}),
            'place_point': ('Transfer above desired release TCP, lower, open and retreat.', {
                'arm': arm, 'xyz': vector, 'quat_wxyz': orientation}),
        })
    tools = []
    for name, (description, properties) in specs.items():
        properties = {**properties, 'note': {'type': 'string',
            'description': 'Brief plan and useful measured landmarks to retain across actions.'}}
        tools.append({'type': 'function', 'function': {'name': name, 'description': description, 'strict': True,
            'parameters': {'type': 'object', 'properties': properties, 'required': list(properties),
                           'additionalProperties': False}}})
    return tools


def decode_action(message, finish_reason, allowed):
    if finish_reason == 'length':
        return {'action': 'invalid', 'protocol_error': 'Response truncated before a complete action was delivered'}
    calls = message.get('tool_calls') or []
    if len(calls) != 1:
        return {'action': 'invalid', 'protocol_error': 'Call exactly one action tool. Use dual_move or dual_grip for two arms.'}
    function = calls[0]['function']
    if function['name'] not in allowed:
        return {'action': 'invalid', 'protocol_error': 'Unknown action tool'}
    try:
        arguments = json.loads(function['arguments'])
        if not isinstance(arguments, dict):
            raise ValueError('Tool arguments must be an object')
    except (ValueError, TypeError):
        return {'action': 'invalid', 'protocol_error': 'Action tool arguments are not valid JSON'}
    decision = {**arguments, 'action': function['name']}
    for key in ('quat_wxyz', 'left_quat_wxyz', 'right_quat_wxyz'):
        if decision.get(key) == []:
            decision.pop(key)
    return decision


class PolicyClient:
    def __init__(self, key, prompt, bowls):
        self.key = key
        self.tools = action_tools(bowls)
        self.messages = [{'role': 'system', 'content': prompt + '''

Issue exactly one native action tool call per response. Put your brief plan in its note.
Use dual_move and dual_grip for coordinated arms. Use abort to report an unsuccessful
episode when safe recovery is exhausted. Use done to request a successful completion
check. A grip SUCCEEDED confirms delivery,
and camera evidence determines whether an object is held. After a rejected path,
reassess the waypoint and orientation. For transfers and parking use straight=false
unless a short constrained translation is needed. Depth queries and protocol recovery
have their own budgets. Check the remaining budgets supplied with each observation.
'''}]
        self.pending = []
        self.max_tokens = 16384
        self.last_prompt_tokens = 0
        self.context_epoch = 0
        self.last_rejected_completion_steps = None
        self.last_observation_steps = 0

    def checkpoint(self, record, turn):
        if self.pending:
            raise RuntimeError('Cannot checkpoint before returning the pending tool result')
        public = []
        for message in self.messages[1:]:
            saved = {key: value for key, value in message.items() if key != 'reasoning_content'}
            if isinstance(saved.get('content'), list):
                saved['content'] = [part for part in saved['content'] if part['type'] != 'image_url']
            public.append(saved)
        checkpoint = json.dumps(public, ensure_ascii=False)
        self.context_epoch += 1
        record('context_checkpoint', turn=turn, context_epoch=self.context_epoch,
               previous_prompt_tokens=self.last_prompt_tokens, public_checkpoint=public)
        self.messages = [self.messages[0], {'role': 'user', 'content':
            'Continue the same physical episode from the latest observation. The following archive contains '
            'all prior public observations, action arguments, plans and results. Earlier images are archived '
            'on disk. Use fresh images and account for object movement when reusing old measurements.\n' + checkpoint}]
        self.last_prompt_tokens = 0

    def decide(self, instruction, obs, history, budget, record, turn):
        if self.last_prompt_tokens >= CONTEXT_CHECKPOINT_TOKENS:
            self.checkpoint(record, turn)
        self.last_observation_steps = obs.get('steps', 0)
        can_check = self.last_observation_steps != self.last_rejected_completion_steps
        available_tools = [tool for tool in self.tools if can_check or tool['function']['name'] != 'done']
        data = {'instruction': instruction, 'regions': obs['regions'], 'robot': obs['arms'],
                'registered_grasps': obs['registered_grasps'], 'image_sizes': obs['image_sizes'],
                'budget': budget, 'completion_check_available': can_check}
        if not can_check:
            data['completion_feedback'] = ('The previous completion check failed. Execute a corrective physical '
                                           'command before requesting another completion check.')
        record('model_input', turn=turn, observation_and_history=data)
        # Earlier tool results and reasoning stay in the conversation. Keep the most
        # recent RGB set, with older RGB sets saved as episode files on disk.
        for message in self.messages:
            if message['role'] == 'user' and isinstance(message['content'], list):
                message['content'] = [part for part in message['content'] if part['type'] != 'image_url']
        content = [{'type': 'text', 'text': json.dumps(data, ensure_ascii=False)}]
        for camera in CAMERAS:
            content.extend([{'type': 'text', 'text': camera}, {'type': 'image_url',
                'image_url': {'url': 'data:image/png;base64,' + obs['images'][camera]}}])
        self.messages.append({'role': 'user', 'content': content})
        body = {'model': MODEL, 'reasoning_effort': 'high', 'thinking': {'type': 'enabled'},
                'max_tokens': self.max_tokens, 'tools': available_tools, 'messages': self.messages}
        request = Request(ENDPOINT, headers={'Authorization': 'Bearer ' + self.key,
                          'Content-Type': 'application/json'}, data=json.dumps(body).encode())
        for attempt in range(3):
            started = time.monotonic()
            started_utc = datetime.now(timezone.utc).isoformat()
            status, error, response_id = 'error', None, None
            try:
                with urlopen(request, timeout=240) as response:
                    result = json.load(response)
                status, response_id = 'response', result.get('id')
                break
            except HTTPError as exc:
                error = f'HTTP {exc.code}'
                try:
                    payload = json.loads(exc.read())
                    detail = str(payload.get('error', {}).get('message', ''))[:2000]
                    error += ' ' + detail.replace(self.key, '[redacted]')
                except (ValueError, AttributeError):
                    pass
                if exc.code not in (429, 500, 502, 503, 504) or attempt == 2:
                    raise RuntimeError(error) from exc
            except (URLError, TimeoutError) as exc:
                error = type(exc).__name__
                if attempt == 2:
                    raise
            finally:
                record('model_attempt', turn=turn, attempt=attempt + 1, started_at_utc=started_utc,
                       started_monotonic=started, elapsed_s=round(time.monotonic() - started, 6),
                       status=status, error=error, request_id=response_id)
            time.sleep(3 * (attempt + 1))
        choice = result['choices'][0]
        self.last_prompt_tokens = (result.get('usage') or {}).get('prompt_tokens') or 0
        message = choice['message']
        saved = {key: message[key] for key in ('role', 'content', 'reasoning_content', 'tool_calls') if key in message}
        self.messages.append(saved)
        self.pending = message.get('tool_calls') or []
        decision = decode_action(message, choice['finish_reason'], {
            tool['function']['name'] for tool in available_tools})
        self.max_tokens = 32768 if choice['finish_reason'] == 'length' else 16384
        return decision, result.get('usage', {}), {
            'request_id': result.get('id'), 'response_model': result.get('model'),
            'system_fingerprint': result.get('system_fingerprint'), 'finish_reason': choice['finish_reason'],
            'response_content': message.get('content'), 'tool_calls': message.get('tool_calls'),
            'requested_max_tokens': body['max_tokens'], 'protocol': 'native_strict_tools_v2',
            'context_epoch': self.context_epoch,
        }

    def feedback(self, outcome):
        if outcome.get('completion_claim_rejected'):
            self.last_rejected_completion_steps = self.last_observation_steps
        content = json.dumps(outcome, ensure_ascii=False, allow_nan=False)
        if self.pending:
            for call in self.pending:
                self.messages.append({'role': 'tool', 'tool_call_id': call['id'], 'content': content})
        else:
            self.messages.append({'role': 'user', 'content': content})
        self.pending = []
