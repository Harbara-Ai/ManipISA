"""Account every native WSL generation, including helper waits and transport errors."""
from datetime import datetime
import json


def epoch(value):
    return datetime.fromisoformat(value.replace('Z', '+00:00')).timestamp()


def account(records, task_start):
    delivered = [epoch(r['event.timestamp']) for r in records if r.get('event.name') == 'codex.user_prompt']
    if delivered:
        task_start = min(delivered)
    stamp = lambda r: epoch(r['event.timestamp'])
    sends = sorted([r for r in records if (r.get('event.name') == 'codex.websocket_request' or (
        r.get('event.name') == 'codex.api_request' and r.get('endpoint') == '/responses'))
        and r.get('event.timestamp')], key=stamp)
    completed = sorted([r for r in records if r.get('event.name') == 'codex.sse_event'
                        and r.get('event.kind') == 'response.completed'], key=stamp)
    pairs = list(zip(sends, completed))
    serial = len(sends) == len(completed) and all(stamp(s) <= stamp(d) and (
        i + 1 == len(sends) or stamp(d) <= stamp(sends[i + 1])) and
        s.get('conversation.id') == d.get('conversation.id') for i,(s,d) in enumerate(pairs))
    requests = [r for r in sends if stamp(r) >= task_start]
    task = [d for s,d in pairs if stamp(s) >= task_start] if serial else [
        d for d in completed if d.get('model_reasoning_effort') == 'high' and stamp(d) >= task_start]
    setup = [d for s,d in pairs if stamp(s) < task_start] if serial else []
    fields = {'input_tokens': 'input_token_count', 'output_tokens': 'output_token_count',
              'cached_input_tokens': 'cached_token_count', 'reasoning_output_tokens': 'reasoning_token_count'}
    totals = {k: sum(int(r.get(v, 0)) for r in task) for k, v in fields.items()}
    valid = all(r.get('model') == 'gpt-6-astra' and r.get('model_reasoning_effort') == 'high'
                and all(str(r.get(v, '')).isdigit() for v in fields.values()) for r in task)
    errors = sum(r.get('success') not in (True, 'true') for r in requests)
    complete = bool(requests) and serial and len(requests) == len(task) and valid and not errors
    return {'native_model_requests': len(requests), 'native_completed_model_responses': len(task),
            'transport_attempts': len(requests), 'transport_errors': errors,
            'requests_complete': complete, 'returned_response_tokens_complete': valid,
            'native_total_tokens': totals['input_tokens'] + totals['output_tokens'] if complete else None,
            'returned_usage_subtotal': {**totals, 'native_total_tokens': totals['input_tokens'] + totals['output_tokens'],
                'uncached_input_tokens': totals['input_tokens'] - totals['cached_input_tokens']},
            'setup_response_count': len(setup),
            'setup_input_tokens': sum(int(r.get('input_token_count', 0)) for r in setup),
            'measurement_source': 'WSL Codex 0.165.0 OTel transport sends and response.completed native usage',
            'accounting_note': 'Pair full serial stream first, classify by send time after native user_prompt delivery; include helper waits; prewarm separate.'}


def read_account(directory):
    boundary = directory / 'astra-metering-boundary.json'
    path = directory / 'astra-telemetry.jsonl'
    if not boundary.is_file() or not path.is_file():
        return None
    records = []
    for line in path.read_text(encoding='utf-8').splitlines(keepends=True):
        if line.endswith('\n'):
            records.append(json.loads(line))
    return account(records, json.loads(boundary.read_text())['task_request_epoch'])
