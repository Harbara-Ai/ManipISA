"""Independent native-stream reconciliation; no historical run configuration."""
from datetime import datetime

def stamp(row):
    return datetime.fromisoformat(row['event.timestamp'].replace('Z', '+00:00')).timestamp()

def reconcile(records, task_start):
    delivered = [stamp(r) for r in records if r.get('event.name') == 'codex.user_prompt']
    if delivered:
        task_start = min(delivered)
    sends = sorted([r for r in records if r.get('event.name') == 'codex.websocket_request' or (
        r.get('event.name') == 'codex.api_request' and r.get('endpoint') == '/responses')], key=stamp)
    done = sorted([r for r in records if r.get('event.name') == 'codex.sse_event'
                   and r.get('event.kind') == 'response.completed'], key=stamp)
    pairs = list(zip(sends, done))
    serial = len(sends) == len(done) and all(stamp(s) <= stamp(d) and (
        i + 1 == len(sends) or stamp(d) <= stamp(sends[i + 1])) for i, (s,d) in enumerate(pairs))
    serial = serial and all(s.get('conversation.id') == d.get('conversation.id') for s,d in pairs)
    task_sends = [r for r in sends if stamp(r) >= task_start]
    setup = [d for s,d in pairs if stamp(s) < task_start] if serial else []
    task = [d for s,d in pairs if stamp(s) >= task_start] if serial else [
        d for d in done if d.get('model_reasoning_effort') == 'high' and stamp(d) >= task_start]
    fields = {'input_tokens': 'input_token_count', 'output_tokens': 'output_token_count',
              'cached_input_tokens': 'cached_token_count', 'reasoning_output_tokens': 'reasoning_token_count'}
    valid = all(r.get('model') == 'gpt-6-astra' and r.get('model_reasoning_effort') == 'high'
                and all(str(r.get(v, '')).isdigit() for v in fields.values()) for r in task)
    totals = {k: sum(int(r[v]) for r in task if str(r.get(v, '')).isdigit()) for k,v in fields.items()}
    totals['total_tokens'] = totals['input_tokens'] + totals['output_tokens']
    errors = sum(s.get('success') not in (True,'true') for s in task_sends)
    complete = serial and valid and not errors and bool(task_sends)
    return {'complete': complete, 'serial_stream_paired': serial, 'model_requests': len(task_sends),
            'responses': len(task), 'transport_errors': errors, 'total_tokens': totals['total_tokens'] if complete else None,
            'returned_subtotal': totals, 'setup_responses': len(setup),
            'setup_input_tokens': sum(int(d.get('input_token_count',0)) for d in setup),
            'measurement': 'all serial native sends paired with completions, then classified by send timestamp'}
