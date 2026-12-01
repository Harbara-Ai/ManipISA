"""Export RoboDojo-style episode records from the RoboTwin event stream."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(directory, name, payload):
    (directory / name).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def write_jsonl(directory, name, rows):
    (directory / name).write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows), encoding='utf-8')


def token_fields(usage):
    return {
        'input_tokens': usage.get('prompt_tokens'),
        'output_tokens': usage.get('completion_tokens'),
        'native_total_tokens': usage.get('total_tokens'),
        'cached_input_tokens': (usage.get('prompt_tokens_details') or {}).get('cached_tokens', usage.get('prompt_cache_hit_tokens')),
        'uncached_input_tokens': usage.get('prompt_cache_miss_tokens'),
        'reasoning_output_tokens': (usage.get('completion_tokens_details') or {}).get('reasoning_tokens'),
    }


def summarize(directory, partial=False):
    manifest = read_json(directory / 'manifest.json')
    result_path = directory / 'result.json'
    result = {} if partial else read_json(result_path)
    requests, observations, actions, attempts, score_trace = [], [], [], [], []
    model_inputs = {}
    obs_id, turn, previous_steps = None, None, 0
    with (directory / 'events.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            if partial and not line.endswith('\n'):
                break
            row = json.loads(line)
            if row['event'] == 'observation':
                obs_id = row['label']
                images = {}
                for path in sorted(directory.glob(f'{obs_id}-*.png')):
                    images[path.stem.removeprefix(obs_id + '-')] = {
                        'path': path.name, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                    }
                observations.append({**row, 'obs_id': obs_id, 'images': images})
            elif row['event'] == 'decision':
                turn = row['turn']
                requests.append({**row, 'obs_id': obs_id, 'input': model_inputs.get(turn),
                                 'tokens': token_fields(row.get('usage') or {})})
            elif row['event'] == 'model_input':
                model_inputs[row['turn']] = row['observation_and_history']
            elif row['event'] == 'model_attempt':
                attempts.append(row)
            elif row['event'] == 'runtime':
                steps = row.get('steps')
                dispatched = steps - previous_steps if type(steps) is int and steps >= previous_steps else None
                actions.append({**row, 'turn': turn, 'obs_id': obs_id, 'dispatched_commands': dispatched})
                if dispatched is not None:
                    previous_steps = steps
            elif row['event'] == 'score':
                score_trace.append(row)

    missing, totals = {}, {}
    for key in token_fields({}):
        values = [row['tokens'][key] for row in requests]
        known = [value for value in values if type(value) is int and value >= 0]
        missing[key] = len(values) - len(known)
        totals[key] = sum(known) if known else None
    logical = result.get('model_calls')
    unique_ids = {row['request_id'] for row in requests if row.get('request_id')}
    complete_responses = logical == len(requests) == len(unique_ids) and logical is not None
    valid_totals = all(
        type(row['tokens']['input_tokens']) is int and type(row['tokens']['output_tokens']) is int
        and row['tokens']['input_tokens'] + row['tokens']['output_tokens'] == row['tokens']['native_total_tokens']
        for row in requests
    )
    attempt_turns = {attempt.get('turn') for attempt in attempts}
    attempts_complete = not partial and logical is not None and attempt_turns == set(range(1, logical + 1))
    usage = {
        'schema_version': 'manipisa.robotwin.usage.v1',
        'model': manifest['model'], 'reasoning_effort': manifest['reasoning_effort'],
        'scope': 'task episode', 'logical_model_calls': logical,
        'responses_recorded': len(requests), 'unique_response_ids': len(unique_ids),
        'transport_attempts': len(attempts) if attempts_complete else None,
        'transport_errors': sum(item.get('status') != 'response' for item in attempts) if attempts_complete else None,
        'requests_complete': attempts_complete,
        'returned_response_tokens_complete': bool(complete_responses and valid_totals),
        'native_total_tokens': totals['native_total_tokens'] if attempts_complete and complete_responses and valid_totals and all(
            attempt.get('status') == 'response' for attempt in attempts) else None,
        'returned_usage_subtotal': totals, 'missing_fields_in_responses': missing,
        'invalid_model_outputs': sum(row['decision'].get('action') == 'invalid' for row in requests),
        'wall_time_s': result.get('wall_time_s'),
        'cost': None,
    }
    if manifest['model'] == 'gpt-6-astra':
        from astra_metering import read_account
        native = read_account(directory)
        if native is None:
            usage.update(native_total_tokens=None, requests_complete=False,
                         returned_response_tokens_complete=False, transport_attempts=None)
        else:
            usage.update(native)
    if partial:
        return usage

    task = result['task']
    checker_copy = directory / 'source' / 'RoboTwin' / 'envs' / f'{task}.py'
    score = {
        'checker': f'envs.{task}.{task}.check_success',
        'success': result.get('success') if not result.get('error') else None,
        'raw_numeric_score': None,
        'termination': result.get('termination'), 'error': result.get('error'),
        'adapter_commands_executed': result.get('steps'), 'native_step_limit': result.get('step_limit'),
        'physics_ticks_after_reset': result.get('physics_ticks'), 'score_trace': score_trace or None,
        'checker_commit': manifest['simulator']['pins']['robotwin_commit'],
        'checker_source_sha256': manifest['simulator'].get('task_source_sha256') or (
            hashlib.sha256(checker_copy.read_bytes()).hexdigest() if checker_copy.exists() else None
        ),
        'source_result': 'result.json',
    }
    observed_start = directory / 'initial-head_camera.png'
    approx_wall = result_path.stat().st_mtime - observed_start.stat().st_mtime if observed_start.exists() else None
    summary = {
        'task': result['task'], 'episode': score,
        'profile': manifest['simulator']['profile'], 'seed': manifest['simulator']['seed'],
        'model': manifest['model'], 'reasoning_effort': manifest['reasoning_effort'],
        'render': manifest['render'], 'observation': manifest['observation'],
        'runtime_instruction_reports': len(actions),
        'runtime_status_counts': dict(Counter(row['report']['status'] for row in actions)),
        'runtime_operation_counts': dict(Counter(row['report']['operation'] for row in actions)),
        'observation_sets_saved': len(observations),
        'model_observation_sets_used': len({request['obs_id'] for request in requests if request['obs_id']}),
        'camera_registered_grasp_observations': sum(bool(row.get('registered_grasps')) for row in observations),
        'wall_time_s': result.get('wall_time_s'),
        'wall_time_from_frame_to_result_mtime_s': round(approx_wall, 3) if approx_wall is not None else None,
        'completed_at_utc': datetime.fromtimestamp(result_path.stat().st_mtime, timezone.utc).isoformat(),
        'usage': usage,
        'limitations': [
            'One local development episode, software raster and public RGB-D with the disclosed adapter.',
            'Camera files are observation snapshots. Continuous video and dense per-tick joint samples were not recorded.',
        ] + ([] if attempts_complete else ['Original run did not instrument individual HTTP retry attempts or per-attempt time.']),
    }
    write_json(directory, 'usage.json', usage)
    write_json(directory, 'official-result.json', score)
    write_json(directory, 'episode-summary.json', summary)
    write_jsonl(directory, 'model-requests.jsonl', requests)
    write_jsonl(directory, 'observations.jsonl', observations)
    write_jsonl(directory, 'runtime-events.jsonl', actions)
    write_jsonl(directory, 'actions.jsonl', [{
        'turn': request['turn'], 'obs_id': request['obs_id'], 'request_id': request.get('request_id'),
        'decision': request['decision'],
        'instructions': [action for action in actions if action['turn'] == request['turn']],
    } for request in requests])
    write_json(directory, 'operations.json', {
        'task_start_utc': result.get('task_start_utc'), 'task_end_utc': result.get('task_end_utc'),
        'wall_time_s': result.get('wall_time_s'),
        'wall_time_from_frame_to_result_mtime_s': summary['wall_time_from_frame_to_result_mtime_s'],
        'model_transport_duration_s': round(sum(attempt['elapsed_s'] for attempt in attempts), 3) if attempts else None,
        'launch_gpu_free_mib': manifest.get('launch_gpu_free_mib'),
        'physics_ticks_after_reset': result.get('physics_ticks'), 'gpu_peak_memory_mib': None,
    })
    if attempts:
        write_jsonl(directory, 'model-transport.jsonl', attempts)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    parser.add_argument('--partial', action='store_true')
    args = parser.parse_args()
    print(json.dumps(summarize(args.directory, args.partial), indent=2, ensure_ascii=False))
