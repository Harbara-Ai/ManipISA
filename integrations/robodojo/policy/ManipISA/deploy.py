"""Direct official evaluator binding for ManipISA's joint-action policy service."""
from importlib.util import find_spec

STATUS_KEY = 'manipisa'

def _status(env):
    try: synchronized = find_spec('env.camera_manager.capture.render_sync') is not None
    except (ModuleNotFoundError, ValueError): synchronized = False
    result = dict(pictures_behind=0 if synchronized else 1)
    try: result['step'] = int(env.take_action_cnt[0])
    except (AttributeError, IndexError, TypeError): result['step'] = int(getattr(env, 'episode_step', 0))
    result['step_limit'] = int(getattr(env, 'step_lim', getattr(env, 'episode_step_limit', 0)))
    for key in ('task_name', 'eval_seed'):
        if hasattr(env, key): result[key] = getattr(env, key)
    try: result['layout'] = int(env.env_seeds[0])
    except (AttributeError, IndexError, TypeError): result['layout'] = 0
    return result

def _waiting(packets): return packets == [{STATUS_KEY: 'wait'}]

def eval_one_episode(TASK_ENV, model_client):
    model_client.call(func_name='reset')
    try:
        while not TASK_ENV.is_episode_end():
            obs = dict(TASK_ENV.get_obs())
            obs['additional_info'] = dict(obs.get('additional_info') or {}, **{STATUS_KEY: _status(TASK_ENV)})
            model_client.call(func_name='update_obs', obs=obs)
            packets = model_client.call(func_name='get_action')
            while _waiting(packets): packets = model_client.call(func_name='get_action')
            if not packets: break
            if not isinstance(packets, list) or len(packets) != 1: raise ValueError('one native packet required')
            expected = {arm + suffix for arm in ('left','right') for suffix in ('_arm_joint_state','_ee_joint_state')}
            if set(packets[0]) != expected: raise ValueError('unexpected joint packet fields')
            TASK_ENV.take_action(packets[0])
    finally:
        # Let the official evaluator perform its final checks after planner finish.
        if not TASK_ENV.is_episode_end() and hasattr(TASK_ENV, 'success'):
            for index in TASK_ENV.get_running_env_idx_list() if hasattr(TASK_ENV, 'get_running_env_idx_list') else [0]:
                TASK_ENV.success[index] = False
            TASK_ENV.is_episode_end()
        verdict = _status(TASK_ENV)
        try: verdict['success'] = bool(TASK_ENV.success[0])
        except (AttributeError, IndexError, TypeError): verdict['success'] = False
        model_client.call(func_name='trial_end', obs=verdict)

def eval_one_episode_batch(TASK_ENV, model_client):
    if int(getattr(TASK_ENV, 'num_envs', 1)) != 1: raise ValueError('disable eval_batch for single-conversation control')
    eval_one_episode(TASK_ENV, model_client)
