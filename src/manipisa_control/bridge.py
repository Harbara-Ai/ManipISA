"""Single-episode rendezvous between the official evaluator and robot tools."""
from copy import deepcopy
import threading
import time

STATUS_KEY = 'manipisa'
WAIT = [{STATUS_KEY: 'wait'}]

class EpisodeOver(RuntimeError): pass

class Bridge:
    def __init__(self, poll_s=1.):
        self.poll_s = float(poll_s); self._condition = threading.Condition()
        self._observation = None; self._status = {}; self._generation = 0
        self._pending = None; self._dispatch_generation = None; self._stepping = False
        self._finished = False; self._verdict = None; self._previous_image_state = None
    def update_obs(self, observation):
        with self._condition:
            if self._finished: return
            status = dict(observation.get('additional_info', {}).get(STATUS_KEY) or {})
            obs = dict(observation); obs['vision'] = {k: dict(v) for k, v in observation.get('vision', {}).items()}
            camera_poses = {k: deepcopy(v.get('extrinsic_matrix', v.get('extrinsics_matrix')))
                            for k, v in obs['vision'].items()}
            pictured = (deepcopy(obs.get('state', {})), camera_poses)
            if int(status.get('pictures_behind', 0)) == 1 and self._previous_image_state is not None:
                obs['image_state'], previous = self._previous_image_state
                for name, meta in obs['vision'].items():
                    if previous.get(name) is not None: meta['extrinsic_matrix'] = previous[name]
            else: obs['image_state'] = deepcopy(obs.get('state', {}))
            self._previous_image_state = pictured
            self._observation = obs; self._status = status; self._generation += 1
            self._condition.notify_all()
    def get_obs(self):
        with self._condition:
            if self._observation is None: raise RuntimeError('waiting for initial evaluator observation')
            return self._observation
    def status(self):
        with self._condition: return dict(self._status, **({'over': True} if self._verdict is not None or self._finished else {}))
    def get_action(self):
        with self._condition:
            self._condition.wait_for(lambda: self._pending is not None or self._finished or self._verdict is not None, self.poll_s)
            if self._finished or self._verdict is not None: return []
            if self._pending is None: return deepcopy(WAIT)
            packet, self._pending = self._pending, None
            self._dispatch_generation = self._generation
            self._condition.notify_all()
            return [packet]
    def step(self, packet, timeout_s=180.):
        deadline = time.monotonic() + timeout_s
        with self._condition:
            if self._stepping: raise RuntimeError('concurrent robot steps are forbidden')
            if self._finished or self._verdict is not None: raise EpisodeOver('episode has ended')
            self._stepping = True; self._pending = deepcopy(packet); self._dispatch_generation = None
            self._condition.notify_all()
            try:
                while True:
                    if self._dispatch_generation is not None and self._generation > self._dispatch_generation:
                        return self._observation
                    if self._finished or self._verdict is not None: raise EpisodeOver('episode ended during action')
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        self._finished = True
                        raise TimeoutError('evaluator did not return the commanded action observation')
                    self._condition.wait(min(remaining, .5))
            finally:
                self._pending = None; self._stepping = False; self._condition.notify_all()
    def finish(self):
        with self._condition:
            self._finished = True; self._pending = None; self._condition.notify_all()
    def episode_end(self, result=None):
        with self._condition:
            self._verdict = dict(result or {}); self._pending = None; self._condition.notify_all()
    def abandon(self):
        with self._condition:
            if self._verdict is None: self._verdict = {'abandoned': True}
            self._finished = True; self._pending = None; self._condition.notify_all()
    @property
    def over(self):
        with self._condition: return deepcopy(self._verdict)
    def verdict(self, timeout_s=30.):
        with self._condition:
            self._condition.wait_for(lambda: self._verdict is not None, timeout_s)
            return deepcopy(self._verdict)

class BridgeEnv:
    def __init__(self, bridge): self.bridge = bridge
    def get_obs(self): return self.bridge.get_obs()
    def get_status(self): return self.bridge.status()
    def step(self, packet):
        # A terminal notification without a post-action observation must not be
        # presented as a new measurement of the requested pose.
        obs = self.bridge.step(packet)
        return obs, 0., self.episode_over(), {'status': self.get_status()}
    def conclude(self): self.bridge.finish()
    def episode_over(self): return self.bridge.over is not None

class PolicyModel:
    """Duck-typed official PolicyServer model; one worker per trial."""
    def __init__(self, config, *, episode_runner=None):
        import os
        self.cfg = dict(config); self._runner = episode_runner
        if self.cfg.get('action_type', 'joint') != 'joint': raise ValueError('X5 requires joint actions')
        if self.cfg.get('env_cfg_type', 'arx_x5') != 'arx_x5': raise ValueError('only calibrated arx_x5 is supported')
        self.bridge = Bridge(self.cfg.get('poll_s', 1.)); self._episode = None
        self.debug = os.environ.get('EVAL_ENV_TYPE') == 'debug'; self._seen = {}; self.results = []
    def reset(self):
        self.bridge.abandon()
        if self._episode and self._episode.is_alive():
            self._episode.join(timeout=5)
            if self._episode.is_alive(): raise RuntimeError('previous episode is still stopping; reset refused')
        self.bridge = Bridge(self.cfg.get('poll_s', 1.)); self._episode = None; self._seen = {}
    def update_obs(self, observation):
        self._seen = observation
        if self.debug: return
        expected = self.cfg.get('entry')
        status = observation.get('additional_info', {}).get(STATUS_KEY, {})
        if expected and (status.get('task_name'), status.get('layout'), status.get('step_limit')) != (
                expected['runtime_task'], expected['layout'], expected['action_limit']):
            raise ValueError('simulator task/layout/action limit does not match the policy request')
        self.bridge.update_obs(observation)
        if self._episode is None:
            self._episode = threading.Thread(target=self._play, args=(self.bridge,), daemon=True, name='manipisa-episode')
            self._episode.start()
    def _play(self, bridge):
        try:
            if self._runner is None:
                from .episode import run_robodojo
                result = run_robodojo(self.cfg, bridge)
            else: result = self._runner(bridge, self.cfg)
            self.results.append(result)
        except Exception as exc:
            from pathlib import Path
            import json
            result = {'status': 'error', 'error': f'{type(exc).__name__}: {exc}'}
            self.results.append(result)
            if self.cfg.get('result_dir'):
                root = Path(self.cfg['result_dir']); root.mkdir(parents=True, exist_ok=True)
                (root / 'host-error.json').write_text(json.dumps(result, indent=2))
        finally: bridge.finish()
    def get_action(self):
        if self.debug:
            return [{k: list(v) for k, v in self._seen.get('state', {}).items()
                     if k.endswith(('arm_joint_state', 'ee_joint_state'))}]
        return self.bridge.get_action()
    def on_trial_end(self, result=None):
        self.bridge.episode_end(result)
        if self._episode: self._episode.join(timeout=5)
        return True
    def update_obs_batch(self, observations): raise ValueError('one conversation per environment; disable eval_batch')
    def get_action_batch(self, *args): raise ValueError('batch control is not supported')
