from concurrent.futures import ThreadPoolExecutor
import threading
import time
import unittest
import numpy as np
from manipisa_control.bridge import Bridge, EpisodeOver, WAIT, PolicyModel

def observation(step):return {'state':{'x':step},'additional_info':{'manipisa':{'step':step,'step_limit':10}}}

class BridgeTests(unittest.TestCase):
    def test_wait_command_and_observation_rendezvous(self):
        bridge=Bridge(.001);bridge.update_obs(observation(0));self.assertEqual(bridge.get_action(),WAIT)
        with ThreadPoolExecutor() as pool:
            future=pool.submit(bridge.step,{'q':[1]},1.)
            self.assertEqual(bridge.get_action(),[{'q':[1]}]);self.assertFalse(future.done())
            bridge.update_obs(observation(1));self.assertEqual(future.result(timeout=1)['state']['x'],1)
        bridge.finish();self.assertEqual(bridge.get_action(),[])
    def test_observation_before_dispatch_does_not_acknowledge_action(self):
        bridge=Bridge(.1);bridge.update_obs(observation(0))
        with ThreadPoolExecutor() as pool:
            future=pool.submit(bridge.step,{'q':[1]},1.)
            time.sleep(.02);bridge.update_obs(observation(0));time.sleep(.02)
            self.assertFalse(future.done());self.assertEqual(bridge.get_action(),[{'q':[1]}])
            bridge.update_obs(observation(1));future.result(timeout=1)
    def test_abandon_unblocks_action(self):
        bridge=Bridge(.1);bridge.update_obs(observation(0))
        with ThreadPoolExecutor() as pool:
            future=pool.submit(bridge.step,{'q':[1]},2.);time.sleep(.02);bridge.abandon()
            with self.assertRaises(EpisodeOver):future.result(timeout=1)
        self.assertEqual(bridge.get_action(),[])
    def test_timeout_clears_unsent_packet(self):
        bridge=Bridge(.001);bridge.update_obs(observation(0))
        with self.assertRaises(TimeoutError):bridge.step({'q':[1]},.02)
        self.assertEqual(bridge.get_action(),[])
    def test_lagged_camera_pairs_previous_state_and_pose(self):
        bridge=Bridge();a=observation(0);a['vision']={'cam_head':{'extrinsic_matrix':np.eye(4).tolist()}}
        bridge.update_obs(a)
        b=observation(1);b['additional_info']['manipisa']['pictures_behind']=1
        matrix=np.eye(4);matrix[0,3]=1;b['vision']={'cam_head':{'extrinsic_matrix':matrix.tolist()}}
        bridge.update_obs(b)
        self.assertEqual(bridge.get_obs()['image_state']['x'],0)
        self.assertEqual(bridge.get_obs()['vision']['cam_head']['extrinsic_matrix'][0][3],0)
        self.assertEqual(b['vision']['cam_head']['extrinsic_matrix'][0][3],1)
    def test_model_trial_lifecycle_and_no_concurrent_reset(self):
        ran=[]
        def episode(bridge,config):ran.append(bridge.get_obs());return {'status':'completed'}
        model=PolicyModel({},episode_runner=episode);model.update_obs(observation(0));model._episode.join(timeout=1)
        self.assertEqual(len(ran),1);self.assertEqual(model.get_action(),[])
        model.on_trial_end({'success':True});self.assertTrue(model.bridge.over['success'])
        model.reset();self.assertIsNone(model._episode)
    def test_config_mismatch_fails_before_start(self):
        model=PolicyModel({'entry':{'runtime_task':'x','layout':1,'action_limit':5}})
        with self.assertRaises(ValueError):model.update_obs(observation(0))
        self.assertIsNone(model._episode)
    def test_cleanup_cannot_overwrite_official_verdict(self):
        bridge=Bridge();bridge.episode_end({'success':True,'step':3});bridge.abandon()
        self.assertEqual(bridge.over,{'success':True,'step':3})
