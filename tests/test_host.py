from pathlib import Path
import tempfile
import unittest
import numpy as np
from manipisa_control.native import NativeToolkit, NativeBackend
from manipisa_control.robot import RoboDojoRobot
from manipisa_control.cells import CellHost
from manipisa_control.episode import run_episode
from test_robot_services import Environment

class RGBEnvironment(Environment):
    def get_obs(self):
        result=super().get_obs()
        result['vision']={name:dict(color=np.zeros((4,5,3),np.uint8),intrinsic_matrix=np.eye(3),extrinsic_matrix=np.eye(4))
                          for name in RoboDojoRobot.CAMERAS}
        return result

class HostTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.env=RGBEnvironment();self.native=NativeToolkit(self.env,None,self.root/'native')
        self.robot=RoboDojoRobot(NativeBackend(self.native))
        self.cells=CellHost(self.robot,workspace=self.root/'cells',program_timeout_s=10.)
    def tearDown(self):self.cells.close();self.native.close();self.temp.cleanup()
    def test_persistent_python_and_expression(self):
        first=self.cells.execute_tool('python',{'code':'x=21\nprint(x)'})
        self.assertEqual(first.result['stdout'],'21\n')
        second=self.cells.execute_tool('python',{'code':'x*2'})
        self.assertEqual(second.result['value'],'42')
    def test_one_action_and_feedback_after_partial_error(self):
        result=self.cells.execute_tool('python',{'code':"robo.gripper(1)\nrobo.gripper(-1)"})
        self.assertIn('One action per Python cell',result.result['error'])
        self.assertEqual(len(self.env.packets),2)
        self.assertTrue(result.result['moved']);self.assertEqual(len(result.images),3)
        next_=self.cells.execute_tool('python',{'code':'robo.gripper(-1)'})
        self.assertNotIn('error',next_.result)
    def test_private_and_filesystem_access_rejected_before_motion(self):
        for source in ["import os", "robo._backend", "np.load('private.npy')", "open('private.txt')"]:
            result=self.cells.execute_tool('python',{'code':source})
            self.assertIn('error',result.result)
        self.assertFalse(self.env.packets)
    def test_timeout_terminates_worker(self):
        self.cells.timeout=.4
        result=self.cells.execute_tool('python',{'code':'while True: pass'})
        self.assertIn('timed out',result.result['error']);self.assertFalse(self.cells._process.is_alive())
    def test_images_on_demand_and_explicit_display(self):
        self.cells.images='on-demand'
        result=self.cells.execute_tool('python',{'code':'robo.gripper(1)'})
        self.assertEqual(len(result.images),0)
        result=self.cells.execute_tool('python',{'code':"robo.show('cam_head')"})
        self.assertEqual(len(result.images),1)
        result=self.cells.execute_tool('python',{'code':"display(robo.image('cam_head'))"})
        self.assertEqual(len(result.images),1)
    def test_no_hidden_evaluator_state(self):
        self.env.state['object_pose']=[1,2,3];self.env.state['task_success']=True
        result=self.cells.execute_tool('python',{'code':'robo.state()'})
        self.assertNotIn('object_pose',str(result.result));self.assertNotIn('task_success',str(result.result))
    def test_finish_does_not_claim_official_success(self):
        result=self.cells.execute_tool('finish',{'status':'success','summary':'visual inspection complete'})
        self.assertNotIn('environment_success',result.result)
        self.assertIn('error',self.cells.execute_tool('python',{'code':'1'}).result)
    def test_injected_planner_runs_complete_episode(self):
        def planner(toolkit,prompt,images):
            self.assertEqual(len(images),3);self.assertIn('official',prompt)
            answer=toolkit.execute_tool('python',{'code':"p=robo.pose_points('right')\nrobo.move_points(**p,arm='right',path='joint')"})
            self.assertNotIn('error',answer.result,answer.result)
            toolkit.execute_tool('finish',{'status':'success','summary':'synthetic pose reached'})
            return dict(status='completed',returncode=0,errors=[])
        result=run_episode(self.robot,self.root/'episode',task='synthetic pose roundtrip',planner_runner=planner,budget_s=20)
        self.assertEqual(result['status'],'completed',result)
        self.assertGreater(result['env_steps'],0);self.assertIsNone(result['environment_success'])
        self.assertTrue((self.root/'episode/result.json').is_file())
