import json
from pathlib import Path
from types import SimpleNamespace
import unittest
import numpy as np
from manipisa_control import kinematics as kin
from manipisa_control.collision import clearance_violations, interpolate, joint_path_clear
from manipisa_control.robot_backend import NativeRobotBackend

class KinematicsTests(unittest.TestCase):
    def test_calibrated_fk_and_clearance_match_40_reference_configurations(self):
        fixtures = json.loads((Path(__file__).parent/'fixtures/x5-reference.json').read_text())
        for row in fixtures['records']:
            with self.subTest(arm=row['arm'], q=row['q']):
                np.testing.assert_allclose(kin.fk(row['arm'], row['q']), row['wrist'], atol=1e-12)
                np.testing.assert_allclose(kin.tcp(kin.fk(row['arm'], row['q'])), row['tcp'], atol=1e-12)
                self.assertEqual(clearance_violations(row['arm'], row['q']), row['violations'])
    def test_jacobian_matches_finite_difference(self):
        q=np.array([.1,1.,1.,.2,.1,-.2]);h=1e-6
        jac,_=kin.jacobian('right',q,kin.TCP_OFFSET)
        for i in range(6):
            delta=np.eye(6)[i]*h
            numeric=(kin.tcp(kin.fk('right',q+delta))-kin.tcp(kin.fk('right',q-delta)))/(2*h)
            np.testing.assert_allclose(jac[:3,i],numeric,atol=1e-8)
    def test_ik_reaches_generated_full_poses_both_arms(self):
        for arm in kin.ARMS:
            start=np.array([0.,1.,1.,0.,0.,0.]);goal=start+np.array([.08,.04,-.03,.03,.02,-.02])
            target=kin.fk(arm,goal);target[:3,3]=kin.tcp(target)
            result=kin.solve(arm,target,start)
            self.assertTrue(result.ok,result);self.assertFalse(result.collides)
            self.assertLess(result.pos_err_m,.002);self.assertLess(result.rot_err_deg,1)
            np.testing.assert_array_less(np.array(kin.JOINT_LIMITS)[:,0] - 1e-9,result.q)
    def test_unreachable_target_is_not_reported_reachable(self):
        target=np.eye(4);target[:3,3]=[10,10,10]
        result=kin.solve('right',target,[0,1,1,0,0,0],iterations=20)
        self.assertFalse(result.ok)
    def test_quaternion_and_angles_roundtrip(self):
        for values in [(35,-22,48),(0,0,0),(89.5,10,0),(-90,0,0),(0,180,180)]:
            rotation=kin.orientation(*values)
            np.testing.assert_allclose(kin.rot_from_quat(kin.quat_wxyz(rotation)),rotation,atol=1e-12)
            self.assertLess(kin.rotation_error(rotation,kin.orientation(*kin.angles(rotation))),1e-6)
    def test_invalid_inputs(self):
        for value in ([0]*5,[float('nan')]*6):
            with self.assertRaises(ValueError):kin.fk('right',value)
        with self.assertRaises(ValueError):kin.fk('invalid',[0]*6)
        with self.assertRaises(ValueError):kin.rot_from_quat([0,0,0,0])
        with self.assertRaises(ValueError):kin.solve('right',np.zeros((4,4)),[0]*6)
    def test_straight_path_keeps_endpoint_orientation(self):
        start=np.array([0.,1.,1.,0.,0.,0.]);target=kin.fk('right',start+[.03,0,0,0,0,0]);target[:3,3]=kin.tcp(target)
        path,error=kin.line_path('right',start,target)
        self.assertIsNone(error);self.assertTrue(path)
        final=kin.fk('right',path[-1]);self.assertLess(np.linalg.norm(kin.tcp(final)-target[:3,3]),.002)
        self.assertLess(kin.rotation_error(final[:3,:3],target[:3,:3]),1)
    def test_interpolation_limits_and_endpoint(self):
        points=interpolate(np.zeros(6),[np.ones(6)*.5])
        np.testing.assert_allclose(points[-1],.5)
        self.assertLessEqual(np.max(np.abs(np.diff(np.vstack([np.zeros(6),points]),axis=0))),.15)
        with self.assertRaises(ValueError):interpolate(np.zeros(6),[],0)

class Environment:
    def __init__(self):
        self.state={a+'_arm_joint_state':[0.,1.,1.,0.,0.,0.] for a in kin.ARMS}
        self.state.update({a+'_ee_joint_state':[.5] for a in kin.ARMS});self.packets=[]
    def get_obs(self):return {'state':self.state,'instruction':'synthetic task'}
    def step(self,packet):
        self.packets.append(packet);self.state.update(packet)
        return self.get_obs(),0.,False,{'status':{'step':len(self.packets),'step_limit':200}}
    def get_status(self):return {'step':len(self.packets),'step_limit':200}

class BackendTests(unittest.TestCase):
    def setUp(self):
        self.env=Environment();self.backend=NativeRobotBackend(SimpleNamespace(env=self.env,_check_cancelled=lambda:None))
    def test_other_arm_held_and_keep_retains_grasp_force(self):
        state=self.env.state.copy();self.backend.commands['left']=0.
        state,status=self.backend.step(state,'right',[.1,1,1,0,0,0],None)
        self.assertEqual(self.env.packets[0]['left_arm_joint_state'],[0,1,1,0,0,0])
        self.assertEqual(self.env.packets[0]['left_ee_joint_state'],[0.])
        self.assertEqual(self.env.packets[0]['right_ee_joint_state'],[.5])
    def test_signed_gripper_commands(self):
        self.assertEqual([self.backend.command(g) for g in (-1,0,1)],[1.,None,0.])
        with self.assertRaises(ValueError):self.backend.command(2)
    def test_gripper_stops_and_home_measures(self):
        result=self.backend.grip('right',1);self.assertEqual(result['steps_used'],2)
        start={a:self.env.state[a+'_arm_joint_state'] for a in kin.ARMS}
        result=self.backend.home(start,lift=False);self.assertTrue(result['reached']);self.assertEqual(result['steps_used'],0)
    def test_budget_and_terminal_flags(self):
        self.assertTrue(self.backend.spent({'step':3,'step_limit':3}))
        self.assertTrue(self.backend.spent({'over':True}))
        self.assertFalse(self.backend.spent({'step':2,'step_limit':3}))
    def test_exhausted_budget_never_emits_a_packet(self):
        self.env.get_status=lambda:dict(step=200,step_limit=200)
        with self.assertRaises(InterruptedError):self.backend.step(self.env.state,'right',[0,1,1,0,0,0],None)
        self.assertEqual(self.env.packets,[])
