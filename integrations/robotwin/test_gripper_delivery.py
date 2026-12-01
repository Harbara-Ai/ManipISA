"""Regression for a wide held object being mistaken for an already-open drive."""
import importlib.util
import os
from pathlib import Path
import unittest
import test_policy_fixes as original

if os.environ.get('ROBOTWIN_CANDIDATE_HOST'):
    s=importlib.util.spec_from_file_location('candidate_host',os.environ['ROBOTWIN_CANDIDATE_HOST'])
    h=importlib.util.module_from_spec(s);s.loader.exec_module(h)
    h.ROOT=original.host.ROOT;h.WORKSPACE=original.host.WORKSPACE
    original.host=h


class DriveSimulator(original.FakeSimulator):
    def __init__(self):
        super().__init__()
        self.drives={'left':1.,'right':1.}

    def call(self,method,**params):
        if method=='execute':
            for plan in params['plans']:
                p=self.plans[plan]
                if p['kind']=='grip':self.drives[p['arm']]=p['target']
        return super().call(method,**params)


class DeliveryTests(unittest.TestCase):
    def setup_hold(self,arms,jaw):
        sim=DriveSimulator();c=original.host.Controller(original.host.RoboTwinAdapter(sim),lambda *a,**k:None,False)
        for arm in arms:
            c.grip(arm,0)
            sim.state['arms'][arm]['jaw']=jaw
            c.adapter.state['arms'][arm]['jaw']=jaw
            self.assertEqual(sim.drives[arm],0)
        return sim,c

    def test_wide_contact_left_open_is_delivered(self):
        sim,c=self.setup_hold(['left'],.9091441983526404)
        before=sim.state['steps'];result=c.grip('left',1)
        self.assertTrue(result['dispatched']);self.assertEqual(sim.drives['left'],1)
        self.assertEqual(sim.state['steps'],before+1)

    def test_wide_contact_right_open_is_delivered(self):
        sim,c=self.setup_hold(['right'],.91)
        result=c.grip('right',1)
        self.assertTrue(result['dispatched']);self.assertEqual(sim.drives['right'],1)

    def test_exactly_open_position_does_not_prove_drive_released(self):
        sim,c=self.setup_hold(['left'],1.)
        self.assertTrue(c.grip('left',1)['dispatched'])
        self.assertEqual(sim.drives['left'],1)

    def test_two_near_open_hands_receive_one_atomic_dual_drive(self):
        sim,c=self.setup_hold(['left','right'],.91)
        before=sim.state['steps']
        result=c.execute({'action':'dual_grip','left_value':1.,'right_value':1.},
                         {'arms':sim.state['arms'],'regions':[]})
        self.assertEqual(sim.drives,{'left':1.,'right':1.})
        self.assertEqual(sim.state['steps'],before+1)
        self.assertEqual(len(sim.dispatched[-1]),2)


if __name__=='__main__':
    suite=unittest.TestSuite()
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(DeliveryTests))
    if os.environ.get('ROBOTWIN_CANDIDATE_HOST'):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(original.PolicyFixTests))
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(not result.wasSuccessful())
