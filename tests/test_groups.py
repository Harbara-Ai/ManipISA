import json
import os
from pathlib import Path
import tempfile
import unittest
from manipisa_robodojo.point_executor import PointExecutor
from manipisa_robodojo.execution_checks import ExecutionLimits
from manipisa_robodojo.point_policy import install
from manipisa_control.robot import RoboDojoRobot, Record
from test_execution import FixtureBackend, target_at

GROUP=os.environ.get('MANIPISA_TEST_GROUP','A')

class GroupTests(unittest.TestCase):
    def test_default_execution_intervention(self):
        backend=FixtureBackend(ways=[.7,.8,.9],actual=0)
        with tempfile.TemporaryDirectory() as tmp:
            executor=PointExecutor(None,{'left':[0]*6,'right':[0]*6},Path(tmp)/'trace.jsonl',backend=backend)
            result=executor.execute(target_at(.9),'right',0,'line')
            expected={'A':1,'B':1,'C':3,'D':1,'E':15,'F':1,'G':1}[GROUP]
            self.assertEqual(len(backend.actions),expected)
            self.assertFalse(result['reached'])
            self.assertIn('dist_to_target_m',json.loads((Path(tmp)/'trace.jsonl').read_text()))
    def test_settling_only(self):
        backend=FixtureBackend(ways=[.1],actual=.08)
        with tempfile.TemporaryDirectory() as tmp:
            executor=PointExecutor(None,{'left':[0]*6,'right':[0]*6},Path(tmp)/'trace.jsonl',backend=backend)
            executor.execute(target_at(.1),'right',0,'line')
            self.assertEqual(len(backend.actions),1 if GROUP in ('C','F') else 13)
    def test_explicit_limits_can_override_variant(self):
        backend=FixtureBackend(ways=[.7,.8,.9],actual=0)
        with tempfile.TemporaryDirectory() as tmp:
            executor=PointExecutor(None,{'left':[0]*6,'right':[0]*6},Path(tmp)/'trace.jsonl',backend=backend,
                                   limits=ExecutionLimits(tracking_stops=False,settling=False))
            executor.execute(target_at(.9),'right',0,'line');self.assertEqual(len(backend.actions),3)
    def test_public_feedback_and_action_boundary(self):
        class Backend:
            def execute_tool(self,name,arguments):
                return {'log':{'result':dict(reached=True,dist_to_target_m=0.,status='arrived',steps_used=1,final_xyz=[0,0,1])}}
        robot=install()(Backend())
        result=robot.move_to([0,0,1])
        self.assertEqual('reached' in result,GROUP!='G')
        self.assertEqual('reached' in robot._ledger.records[-1].summary,GROUP!='G')
        with self.assertRaisesRegex(RuntimeError,'One action per Python cell'):robot.home()
        self.assertEqual(robot._group,GROUP)
    def test_no_sam_group(self):
        if GROUP=='B':
            with self.assertRaises(AttributeError):install()(None).segment('cup')
        else:self.assertTrue(hasattr(install(),'segment'))
