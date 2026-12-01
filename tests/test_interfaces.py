import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'integrations/robocasa'))
from robot import Robot as CasaRobot, Backend as CasaBackend, save
from manipisa_control.cells import CellHost
from manipisa_control.mcp_server import ArmMcpServer

def casa_state(root,step=0):
    from PIL import Image
    from manipisa_robodojo.point_geometry import points_from_pose
    cameras={}
    for c in CasaRobot.CAMERAS:
        path=root/'public'/f'{c}.png';path.parent.mkdir(parents=True,exist_ok=True)
        Image.fromarray(np.zeros((4,5,3),np.uint8)).save(path)
        cameras[c]=dict(path='public/'+c+'.png',intrinsic_matrix=np.eye(3).tolist(),extrinsic_matrix=np.eye(4).tolist())
    state=dict(step=step,task='offline Panda task',tcp_pos=[0.,0.,1.],rotation=np.eye(3).tolist(),
               pose_points=points_from_pose([0,0,1],np.eye(3)),proprioception={},cameras=cameras)
    save(root/'public/latest.json',state);save(root/f'public/state-{step:06d}.json',state)
    return state

class CasaTests(unittest.TestCase):
    def test_file_ipc_public_robot_and_cell_feedback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'ipc').mkdir();casa_state(root)
            backend=CasaBackend(root);robot=CasaRobot(backend)
            stop=threading.Event();errors=[]
            def simulator():
                try:
                    deadline=time.monotonic()+5
                    while not stop.is_set() and time.monotonic()<deadline:
                        path=root/'ipc/000000.request.json'
                        if path.exists():
                            request=json.loads(path.read_text());self.assertEqual(request['name'],'gripper')
                            state=casa_state(root,12)
                            save(root/'ipc/000000.response.json',dict(state=state,log={'result':dict(steps_used=12,step=12)}));return
                        time.sleep(.01)
                except Exception as exc:errors.append(exc)
            thread=threading.Thread(target=simulator);thread.start()
            cells=CellHost(robot,workspace=root/'cells',program_timeout_s=5.)
            try:
                result=cells.execute_tool('python',{'code':'robo.gripper(1)'})
                self.assertNotIn('error',result.result,result.result)
                self.assertEqual(result.result['env_steps'],12);self.assertEqual(len(result.images),3)
                self.assertEqual(result.result['state']['tcp_pos'],[0,0,1])
                with self.assertRaises(AttributeError):_ = robot.done
            finally:cells.close();stop.set();thread.join(timeout=1)
            self.assertFalse(errors,errors)
    def test_artifact_path_escape_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);state=casa_state(root);state['cameras'][CasaRobot.CAMERAS[0]]['path']='outside.png'
            save(root/'public/latest.json',state)
            with self.assertRaises(ValueError):CasaBackend(root).artifact(CasaRobot.CAMERAS[0]+'.png')
    def test_cancelled_ipc_does_not_send_action(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'ipc').mkdir();casa_state(root);backend=CasaBackend(root);backend.cancel()
            with self.assertRaises(InterruptedError):backend.execute_tool('gripper',{'command':1})
            self.assertFalse(list((root/'ipc').glob('*.request.json')))

class MCPTests(unittest.TestCase):
    def test_stdio_negotiates_and_executes_persistent_cell(self):
        from test_host import RGBEnvironment
        from manipisa_control.native import NativeToolkit,NativeBackend
        from manipisa_control.robot import RoboDojoRobot
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);native=NativeToolkit(RGBEnvironment(),None,root/'native')
            cells=CellHost(RoboDojoRobot(NativeBackend(native)),workspace=root/'cells')
            server=ArmMcpServer(cells);endpoint=server.start()
            requests=[dict(jsonrpc='2.0',id=1,method='initialize',params={'protocolVersion':'2024-11-05'}),
                      dict(jsonrpc='2.0',id=2,method='tools/list'),
                      dict(jsonrpc='2.0',id=3,method='tools/call',params={'name':'python','arguments':{'code':'v=6\nv*7'}})]
            try:
                process=subprocess.run([sys.executable,'-B','-m','manipisa_control.mcp_stdio','--endpoint',endpoint,'--token',server.token],
                           input='\n'.join(json.dumps(r) for r in requests)+'\n',capture_output=True,text=True,timeout=10)
                self.assertEqual(process.returncode,0,process.stderr)
                replies=[json.loads(line) for line in process.stdout.splitlines()]
                self.assertEqual(replies[0]['result']['serverInfo']['name'],'manipisa')
                self.assertEqual({t['name'] for t in replies[1]['result']['tools']},{'python','finish'})
                payload=json.loads(replies[2]['result']['content'][0]['text']);self.assertEqual(payload['value'],'42')
            finally:server.stop();cells.close();native.close()

class DeployTests(unittest.TestCase):
    def test_official_evaluator_wait_joint_packet_and_verdict(self):
        path=ROOT/'integrations/robodojo/policy/ManipISA/deploy.py'
        spec=importlib.util.spec_from_file_location('test_deploy',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        class Env:
            episode_step=0;episode_step_limit=10;task_name='fixture';eval_seed=0;env_seeds=[3];success=[False]
            def is_episode_end(self):return self.episode_step>=1
            def get_obs(self):return {'state':{}}
            def take_action(self,packet):self.episode_step+=1;self.success=[True]
        packet={a+s:[0.]*(6 if 'arm' in s else 1) for a in ('left','right') for s in ('_arm_joint_state','_ee_joint_state')}
        class Client:
            def __init__(self):self.polls=0;self.verdict=None;self.obs=None
            def call(self,func_name,**kw):
                if func_name=='update_obs':self.obs=kw['obs']
                if func_name=='trial_end':self.verdict=kw['obs']
                if func_name=='get_action':
                    self.polls+=1;return [{'manipisa':'wait'}] if self.polls==1 else [packet]
        env=Env();client=Client();module.eval_one_episode(env,client)
        self.assertEqual(env.episode_step,1);self.assertTrue(client.verdict['success'])
        self.assertEqual(client.obs['additional_info']['manipisa']['layout'],3)
