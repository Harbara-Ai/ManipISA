"""CPU-only scripted episode: real IK/executor/host, synthetic robot/RGB/SAM/planner."""
import argparse
import json
from pathlib import Path
import numpy as np
from bootstrap import configure, verify

class FixtureEnvironment:
    def __init__(self):
        self.state={arm+'_arm_joint_state':[0.,1.,1.,0.,0.,0.] for arm in ('left','right')}
        self.state.update({arm+'_ee_joint_state':[.5] for arm in ('left','right')})
        self.count=0
    def get_obs(self):
        image=np.zeros((48,64,3),np.uint8);image[16:32,24:40,0]=255
        meta=dict(color=image,intrinsic_matrix=[[50,0,32],[0,50,24],[0,0,1]],extrinsic_matrix=np.eye(4))
        return dict(state=self.state,instruction='Synthetic demonstration: inspect RGB, move TCP slightly, open gripper, finish.',
                    vision={camera:meta for camera in ('cam_head','cam_left_wrist','cam_right_wrist')})
    def get_status(self):return dict(step=self.count,step_limit=100)
    def step(self,packet):
        self.state.update(packet);self.count+=1
        return self.get_obs(),0.,False,{'status':self.get_status()}

class FixtureSegmenter:
    def segment(self,image,**kwargs):
        from manipisa_control.vision import Segmented
        mask=np.asarray(image)[:,:,0]>128
        return Segmented(True,mask,1.,[24,16,40,32],reason='synthetic fixture, not a SAM prediction')

def planner(toolkit,prompt,images):
    cells=["s=robo.segment('red square'); print(s.found, s.box)",
           "p=robo.pose_points('right'); p={k:(np.asarray(v)+[0.,.003,0.]).tolist() for k,v in p.items()}; robo.move_points(**p,arm='right',path='joint')",
           "robo.gripper(-1,arm='right')"]
    for source in cells:
        reply=toolkit.execute_tool('python',{'code':source})
        if reply.result.get('error'):raise RuntimeError(reply.result['error'])
        print(json.dumps(dict(cell=reply.result['cell'],native_steps=reply.result['env_steps'],rgb_images=len(reply.images))),flush=True)
    toolkit.execute_tool('finish',{'status':'success','summary':'Synthetic demo completed; no official task was evaluated.'})
    return dict(status='completed',returncode=0,errors=[],fixture=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    verify();configure('A')
    if a.out.exists():p.error('--out must be a new directory')
    from manipisa_control.native import NativeToolkit,NativeBackend
    from manipisa_control.robot import RoboDojoRobot
    from manipisa_control.episode import run_episode
    root=a.out.resolve();env=FixtureEnvironment();host=NativeToolkit(env,FixtureSegmenter(),root/'robot')
    try:
        result=run_episode(RoboDojoRobot(NativeBackend(host)),root/'policy',task=env.get_obs()['instruction'],
                           planner_runner=planner,budget_s=30.)
        print(json.dumps(dict(status=result['status'],native_steps=result['env_steps'],external_sam=False,
                             gpu=False,paid_requests=0,official_benchmark=False,output=str(root)),indent=2))
        if result['status']!='completed':raise SystemExit(result.get('error') or 'Demo failed')
    finally:host.close()

if __name__=='__main__':main()
