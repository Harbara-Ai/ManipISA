"""RoboCasa simulator-side binding; evaluator remains Gym info.success."""
from pathlib import Path
import json,hashlib,os,subprocess,time
from datetime import datetime,timezone
BASE=Path(__file__).resolve().parent
RUNTIME=Path(os.environ.get('MANIPISA_ROBOCASA_ROOT','/path/to/robocasa-parent'))
def now(): return datetime.now(timezone.utc).isoformat()


def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def save(p, x):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(x, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    os.replace(tmp,p)


def append(p, x):
    with Path(p).open('a',encoding='utf-8') as f: f.write(json.dumps(x,ensure_ascii=False)+'\n')


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


class Simulator:
    def __init__(self,out,task,split,seed):
        import gymnasium, robocasa, robosuite, numpy as np, cv2
        from robocasa.utils.dataset_registry_utils import get_task_horizon
        from point_control import PANDA_TO_POINTS
        self.np=np; self.cv2=cv2; self.out=out; self.step=0; self.frame=0
        self.gripper=0.; self.success=False; self.closed=False; self.deadline=None
        try:self.horizon=int(get_task_horizon(task))
        except ValueError:
            import inspect
            from robocasa.environments.kitchen.kitchen import Kitchen
            self.horizon=int(inspect.signature(Kitchen.__init__).parameters['horizon'].default)
            if self.horizon!=1000:raise RuntimeError('Official Kitchen default changed')
        self.P=PANDA_TO_POINTS
        for mod,commit in [(robocasa,'3443cdf3dd20f9ae8ed41adba442059b506891d0'),(robosuite,'5ce6643f3092639d08f7b0f90ed1c6a84f50552c')]:
            checkout=RUNTIME/mod.__name__
            actual=subprocess.check_output(['git','-C',str(checkout),'rev-parse','HEAD'],text=True).strip()
            drift=subprocess.check_output(['git','-C',str(checkout),'-c','core.safecrlf=false','diff','--name-only','HEAD','--'],text=True).strip()
            assert actual==commit and not drift,(mod.__name__,actual,drift)
            assert Path(mod.__file__).resolve().is_relative_to(checkout)
        self.env=gymnasium.make('robocasa/'+task,split=split,seed=seed)
        self.obs,_=self.env.reset(seed=seed)
        self.sim=self.env.unwrapped.env; self.robot=self.sim.robots[0]
        self.ctrl=self.robot.composite_controller.part_controllers['right']
        assert self.ctrl.input_ref_frame=='base' and self.ctrl.input_type=='delta'
        assert np.allclose(self.ctrl.output_max,[.05,.05,.05,.5,.5,.5])
        assert self.ctrl._goal_update_mode=='achieved'
        self.cameras=list(self.env.unwrapped.camera_names)
        assert len(self.cameras)==3
        self.videos={}
        for camera in self.cameras:
            p=out/(camera+'.mp4')
            writer=cv2.VideoWriter(str(p),cv2.VideoWriter_fourcc(*'mp4v'),float(self.sim.control_freq),(256,256))
            if not writer.isOpened(): raise RuntimeError('Video writer unavailable')
            self.videos[camera]=writer
        self._video()
        meta=self.sim.get_ep_meta()
        save(out/'environment.json',dict(utc=now(),task=task,split=split,seed=seed,
             instruction=self.obs['annotation.human.task_description'],horizon=self.horizon,
             layout_id=meta['layout_id'],style_id=meta['style_id'],control_freq=self.sim.control_freq,
             robot=type(self.robot.robot_model).__name__,controller='official OSC_POSE, unchanged',
             initial_state_sha256=hashlib.sha256(self.sim.sim.get_state().flatten().tobytes()).hexdigest(),
             imports={'robocasa':robocasa.__file__,'robosuite':robosuite.__file__},
             observation_scope='RGB3 + proprioception + camera calibration; no depth/object poses/task predicate'))
        self.snapshot()

    def pose(self):
        self.ctrl.update(force=True)
        return self.ctrl.ref_pos.copy(),self.ctrl.ref_ori_mat.copy()

    def _video(self):
        for camera,writer in self.videos.items():
            writer.write(self.cv2.cvtColor(self.obs['video.'+camera],self.cv2.COLOR_RGB2BGR))

    def snapshot(self):
        import point_geometry as geom
        np=self.np; pos,rot=self.pose()
        record=dict(step=self.step,task=self.obs['annotation.human.task_description'],
                    tcp_pos=pos.tolist(),rotation=(rot@self.P).tolist(),
                    pose_points=geom.points_from_pose(pos,rot@self.P),
                    proprioception={k:v.tolist() for k,v in self.obs.items() if k.startswith('state.')},
                    cameras={},frame=self.frame)
        for camera in self.cameras:
            cid=self.sim.sim.model.camera_name2id(camera)
            t=np.eye(4); t[:3,:3]=self.sim.sim.data.cam_xmat[cid].reshape(3,3);t[:3,3]=self.sim.sim.data.cam_xpos[cid]
            focal=128/np.tan(np.deg2rad(self.sim.sim.model.cam_fovy[cid])/2)
            rel=f'public/frames/{self.frame:06d}-{camera}.png';p=self.out/rel;p.parent.mkdir(parents=True,exist_ok=True)
            from PIL import Image
            Image.fromarray(self.obs['video.'+camera]).save(p)
            record['cameras'][camera]=dict(path=rel,sha256=sha(p),intrinsic_matrix=[[float(focal),0,128],[0,float(focal),128],[0,0,1]],extrinsic_matrix=t.tolist())
        save(self.out/f'public/state-{self.step:06d}.json',record)
        save(self.out/'public/latest.json',record)
        save(self.out/'evaluator-status.json',dict(step=self.step,horizon=self.horizon,success=self.success,closed=self.closed,utc=now()))
        if (BASE/'queue.lock').exists():
            save(BASE/'queue-status.json',dict(status='running',pid=os.getpid(),utc=now(),episode=str(self.out),actions=self.step,official_horizon=self.horizon))
        self.frame+=1
        return record

    def action(self,translation=None,rotation=None,base=None):
        np=self.np
        if self.closed or self.success or self.step>=self.horizon: raise RuntimeError('Episode ended')
        if self.deadline and time.monotonic()>=self.deadline: raise TimeoutError('5400 second wall budget exhausted')
        a={'action.gripper_close':np.array([self.gripper],np.float32),
           'action.end_effector_position':np.asarray(translation if translation is not None else [0,0,0],np.float32),
           'action.end_effector_rotation':np.asarray(rotation if rotation is not None else [0,0,0],np.float32),
           'action.base_motion':np.asarray(base if base is not None else [0,0,0,0],np.float32),
           'action.control_mode':np.array([1. if base is not None else 0.],np.float32)}
        assert self.env.action_space.contains(a)
        append(self.out/'actions.jsonl',dict(event='requested',utc=now(),step=self.step+1,action={k:v.tolist() for k,v in a.items()}))
        self.obs,reward,terminated,truncated,info=self.env.step(a)
        self.step+=1;self.success=bool(info['success']);self.closed=bool(terminated or truncated) or self.step>=self.horizon
        append(self.out/'actions.jsonl',dict(event='executed',utc=now(),step=self.step,reward=float(reward),success=self.success,terminated=bool(terminated),truncated=bool(truncated),simulation_time=float(self.sim.sim.data.time),rgb_sha256={k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in self.obs.items() if k.startswith('video.')}))
        self._video()

    def execute(self,name,args):
        import point_geometry as geom
        from point_control import finite_vector,osc_command,pose_errors
        np=self.np;start=self.step; outcome={}
        if name=='move_points':
            target=geom.pose_from_points(args['p0'],args['p1'],args['back']);target_rot=target[:3,:3]@self.P.T
            if args.get('gripper',0)!=0:self.gripper=1. if args['gripper']>0 else 0.
            for _ in range(87):
                pos,rot=self.pose();delta,angle=pose_errors(target[:3,3],target_rot,pos,rot)
                if np.linalg.norm(delta)<=.005 and np.linalg.norm(angle)<=np.deg2rad(5):break
                d,r=osc_command(target[:3,3],target_rot,pos,rot,self.ctrl.origin_ori)
                self.action(d,r)
                if self.closed or self.success:break
            pos,rot=self.pose();delta,angle=pose_errors(target[:3,3],target_rot,pos,rot)
            outcome=dict(reached=bool(np.linalg.norm(delta)<=.005 and np.linalg.norm(angle)<=np.deg2rad(5)),position_error_m=float(np.linalg.norm(delta)),orientation_error_deg=float(np.rad2deg(np.linalg.norm(angle))))
        elif name=='gripper':
            command=float(args['command']); assert command in (-1,1)
            self.gripper=1. if command>0 else 0.
            for _ in range(12):
                self.action()
                if self.closed or self.success:break
        elif name=='move_base':
            velocity=finite_vector(args['velocity'],4,'base velocity');steps=int(args.get('steps',10))
            if np.max(np.abs(velocity))>1 or not 1<=steps<=30:raise ValueError('Invalid base command')
            for _ in range(steps):
                self.action(base=velocity)
                if self.closed or self.success:break
        else: raise ValueError('Unauthorized primitive '+name)
        outcome.update(steps_used=self.step-start,step=self.step,task_success_verified=None)
        state=self.snapshot()
        return dict(state=state,log={'result':outcome})

    def close(self):
        self.closed=True
        for writer in self.videos.values():writer.release()
        self.env.close()

