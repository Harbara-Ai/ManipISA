"""RoboCasa public interface using the independent ManipISA robot host."""
from pathlib import Path
import json,os,time,hashlib
from dataclasses import dataclass
import point_geometry as geom
from manipisa_control.robot import RobotBase
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def save(p,x):
    p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,indent=2)+'\n',encoding='utf-8');os.replace(tmp,p)


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


@dataclass(frozen=True)
class State:
    """Only robot proprioception and the public instruction, never task predicate.

    tcp_pos is world metres. rotation is ManipISA's three-point frame.
    pose_points holds p0,p1,back. proprioception holds official Gym robot state.
    """
    step:int
    task:str
    tcp_pos:list
    rotation:list
    pose_points:dict
    proprioception:dict


class Robot(RobotBase):
    """ManipISA on RoboCasa365 PandaOmron, RGB-only with SAM3 and calibration.

    One short physical action per Python cell, followed by fresh RGB3 feedback.
    No object coordinates, depth, task-progress predicate, skill, or VLA.
    """
    NAME='ManipISA'
    CAMERAS=('robot0_agentview_left','robot0_agentview_right','robot0_eye_in_hand')
    IMAGE_ARTIFACTS={(c,'high'):c+'.png' for c in CAMERAS}
    ON_MOTION_IMAGES=tuple(c+'.png' for c in CAMERAS)
    STATEFUL_TOOLS=frozenset({'move_points','gripper','move_base'})
    ABSENT_MEMBERS=frozenset({'done','world_map'})
    SUMMARY_KEYS=('step','steps_used','reached','position_error_m','orientation_error_deg','task_success_verified')
    _motion_used=False
    @property
    def done(self):raise AttributeError('Official task success is evaluator-only')
    def world_map(self,*a,**kw):raise AttributeError('Depth/world maps are unavailable')
    def _state_from_envelope(self,e):
        d=e.get('state',e)
        return State(**{k:d[k] for k in State.__dataclass_fields__})
    def _summary_dict(self):
        s=self.state();return dict(step=s.step,tcp_pos=s.tcp_pos,pose_points=s.pose_points,proprioception=s.proprioception)
    def pose_points(self):
        """Current {p0,p1,back} in world metres. Translate all three to retain orientation."""
        return self.state().pose_points
    def move_points(self,p0,p1,back,gripper=0):
        """Ordered three-point pose: midpoint=panda grip site; back->midpoint=approach.

        p0->p1 is signed jaw axis; swapping it changes orientation 180 degrees.
        Separation 5-85 mm is a pose reference, not jaw width. back >=5 mm behind.
        gripper 1 close, -1 open, 0 preserve. Official OSC drives at most 87 steps.
        Arrival requires <=5 mm and <=5 degrees, with measured errors returned.
        Arrival says nothing about task/object success. Read fresh images.
        """
        geom.pose_from_points(p0,p1,back)
        if gripper not in (-1,0,1):raise ValueError('gripper must be -1,0,1')
        return self._stateful('move_points',dict(p0=list(p0),p1=list(p1),back=list(back),gripper=gripper),lambda p:p)
    def move_to(self,xyz):
        """Move the Panda grip site to world xyz, retaining its measured orientation."""
        s=self.state();p=geom.points_from_pose(xyz,s.rotation)
        return self.move_points(**p)
    def gripper(self,command):
        """Command +1 close or -1 open for 12 official steps; no grasp guarantee."""
        return self._stateful('gripper',dict(command=command),lambda p:p)
    def move_base(self,velocity,steps=10):
        """Official mobile-base/torso command [forward,lateral,yaw,torso], each -1..1.

        Execute 1-30 official steps. Inspect RGB and base state afterward.
        """
        return self._stateful('move_base',dict(velocity=list(velocity),steps=steps),lambda p:p)
    def camera_meta(self,camera,step=-1):
        """Intrinsics and camera-to-world transform for RGB; pixels (row,col), -Z forward."""
        return self._backend.state(step)['cameras'][camera]
    def pixel_to_plane(self,row,col,z,camera='robot0_agentview_left',step=-1):
        """Intersect the calibrated RGB ray with your assumed world height z, not measured depth."""
        o,d=geom.camera_ray(self.camera_meta(camera,step),row,col);return geom.at_height(o,d,z)
    def project_point(self,xyz,camera='robot0_agentview_left',step=-1):
        """Project world xyz to [row,col] in the same recorded camera image."""
        return geom.project(self.camera_meta(camera,step),xyz)
    def segment(self,text=None,point=None,camera='robot0_agentview_left',step=-1,min_score=.2):
        """SAM3 on recorded RGB; provide text OR [row,col]. Returns found, mask, box, score.

        Mask is 2D bool, box is pixels; no object coordinates or depth are returned.
        """
        from manipisa_control.vision import shared
        service = getattr(self._backend, 'segmenter', None) or shared()
        r=service.segment(self.image(camera,step=step),text_prompt=text,point=point,min_score=min_score)
        return dict(found=r.found,mask=r.mask,box=r.box,score=r.score,reason=r.reason)


class Backend:
    def __init__(self,root):
        import threading
        self.root=Path(root).resolve();self.index=0;self.cancelled=threading.Event()
    def state(self,step=-1):
        if step==-1:return read(self.root/'public/latest.json')
        return read(self.root/f'public/state-{int(step):06d}.json')
    def execute_tool(self,name,args):
        if name=='view_env_state':return self.state(args.get('step',-1))
        if self.cancelled.is_set() or self.episode_over():raise InterruptedError('Episode has ended')
        if name not in Robot.STATEFUL_TOOLS:raise ValueError('Unknown primitive')
        i=self.index;self.index+=1
        save(self.root/f'ipc/{i:06d}.request.json',dict(name=name,args=args))
        target=self.root/f'ipc/{i:06d}.response.json';deadline=time.monotonic()+180
        while not target.exists():
            if self.cancelled.is_set() or self.episode_over():raise InterruptedError('Episode ended during IPC')
            if time.monotonic()>deadline:
                self.cancel();raise TimeoutError('Simulator primitive timed out')
            time.sleep(.05)
        return read(target)
    def artifact(self,name,step=-1):
        if name not in Robot.ON_MOTION_IMAGES:raise ValueError('Only public RGB artifacts allowed')
        camera=name[:-4];p=self.root/self.state(step)['cameras'][camera]['path']
        if not p.resolve().is_relative_to(self.root/'public'):raise ValueError('Artifact outside public observations')
        return p.read_bytes()
    def env_steps(self):return self.state()['step']
    def solved(self):return False
    def episode_over(self):return (self.root/'episode-over.json').exists()
    def cancel(self):
        self.cancelled.set();save(self.root/'policy-cancelled.json',dict(cancelled=True))
    def close(self):self.cancel()
    def conclude(self):save(self.root/'policy-finished.json',dict(finished=True))

