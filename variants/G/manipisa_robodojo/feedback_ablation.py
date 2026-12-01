"""Planner-facing projection only. Executor decisions and raw traces remain complete."""
from dataclasses import dataclass,fields
MOTION_TOOLS=frozenset({'move_pose','move_points','home'})
HIDDEN=frozenset({'reached','dist_to_target_m','orientation_error_deg','max_joint_error_rad',
                  'remaining_translation_world_m','blocked','status','note'})
@dataclass(frozen=True)
class Move:
    """Motion receipt: command, measured basic pose, path and action accounting.

    Explicit pose errors and arrival/blocked flags are withheld. Read images and state.
    ik_error reports planning rejection only; internal execution checks are unchanged.
    """
    arm:str
    target_xyz:tuple[float,float,float]
    start_xyz:tuple[float,float,float]
    final_xyz:tuple[float,float,float]
    pitch:float
    yaw:float
    roll:float
    path:str|None
    ik_error:str|None
    steps_used:int
    truncated:bool
@dataclass(frozen=True)
class Home:
    """Home receipt with native action accounting; inspect images and basic state."""
    arm:str
    steps_used:int
    truncated:bool
def masked_result(tool,result):
    cls=Move if tool in ('move_pose','move_points') else Home if tool=='home' else None
    return cls(**{f.name:getattr(result,f.name) for f in fields(cls)}) if cls else result
def masked_summary(tool,summary):
    return {k:v for k,v in summary.items() if k not in HIDDEN} if tool in MOTION_TOOLS else summary
def result_types(types):
    return tuple(Move if t.__name__=='Move' else Home if t.__name__=='Home' else t for t in types)
