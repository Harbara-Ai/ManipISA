"""RoboCasa file-IPC policy using the independent ManipISA episode host."""
import argparse
import json
import os
from pathlib import Path
import sys
from bootstrap import ROOT, configure, verify

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--episode',type=Path,required=True);p.add_argument('--codex-bin',type=Path)
    p.add_argument('--sam3-checkpoint',type=Path);p.add_argument('--run',action='store_true')
    p.add_argument('--gpu-id',type=int,default=0)
    p.add_argument('--sam-precision',choices=['auto','float32','float16','bfloat16'],default='auto')
    args=p.parse_args();verify()
    if not args.run:print(json.dumps(dict(execution_started=False,runtime='independent ManipISA')));return
    if not os.environ.get('DEEPSEEK_API_KEY'):p.error('Set DEEPSEEK_API_KEY')
    if not args.codex_bin or not args.codex_bin.is_file():p.error('--codex-bin is required')
    if not args.sam3_checkpoint or not args.sam3_checkpoint.is_file():p.error('--sam3-checkpoint is required')
    configure('A');sys.path.insert(0,str(ROOT/'integrations/robocasa'))
    from robot import Robot,Backend,save
    from manipisa_control.vision import shared
    from manipisa_control.episode import run_episode
    if args.gpu_id<0:p.error('--gpu-id must be nonnegative')
    backend=Backend(args.episode);backend.segmenter=shared(str(args.sam3_checkpoint.resolve()),args.gpu_id,precision=args.sam_precision)
    robot=Robot(backend)
    save(args.episode/'policy-ready.json',dict(pid=os.getpid(),model='deepseek-flash',effort='high'))
    result=run_episode(robot,args.episode/'policy',task=robot.state().task,planner='deepseek',
                       codex_bin=str(args.codex_bin.resolve()),budget_s=5400.)
    save(args.episode/'policy-completion.json',dict(status=result['status'],official_score_owner='Gym info.success'))
    if result.get('error'):raise RuntimeError(result['error'])

if __name__=='__main__':main()
