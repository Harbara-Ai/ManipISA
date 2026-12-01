"""Register the client adapter and launch the official Windows evaluator.

Without --run or --check-only only arguments are described. No inference is
started by this script. Start robodojo_policy.py separately, with the same task,
layout and port. The registration writes an untracked policy directory into the
supplied official checkout; an existing, different policy is never overwritten.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import runpy
import shutil
import sys
from bootstrap import ROOT,verify,task_entry

def register(official):
    source=ROOT/'integrations/robodojo/policy/ManipISA'
    target=official/'XPolicyLab/policy/ManipISA'
    if target.exists():
        for p in source.iterdir():
            if p.is_file() and (not (target/p.name).is_file() or p.read_bytes()!=(target/p.name).read_bytes()):
                raise RuntimeError('Existing policy differs; choose a clean benchmark checkout')
    else:shutil.copytree(source,target)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task',default='align_blocks');p.add_argument('--layout',type=int,default=0)
    p.add_argument('--official-root',type=Path);p.add_argument('--output',type=Path)
    p.add_argument('--host',default='127.0.0.2');p.add_argument('--port',type=int,default=43635)
    p.add_argument('--run',action='store_true');p.add_argument('--check-only',action='store_true')
    args,extra=p.parse_known_args();verify();entry=task_entry(args.task,args.layout)
    if not args.run and not args.check_only:
        print(json.dumps(dict(entry=entry,execution_started=False,official_evaluator_required=True),indent=2));return
    if os.name!='nt':p.error('This integration uses the Windows Isaac Sim environment')
    if args.official_root is None or args.output is None:p.error('--official-root and --output required')
    official=args.official_root.resolve();output=args.output.resolve()
    if output.is_relative_to(ROOT) or output.exists():p.error('Output must be a new directory outside the package')
    register(official)
    simroot=ROOT/'integrations/robodojo';sys.path[:0]=[str(simroot),str(ROOT/'src')]
    import run_windows_sim
    original=runpy.run_path
    def run_path(path,*a,**kw):
        if Path(path).as_posix().endswith('/src/eval_client/main.py'):
            from env.seed_manager.seed_manager import SeedManager
            init=SeedManager.init_eval
            def selected(self,*a,**kw):
                init(self,*a,**kw)
                if args.layout not in self.seed_list:raise RuntimeError('Requested layout absent from official assets')
                self.seed_list=[args.layout];self.st_idx,self.ed_idx,self.idx=0,1,0;self._current_batch_seeds=None
                layout=Path(self.seed_info[args.layout]['scene_layout'])
                (output/'layout-selection.json').write_text(json.dumps(dict(layout=args.layout,eval_seed=0,
                    sha256=hashlib.sha256(layout.read_bytes()).hexdigest()),indent=2))
            SeedManager.init_eval=selected
            from isaaclab.app import AppLauncher
            init_app=AppLauncher.__init__
            def started(self,*a,**kw):
                init_app(self,*a,**kw)
                import src.eval_client.eval_env as module
                create=module.create_eval_env
                def checked(*a,**kw):
                    env=create(*a,**kw)
                    if int(env.step_lim)!=entry['action_limit']:raise RuntimeError('Official action limit differs')
                    action=env.take_action
                    def recorded(value):
                        def plain(v):
                            if isinstance(v,dict):return {k:plain(x) for k,x in v.items()}
                            if isinstance(v,(list,tuple)):return [plain(x) for x in v]
                            return v.tolist() if hasattr(v,'tolist') else v
                        try:return action(value)
                        finally:
                            with (output/'native-actions.jsonl').open('a') as f:f.write(json.dumps(plain(value))+'\n')
                    env.take_action=recorded;return env
                module.create_eval_env=checked
            AppLauncher.__init__=started
            def reject_restart(*a,**kw):raise RuntimeError('Automatic restart disabled; preserve this attempt')
            os.execv=reject_restart
        return original(path,*a,**kw)
    runpy.run_path=run_path
    sys.argv=[str(simroot/'run_windows_sim.py'),'--robodojo-root',str(official),'--task',entry['runtime_task'],
              '--seed','0','--one-episode','--host',args.host,'--port',str(args.port),'--output',str(output),
              '--graphics-api','d3d12','--sync-physics-to-usd','--cpu-threads','4',*extra]
    if args.check_only:sys.argv+=['--check-only']
    run_windows_sim.main()

if __name__=='__main__':main()
