"""One RoboCasa episode using the stock Gym environment and ManipISA adapter.

The default is descriptive. --run explicitly starts a simulator and paid policy.
Paths to benchmarks, Python, Codex and SAM3 are supplied by the installing user.
"""
from pathlib import Path
import argparse
import json
import os
import subprocess
import sys
import time
from bootstrap import ROOT,verify

def linux_path(p):
    p=Path(p).resolve().as_posix()
    return '/mnt/'+p[0].lower()+p[2:] if len(p)>1 and p[1]==':' else p

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task',default='PickPlaceCounterToCabinet');p.add_argument('--seed',type=int,default=0)
    p.add_argument('--split',default='pretrain');p.add_argument('--output',type=Path)
    p.add_argument('--benchmark-parent',type=Path,help='Parent containing robocasa/ and robosuite/ Git checkouts')
    p.add_argument('--policy-python',default=sys.executable);p.add_argument('--codex-bin')
    p.add_argument('--sam3-checkpoint');p.add_argument('--wsl',action='store_true')
    p.add_argument('--run',action='store_true');args=p.parse_args();verify()
    if not args.run:
        print(json.dumps(dict(task=args.task,split=args.split,seed=args.seed,wall_seconds=5400,execution_started=False),indent=2));return
    if any(x is None for x in (args.output,args.benchmark_parent,args.codex_bin,args.sam3_checkpoint)):p.error('Output, benchmark parent, Codex and SAM3 paths required')
    if not os.environ.get('DEEPSEEK_API_KEY'):p.error('Set DEEPSEEK_API_KEY in the environment')
    out=args.output.resolve()
    if out.is_relative_to(ROOT):p.error('Output must be outside the package')
    out.mkdir(parents=True,exist_ok=False);(out/'ipc').mkdir();(out/'policy').mkdir()
    os.environ['MANIPISA_ROBOCASA_ROOT']=str(args.benchmark_parent.resolve())
    sys.path.insert(0,str(ROOT/'integrations/robocasa'))
    from simulator import Simulator,read,save,now
    sim=policy=None;error=None;start=time.monotonic()
    try:
        sim=Simulator(out,args.task,args.split,args.seed)
        script=ROOT/'scripts/robocasa_policy.py'
        command=[args.policy_python,'-B',linux_path(script) if args.wsl else str(script),
                 '--episode',linux_path(out) if args.wsl else str(out),'--codex-bin',args.codex_bin,
                 '--sam3-checkpoint',args.sam3_checkpoint,'--run']
        env=dict(os.environ)
        if args.wsl:
            if os.name!='nt':p.error('--wsl is for a Windows simulator')
            command=['wsl.exe','-d','Ubuntu-22.04','--',*command]
            env['WSLENV']=':'.join(filter(None,[env.get('WSLENV',''),'DEEPSEEK_API_KEY']))
        flags={'creationflags':subprocess.CREATE_NO_WINDOW} if os.name=='nt' else {}
        with (out/'policy.stdout.log').open('wb') as stdout,(out/'policy.stderr.log').open('wb') as stderr:
            policy=subprocess.Popen(command,env=env,stdout=stdout,stderr=stderr,**flags)
            index=0
            while policy.poll() is None:
                if (out/'policy-ready.json').exists() and sim.deadline is None:sim.deadline=time.monotonic()+5400
                if sim.deadline and time.monotonic()>sim.deadline+90:raise TimeoutError('Policy wall and cleanup limit exceeded')
                request=out/f'ipc/{index:06d}.request.json'
                if request.exists() and not (out/'policy-cancelled.json').exists():
                    data=read(request)
                    try:reply=sim.execute(data['name'],data['args'])
                    except Exception as exc:reply={'error':type(exc).__name__+': '+str(exc)};sim.snapshot()
                    save(out/f'ipc/{index:06d}.response.json',reply);index+=1
                if sim.closed or sim.success:save(out/'episode-over.json',dict(reason='official_evaluator_ended'))
                time.sleep(.05)
            if policy.returncode:raise RuntimeError('Policy exited with code '+str(policy.returncode))
    except BaseException as exc:
        error=type(exc).__name__+': '+str(exc);raise
    finally:
        if policy is not None and policy.poll() is None:
            save(out/'episode-over.json',dict(reason='host_error'))
            try:policy.wait(timeout=30)
            except subprocess.TimeoutExpired:policy.terminate();policy.wait(timeout=15)
        if sim:sim.close()
        pr=read(out/'policy/result.json') if (out/'policy/result.json').exists() else None
        raw=bool(error is None and pr and pr.get('status') in ('completed','timeout') and not pr.get('error') and not (pr.get('generation') or {}).get('errors'))
        save(out/'result.json',dict(task=args.task,seed=args.seed,success=sim.success if sim else None,
            actions=sim.step if sim else 0,official_horizon=sim.horizon if sim else None,raw_valid=raw,
            error=error,total_wall_s=time.monotonic()-start,model='deepseek-flash',effort='high',utc=now()))

if __name__=='__main__':main()
