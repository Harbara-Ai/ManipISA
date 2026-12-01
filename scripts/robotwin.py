"""Portable entry for the included RoboTwin Runtime; default is inspection only."""
from pathlib import Path
import argparse,json,os,runpy,sys
from bootstrap import ROOT,verify,configure

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task',default='adjust_bottle');p.add_argument('--seed',type=int,default=100000)
    p.add_argument('--model',choices=['deepseek-flash','gpt-6-astra'],default='deepseek-flash')
    p.add_argument('--official-root',type=Path);p.add_argument('--worker-python');p.add_argument('--output',type=Path)
    p.add_argument('--codex-bin');p.add_argument('--run',action='store_true')
    a,extra=p.parse_known_args();verify()
    if not a.run:
        print(json.dumps(dict(task=a.task,seed=a.seed,model=a.model,reasoning_effort='high',
            budget=dict(primitive_actions=128,model_calls=256,queries=64,wall_seconds=10800),
            execution_started=False),indent=2));return
    if a.official_root is None or a.worker_python is None or a.output is None:
        p.error('--official-root, --worker-python and --output required')
    if a.output.resolve().is_relative_to(ROOT) or a.output.exists():p.error('Use a new output directory outside the package')
    if a.model=='deepseek-flash' and not os.environ.get('DEEPSEEK_API_KEY'):p.error('Set DEEPSEEK_API_KEY through the environment')
    if a.model=='gpt-6-astra' and not a.codex_bin:p.error('--codex-bin must be the Linux executable path (Codex 0.165.0)')
    os.environ.update(MANIPISA_ROBOTWIN_ROOT=str(a.official_root.resolve()),MANIPISA_ROBOTWIN_PYTHON=a.worker_python)
    if a.codex_bin:os.environ['MANIPISA_CODEX_BIN']=a.codex_bin
    configure('A')
    twin=ROOT/'integrations/robotwin';sys.path.insert(0,str(twin))
    from portable_assets import verify_benchmark
    verify_benchmark(a.official_root)
    sys.argv=[str(twin/'run-policy.py'),'--task',a.task,'--seed',str(a.seed),'--model',a.model,'--output',str(a.output.resolve()),*extra]
    runpy.run_path(str(twin/'run-policy.py'),run_name='__main__')

if __name__=='__main__':main()
