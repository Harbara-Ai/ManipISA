"""One-command offline check after installing requirements-offline.txt."""
import argparse
import importlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
from bootstrap import ROOT,verify

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--report',type=Path)
    args=parser.parse_args()
    if sys.version_info < (3,11):raise SystemExit('Core runtime requires Python 3.11+; pinned offline dependencies require Python 3.12+ (tested with 3.12.14)')
    versions={}
    for module,distribution in [('numpy','numpy'),('scipy','scipy'),('PIL','Pillow'),('yaml','PyYAML')]:
        try:importlib.import_module(module);versions[distribution]=importlib.metadata.version(distribution)
        except ImportError:raise SystemExit('Missing '+distribution+'. Run: python -m pip install -r requirements-offline.txt')
    print(json.dumps(dict(python=sys.version.split()[0],dependencies=versions,verified_files=verify())),flush=True)
    for script,options in [('robodojo_policy.py',[]),('robodojo_sim.py',[]),('robocasa_sim.py',[]),
                           ('robocasa_policy.py',['--episode','offline-fixture']),('robotwin.py',[])]:
        process=subprocess.run([sys.executable,'-B',str(ROOT/'scripts'/script),*options],capture_output=True,text=True,timeout=30)
        if process.returncode:raise SystemExit(script+' failed:\n'+process.stderr)
        print(json.dumps(dict(entrypoint=script,inspection_passed=True)),flush=True)
    command=[sys.executable,'-B',str(ROOT/'scripts/check_source.py')]
    if args.report:command+=['--report',str(args.report.resolve())]
    raise SystemExit(subprocess.call(command))

if __name__=='__main__':main()
