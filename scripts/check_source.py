"""Offline contract tests. No weights, GPU, credentials or external network."""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import unittest
from bootstrap import ROOT, configure, verify

SUITES=['core',*list('ABCDEFG'),'robocasa','robotwin']

def child(name):
    original_connect=socket.socket.connect
    def local_only(sock,address):
        if isinstance(address,tuple) and address[0] not in ('127.0.0.1','127.0.0.2','::1','localhost'):
            raise RuntimeError('External network disabled for offline tests')
        return original_connect(sock,address)
    socket.socket.connect=local_only
    sys.path.insert(0,str(ROOT/'tests'))
    if name in list('ABCDEFG'):
        configure(name);os.environ['MANIPISA_TEST_GROUP']=name
        modules=['test_groups']
    elif name=='core':
        configure('A')
        modules=['test_execution','test_robot_services','test_vision','test_bridge','test_host','test_interfaces','test_providers','test_source']
    elif name=='robocasa':
        configure('A');sys.path.insert(0,str(ROOT/'integrations/robocasa'));modules=['test_binding']
    elif name=='robotwin':
        configure('A');sys.path.insert(0,str(ROOT/'integrations/robotwin'))
        modules=['test_policy_fixes','test_gripper_delivery','test_astra_adapter','test_astra_audit']
    else:raise ValueError('Unknown suite')
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(modules))
    summary=dict(suite=name,tests=result.testsRun,failures=len(result.failures),errors=len(result.errors))
    print(json.dumps(summary),flush=True)
    return 0 if result.wasSuccessful() else 1

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--suite',choices=SUITES);p.add_argument('--report',type=Path)
    args=p.parse_args();verify()
    if args.suite:raise SystemExit(child(args.suite))
    summaries=[]
    for suite in SUITES:
        process=subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'--suite',suite],
                    capture_output=True,text=True,env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1'),timeout=180)
        if process.returncode:
            print(process.stdout);print(process.stderr,file=sys.stderr);raise SystemExit(process.returncode)
        summary=json.loads(process.stdout.strip().splitlines()[-1]);summaries.append(summary);print(json.dumps(summary),flush=True)
    result=dict(passed=True,tests=sum(x['tests'] for x in summaries),suites=summaries,
                paid_requests=0,simulation_runs=0,sam_model_loads=0,external_network=False,
                scope='Synthetic fixtures, real numerical code, subprocess Python and loopback/file IPC; no GPU/SAM/benchmark/model execution')
    if args.report:
        args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)

if __name__=='__main__':main()
