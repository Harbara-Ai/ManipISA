"""Distribution and official-checkout checks; no site-specific paths."""
from pathlib import Path
import hashlib
import json
import subprocess

ROOT=Path(__file__).resolve().parents[3]
PINS={'RoboDojo':'266130a3ec41ba9b20b0e5648d2f3542f219c06c',
      'XPolicyLab':'bb9a0b5f5136a74503b679af830bfd0a3a837d5c'}

def verify_core_tree():
    records=json.loads((ROOT/'CHECKSUMS.json').read_text())
    for name,digest in records.items():
        p=(ROOT/name).resolve()
        if not p.is_relative_to(ROOT) or not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=digest:
            raise ValueError('Distribution source mismatch: '+name)
    return {'source':'anonymous source distribution','verified_files':len(records)}

def verify_official_checkouts(root):
    result={}
    for label,p in [('RoboDojo',Path(root)),('XPolicyLab',Path(root)/'XPolicyLab')]:
        revision=subprocess.check_output(['git','-C',str(p),'rev-parse','HEAD'],text=True,timeout=30).strip()
        if revision!=PINS[label]:raise ValueError(label+' revision differs from the supported integration')
        if subprocess.run(['git','-C',str(p),'diff','--quiet','--ignore-submodules=all','HEAD','--'],timeout=60).returncode:
            raise ValueError(label+' has changed tracked evaluator sources')
        result[label]=revision
    return result
