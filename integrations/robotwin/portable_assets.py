"""Check immutable benchmark code and path-independent asset parameters."""
from pathlib import Path
import argparse,hashlib,json
import yaml

ROOT=Path(__file__).resolve().parent

def canonical(value,benchmark):
    value=json.loads(json.dumps(value))
    kin=value['robot_cfg']['kinematics']
    prefix=str(benchmark.resolve()).replace('\\','/').rstrip('/')+'/'
    for key in ('urdf_path','collision_spheres'):
        name=str(kin[key]).replace('\\','/')
        if name.startswith('${ROBOTWIN_ROOT}/'):continue
        accepted=[prefix]
        if len(prefix)>2 and prefix[1]==':':accepted.append('/mnt/'+prefix[0].lower()+prefix[2:])
        match=next((p for p in accepted if name.startswith(p)),None)
        if not match:raise ValueError('Asset must belong to the supplied benchmark: '+key)
        kin[key]='${ROBOTWIN_ROOT}/'+name[len(match):]
    return json.dumps(value,sort_keys=True,separators=(',',':')).encode()

def verify_benchmark(benchmark,pins=None):
    benchmark=Path(benchmark).resolve()
    pins=pins or json.loads((ROOT/'source-manifest.json').read_text())
    for name,digest in pins['source_and_config_sha256'].items():
        if hashlib.sha256((benchmark/name).read_bytes()).hexdigest()!=digest:
            raise RuntimeError('Benchmark source differs: '+name)
    for name,digest in pins['relocatable_config_sha256'].items():
        value=yaml.safe_load((benchmark/name).read_text())
        if hashlib.sha256(canonical(value,benchmark)).hexdigest()!=digest:
            raise RuntimeError('Benchmark config differs beyond its installation paths: '+name)
    return True

def install_paths(benchmark):
    benchmark=Path(benchmark).resolve()
    pins=json.loads((ROOT/'source-manifest.json').read_text())
    for name in pins['relocatable_config_sha256']:
        target=benchmark/name
        if not target.is_file():raise FileNotFoundError(name+'; install official assets first')
        value=yaml.safe_load((ROOT/'asset-configs'/target.name).read_text())
        for key in ('urdf_path','collision_spheres'):
            suffix=value['robot_cfg']['kinematics'][key].split('${ROBOTWIN_ROOT}/',1)[1]
            path=benchmark/suffix
            if not path.is_file():raise FileNotFoundError(suffix)
            value['robot_cfg']['kinematics'][key]=path.as_posix()
        backup=target.with_suffix(target.suffix+'.before-manipisa')
        if not backup.exists():backup.write_bytes(target.read_bytes())
        target.write_text(yaml.safe_dump(value,sort_keys=False),encoding='utf-8')
    verify_benchmark(benchmark,pins)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('benchmark',type=Path)
    p.add_argument('--install-paths',action='store_true');a=p.parse_args()
    if a.install_paths:install_paths(a.benchmark)
    else:verify_benchmark(a.benchmark)
    print('Benchmark code, configuration and installation paths verified.')
