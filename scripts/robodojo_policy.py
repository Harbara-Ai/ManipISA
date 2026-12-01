"""Independent ManipISA RoboDojo policy service. Default: inspect arguments only."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import sys
from bootstrap import ROOT, configure, verify, task_entry

PLANNERS = {'deepseek': ('deepseek-flash','high','DEEPSEEK_API_KEY'),
            'astra': ('gpt-6-astra','high','OPENAI_API_KEY'),
            'qwen': ('qwen3.8-flash','xhigh','DASHSCOPE_API_KEY'),
            'claude': ('claude-fable-5-2','high','ANTHROPIC_API_KEY')}

def load_native():
    from manipisa_control.bridge import PolicyModel
    from XPolicyLab.model_template import ModelTemplate
    class Model(PolicyModel, ModelTemplate):
        def __init__(self, config):
            ModelTemplate.__init__(self)
            PolicyModel.__init__(self, config)
    return Model

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--group',choices=list('ABCDEFG'),default='A')
    p.add_argument('--planner',choices=PLANNERS,default='deepseek')
    p.add_argument('--task',default='align_blocks');p.add_argument('--layout',type=int,default=0)
    p.add_argument('--official-root',type=Path);p.add_argument('--codex-bin',type=Path)
    p.add_argument('--sam3-checkpoint',type=Path);p.add_argument('--out',type=Path)
    p.add_argument('--gpu-id',type=int,default=0)
    p.add_argument('--sam-precision',choices=['auto','float32','float16','bfloat16'],default='auto')
    p.add_argument('--host',default='127.0.0.2');p.add_argument('--port',type=int,default=43635)
    p.add_argument('--run',action='store_true');p.add_argument('--describe',action='store_true')
    args=p.parse_args();verify();entry=task_entry(args.task,args.layout)
    model,effort,key=PLANNERS[args.planner]
    if not args.run:
        print(json.dumps(dict(entry=entry,planner=model,effort=effort,condition=args.group,
              runtime='independent ManipISA',wall_seconds=5400,execution_started=False),indent=2));return
    if args.official_root is None or not (args.official_root/'XPolicyLab').is_dir():p.error('--official-root must contain XPolicyLab')
    if args.out is None or args.out.exists() or args.out.resolve().is_relative_to(ROOT):p.error('--out must be a new directory outside the package')
    if args.planner in ('deepseek','astra') and (args.codex_bin is None or not args.codex_bin.is_file()):p.error('--codex-bin is required')
    if args.group!='B' and (args.sam3_checkpoint is None or not args.sam3_checkpoint.is_file()):p.error('--sam3-checkpoint is required except for B')
    if not os.environ.get(key):p.error('Missing environment credential: '+key)
    if not 1<=args.port<=65535:p.error('Invalid port')
    if args.gpu_id<0:p.error('--gpu-id must be nonnegative')
    configure(args.group);sys.path.extend([str(args.official_root.resolve()),str((args.official_root/'XPolicyLab').resolve())])
    args.out.mkdir(parents=True)
    config=dict(entry=entry,group=args.group,planner=args.planner,budget_s=5400.,poll_s=1.,
                action_type='joint',env_cfg_type='arx_x5',eval_batch=False,
                codex_bin=str(args.codex_bin.resolve()) if args.codex_bin else None,
                sam3_checkpoint=str(args.sam3_checkpoint.resolve()) if args.sam3_checkpoint else None,
                result_dir=str(args.out.resolve()),gpu_id=args.gpu_id,sam_precision=args.sam_precision)
    instance=load_native()(config)
    from client_server.ws.model_server import PolicyServer,PolicyServerConfig
    async def serve():
        server=PolicyServer(instance,PolicyServerConfig(host=args.host,port=args.port));await server.start()
        print(json.dumps(dict(listening=f'ws://{args.host}:{args.port}',model=model,group=args.group)),flush=True)
        try:
            while not (args.out/'stop-policy').exists():await asyncio.sleep(.25)
        finally:
            instance.bridge.abandon()
            if instance._episode:await asyncio.to_thread(instance._episode.join,5)
            await server.stop()
    asyncio.run(serve())

if __name__=='__main__':main()
