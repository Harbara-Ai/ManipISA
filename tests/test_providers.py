import json
from pathlib import Path
import sys
import tempfile
import unittest
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from providers import qwen_chat as qwen, claude_messages as claude
from manipisa_control.cells import ToolResult
from manipisa_control.episode import _codex_argv

class Toolkit:
    finish=None;turn_budget_exhausted=False
    def __init__(self):self.calls=[]
    def get_tools_spec(self):return [dict(name=name,input_schema={'type':'object','properties':{}}) for name in ('python','finish')]
    def execute_tool(self,name,args):
        self.calls.append((name,args))
        if name=='finish':self.finish=args
        return ToolResult({'ok':True,'stdout':'42'})

class ProviderTests(unittest.TestCase):
    def test_qwen_stream_dispatches_python_then_finish_without_network(self):
        toolkit=Toolkit();count=[0]
        def transport(wire,remaining):
            body=json.loads(wire);self.assertEqual(body['model'],qwen.MODEL)
            i=count[0];count[0]+=1;name='python' if i==0 else 'finish'
            args={'code':'6*7'} if i==0 else {'status':'success','summary':'fixture'}
            event=dict(id='fixture',model=qwen.MODEL,choices=[dict(index=0,delta={'tool_calls':[dict(index=0,id='call'+str(i),type='function',function=dict(name=name,arguments=json.dumps(args)))]},finish_reason='tool_calls')],usage=dict(prompt_tokens=10,completion_tokens=5,total_tokens=15))
            return 200,{},[('data: '+json.dumps(event)+'\n\ndata: [DONE]\n\n').encode()]
        with tempfile.TemporaryDirectory() as tmp:
            result=qwen.run_qwen_chat_agent('fixture',[],toolkit,model=qwen.MODEL,api_key='fixture-credential',out_dir=tmp,
                    transport=transport,retry_delays=(),image_transport='inline',budget_s=5)
        self.assertEqual(result['errors'],[]);self.assertEqual([c[0] for c in toolkit.calls],['python','finish'])
        self.assertEqual(result['total_tokens'],30)
    def test_claude_native_blocks_dispatch_without_network(self):
        toolkit=Toolkit();count=[0]
        def transport(wire,remaining):
            i=count[0];count[0]+=1;name='python' if i==0 else 'finish'
            args={'code':'6*7'} if i==0 else {'status':'success','summary':'fixture'}
            events=[dict(type='message_start',message=dict(id='fixture',model=claude.MODEL,usage={'input_tokens':10,'output_tokens':0})),
                    dict(type='content_block_start',index=0,content_block={'type':'tool_use','id':'call'+str(i),'name':name,'input':args}),
                    dict(type='content_block_stop',index=0),dict(type='message_delta',delta={'stop_reason':'tool_use'},usage={'output_tokens':5}),
                    dict(type='message_stop')]
            return 200,{},[('data: '+json.dumps(e)+'\n\n').encode() for e in events]
        with tempfile.TemporaryDirectory() as tmp:
            result=claude.run_claude_messages_agent('fixture',[],toolkit,model=claude.MODEL,api_key='fixture-credential',out_dir=tmp,transport=transport,budget_s=5)
        self.assertEqual(result['errors'],[]);self.assertEqual([c[0] for c in toolkit.calls],['python','finish'])
    def test_incomplete_streams_do_not_produce_tool_calls(self):
        for stream in (qwen.Stream(),claude.Stream()):
            with self.assertRaises(Exception):stream.finish()
    def test_codex_launch_uses_own_mcp_and_no_shell_or_agents(self):
        command=_codex_argv(codex_bin='/fixture/codex',model='gpt-6-astra',reasoning_effort='high',
                endpoint='http://127.0.0.1:1234',token='fixture',workspace=Path('/fixture/work'),last_message=Path('/fixture/last'),images=[])
        text=' '.join(command)
        self.assertIn('manipisa_control.mcp_stdio',text);self.assertIn('--disable shell_tool',text)
        self.assertIn('--disable multi_agent',text)
    def test_deepseek_provider_rejects_nonlocal_proxy(self):
        from transport.deepseek_codex import provider_overrides
        with self.assertRaises(ValueError):provider_overrides(dict(model='deepseek-flash',reasoning_effort='high',deepseek_proxy_url='https://example.com'))
