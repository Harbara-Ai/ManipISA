"""Pinned QwenCloud vision/tool transport; public robot toolkit only.

Reuses the tested lossless evidence helpers, not the Anthropic transport.
Every wire request and raw SSE is recorded. Bounded transport retries are opt-in;
there is no model fallback, tool replay, or extension of the episode deadline.
"""
from __future__ import annotations
import base64
from copy import deepcopy
from datetime import datetime, timezone
from decimal import Decimal
import importlib.util
import json
import os
from pathlib import Path
import sys
import threading
import time
import uuid
import hashlib
from urllib.parse import urlparse

_spec = importlib.util.spec_from_file_location('_qwen_evidence_helpers', Path(__file__).with_name('claude_messages.py'))
_helpers = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _helpers
_spec.loader.exec_module(_helpers)
canonical, sha, save, append = _helpers.canonical, _helpers.sha, _helpers.save, _helpers.append
ProtocolError = _helpers.ProtocolError
MODEL = 'qwen3.8-flash'
EFFORT = 'xhigh'
ENDPOINT = 'https://cn-beijing.maas.qwencloudapi.com/compatible-mode/v1'
RATES = dict(input=.113, cache_read=.014, output=.382)

def now():
    return datetime.now(timezone.utc).isoformat()

class Evidence(_helpers.Evidence):
    def externalize(self, value):
        if isinstance(value, dict) and value.get('type') == 'image_url':
            url = value.get('image_url', {}).get('url', '')
            if url.startswith('data:') and ';base64,' in url:
                prefix, encoded = url.split(';base64,', 1)
                data = base64.b64decode(encoded, validate=True)
                digest = sha(data)
                path = self.root/'image-blobs'/(digest+'.bin')
                if not path.exists():
                    path.write_bytes(data)
                result = deepcopy(value)
                result['image_url'].pop('url')
                result['image_url'].update(image_ref=str(path.relative_to(self.root)), sha256=digest, data_prefix=prefix)
                return result
        return super().externalize(value)

    def restore(self, value):
        if isinstance(value, dict) and value.get('type') == 'image_url' and 'image_ref' in value.get('image_url', {}):
            result = deepcopy(value)
            image = result['image_url']
            data = (self.root/image.pop('image_ref')).read_bytes()
            if sha(data) != image.pop('sha256'):
                raise ProtocolError('Image reference hash mismatch')
            image['url'] = image.pop('data_prefix')+';base64,'+base64.b64encode(data).decode('ascii')
            return result
        return super().restore(value)

class Stream:
    def __init__(self):
        self.model = self.id = self.usage = self.finish_reason = None
        self.content = self.reasoning = ''
        self.calls = {}
        self.done = False

    def event(self, event):
        if event == '[DONE]':
            self.done = True
            return
        if event.get('error'):
            raise ProtocolError('Qwen stream error: '+str(event['error'].get('code', event['error'].get('type'))))
        if event.get('model'):
            if self.model and event['model'] != self.model:
                raise ProtocolError('Model changed during response')
            self.model = event['model']
        self.id = event.get('id') or self.id
        if event.get('usage') is not None:
            self.usage = deepcopy(event['usage'])
        choices = event.get('choices') or []
        if len(choices) > 1:
            raise ProtocolError('Multiple choices not authorized')
        for choice in choices:
            if choice.get('index', 0) != 0:
                raise ProtocolError('Unexpected choice index')
            delta = choice.get('delta') or {}
            self.content += delta.get('content') or ''
            self.reasoning += delta.get('reasoning_content') or ''
            for part in delta.get('tool_calls') or []:
                call = self.calls.setdefault(part['index'], dict(id='', type='function', function=dict(name='', arguments='')))
                for k in ('id', 'type'):
                    if part.get(k):
                        # IDs/type are normally present only in the first delta.
                        if call[k] and k == 'id' and call[k] != part[k]:
                            raise ProtocolError('Tool ID changed')
                        call[k] = part[k]
                for k in ('name', 'arguments'):
                    call['function'][k] += (part.get('function') or {}).get(k) or ''
            if choice.get('finish_reason'):
                self.finish_reason = choice['finish_reason']

    def finish(self):
        if not self.done or not self.finish_reason:
            raise ProtocolError('Incomplete SSE response; no tool executed')
        if self.model != MODEL:
            raise ProtocolError('Observable model identity drift: '+str(self.model))
        if self.finish_reason not in ('stop', 'tool_calls'):
            raise ProtocolError('Non-executable finish reason: '+str(self.finish_reason))
        message = dict(role='assistant', content=self.content or None)
        if self.reasoning:
            message['reasoning_content'] = self.reasoning
        if self.calls:
            message['tool_calls'] = [self.calls[i] for i in sorted(self.calls)]
        return dict(id=self.id, model=self.model, message=message, usage=self.usage, finish_reason=self.finish_reason)

def replay_sse(path):
    stream = Stream()
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        if line.startswith('data:'):
            payload = line[5:].strip()
            stream.event(payload if payload == '[DONE]' else json.loads(payload))
    return stream.finish()

def usage_fields(raw, *, compaction=False):
    if not isinstance(raw, dict):
        return None
    inp, out, total = (raw.get(k) for k in ('prompt_tokens', 'completion_tokens', 'total_tokens'))
    details = raw.get('prompt_tokens_details') or {}
    cached = details.get('cached_tokens', 0)
    if not all(type(v) is int and v >= 0 for v in (inp, out, total, cached)):
        return None
    if inp+out != total or cached > inp:
        raise ProtocolError('Token subset/total mismatch')
    # This transport requests implicit caching only. Never guess explicit cache charges.
    if details.get('cache_creation_input_tokens', 0) or raw.get('cache_creation_input_tokens', 0):
        raise ProtocolError('Unexpected explicit-cache usage requires accounting review')
    reasoning = (raw.get('completion_tokens_details') or {}).get('reasoning_tokens')
    if reasoning is not None and (type(reasoning) is not int or not 0 <= reasoning <= out):
        raise ProtocolError('Reasoning tokens are not an output subset')
    fee = (Decimal(inp-cached)*Decimal(str(RATES['input'])) + Decimal(cached)*Decimal(str(RATES['cache_read'])) + Decimal(out)*Decimal(str(RATES['output'])))/Decimal(1000000)
    return dict(input_tokens=inp, uncached_input_tokens=inp-cached, cached_input_tokens=cached,
                cache_creation_input_tokens=0, output_tokens=out, reasoning_output_tokens=reasoning,
                total_tokens=total, estimated_api_cost_usd=float(fee))

def image_block(path):
    source = _helpers.image_block(path)['source']
    return dict(type='image_url', image_url=dict(url='data:'+source['media_type']+';base64,'+source['data']))

def convert_block(block):
    if block.get('type') == 'text':
        return deepcopy(block)
    if block.get('type') == 'image':
        source = block['source']
        if source.get('type') != 'base64':
            raise ProtocolError('Only supplied public base64 images are authorized')
        return dict(type='image_url', image_url=dict(url='data:'+source['media_type']+';base64,'+source['data']))
    raise ProtocolError('Unexpected toolkit observation block')

class ChatClient:
    def __init__(self, key, out_dir, *, endpoint=ENDPOINT, transport=None, retry_delays=(), image_transport='inline'):
        if endpoint.rstrip('/') != ENDPOINT or not key:
            raise ValueError('Pinned official Beijing endpoint and environment credential required')
        self.key, self.out, self.transport = key, Path(out_dir), transport
        self.evidence, self.records = Evidence(out_dir), []
        self.retry_delays = tuple(retry_delays)
        if image_transport not in ('inline','official-oss'): raise ValueError('Unknown image transport')
        self.image_transport,self.uploaded=image_transport,{}
        if len(self.retry_delays)>5 or any(type(x) not in (int,float) or x<0 for x in self.retry_delays):
            raise ValueError('At most five nonnegative transport retry delays')

    def call(self, body, remaining, *, compaction=False):
        deadline=time.monotonic()+remaining
        logical_id=uuid.uuid4().hex
        if self.image_transport=='official-oss':
            save(self.out/'requests'/(logical_id+'.semantic-input.json'),self.evidence.externalize(body))
            body=self._oss_body(deepcopy(body),deadline)
        wire_hash=sha(canonical(body))
        for index in range(len(self.retry_delays)+1):
            left=deadline-time.monotonic()
            if left<=0: raise TimeoutError('Episode wall clock exhausted before request')
            try:
                return self._call_once(body,left,compaction=compaction,logical_id=logical_id,attempt=index+1)
            except Exception:
                r=self.records[-1] if self.records and self.records[-1].get('logical_request_id')==logical_id else {}
                response=self.out/'requests'/(str(r.get('request_id'))+'.response.sse')
                # Only transient transport failures qualify. Authentication, credit,
                # moderation, model identity and malformed completed replies do not.
                raw=response.read_bytes().lower() if response.exists() else b''
                excluded=any(x in raw for x in (b'arrearage',b'credit balance',b'insufficient_quota',b'spending limit',b'datainspectionfailed',b'authentication_error'))
                transient=(r.get('http_status') in (408,429,500,502,503,504,520,521,522,523,524) or r.get('error_type') in ('ConnectError','ConnectTimeout','ReadTimeout','WriteTimeout','ReadError','WriteError','RemoteProtocolError','PoolTimeout'))
                if excluded or not transient or index>=len(self.retry_delays): raise
                delay=self.retry_delays[index]
                if deadline-time.monotonic()<=delay: raise TimeoutError('Episode wall clock exhausted before retry')
                append(self.out/'transport-retries.jsonl',dict(utc=now(),logical_request_id=logical_id,failed_request_id=r['request_id'],next_attempt=index+2,delay_s=delay,request_sha256=wire_hash,tool_executed=False))
                time.sleep(delay)
                if sha(canonical(body))!=wire_hash: raise ProtocolError('Request changed before transport retry')

    def _call_once(self, body, remaining, *, compaction=False, logical_id=None, attempt=1):
        rid = uuid.uuid4().hex
        wire = self.evidence.request(rid, body)
        started = time.monotonic()
        record = dict(request_id=rid, started_utc=now(), requested_model=MODEL, reasoning_effort=EFFORT,
                      request_kind='compaction' if compaction else 'generation', request_sha256=sha(wire),
                      request_format='lossless-image-ref-v1', http_status=None, response_id=None,
                      usage_complete=False, raw_usage=None, usage=None, error_type=None,
                      logical_request_id=logical_id, transport_attempt=attempt)
        response_path = self.out/'requests'/(rid+'.response.sse')
        response_path.touch(exist_ok=False)
        try:
            if self.transport:
                status, headers, chunks = self.transport(wire, remaining)
                record.update(http_status=status, provider_request_id=headers.get('x-request-id'))
                self._headers(rid,headers)
                with response_path.open('wb') as output:
                    for chunk in chunks:
                        if self.key.encode() in chunk:
                            raise ProtocolError('Credential reflection; response not retained')
                        output.write(chunk)
            else:
                import httpx
                timeout = httpx.Timeout(connect=min(30., remaining), read=min(120., remaining), write=min(120., remaining), pool=min(30., remaining))
                headers={'Authorization':'Bearer '+self.key,'Content-Type':'application/json'}
                if self.image_transport=='official-oss':headers['X-DashScope-OssResourceResolve']='enable'
                with httpx.Client(headers=headers, timeout=timeout, follow_redirects=False) as client:
                    with client.stream('POST', ENDPOINT+'/chat/completions', content=wire) as response:
                        record.update(http_status=response.status_code, provider_request_id=response.headers.get('x-request-id') or response.headers.get('request-id'))
                        self._headers(rid,response.headers)
                        with response_path.open('wb') as output:
                            for chunk in response.iter_bytes():
                                if time.monotonic()-started > remaining:
                                    raise TimeoutError('Episode wall clock exhausted during API stream')
                                if self.key.encode() in chunk:
                                    raise ProtocolError('Credential reflection; response not retained')
                                output.write(chunk)
            if record['http_status'] != 200:
                raise ProtocolError('Qwen HTTP '+str(record['http_status']))
            message = replay_sse(response_path)
            record.update(response_id=message['id'], returned_model=message['model'], stop_reason=message['finish_reason'], raw_usage=message['usage'])
            usage = usage_fields(message['usage'], compaction=compaction)
            record.update(usage=usage, usage_complete=usage is not None)
            if usage is None:
                raise ProtocolError('Completed response lacks usage')
            save(self.out/'requests'/(rid+'.response.json'), message)
            return message
        except BaseException as exc:
            record.update(error_type=type(exc).__name__, error=str(exc).replace(self.key,'[redacted]')[:1000])
            raise
        finally:
            record.update(ended_utc=now(), latency_s=time.monotonic()-started)
            if response_path.exists():
                record['response_sha256'] = sha(response_path.read_bytes())
            self.records.append(record)
            append(self.out/'llm_requests.raw.jsonl', record)

    def _headers(self,rid,headers):
        safe={str(k).lower():str(v).replace(self.key,'[redacted]') for k,v in headers.items()
              if str(k).lower() not in ('authorization','proxy-authorization','set-cookie','cookie')}
        save(self.out/'requests'/(rid+'.response-headers.json'),safe)

    def _oss_body(self,value,deadline):
        if isinstance(value,dict):
            if value.get('type')=='image_url':
                url=value.get('image_url',{}).get('url','')
                if not url.startswith('data:image/') or ';base64,' not in url:
                    raise ProtocolError('Only supplied public image bytes may be uploaded')
                prefix,encoded=url.split(';base64,',1)
                data=base64.b64decode(encoded,validate=True);digest=sha(data)
                if digest not in self.uploaded:
                    self.uploaded[digest]=self._upload_image(data,digest,prefix[5:],deadline)
                value['image_url']['url']=self.uploaded[digest]
                return value
            return {k:self._oss_body(v,deadline) for k,v in value.items()}
        if isinstance(value,list):return [self._oss_body(v,deadline) for v in value]
        return value

    def _upload_image(self,data,digest,media_type,deadline):
        import httpx
        for index in range(len(self.retry_delays)+1):
            remaining=deadline-time.monotonic()
            if remaining<=0:raise TimeoutError('Episode wall clock exhausted before image upload')
            rec=dict(utc=now(),image_sha256=digest,bytes=len(data),media_type=media_type,attempt=index+1,model=MODEL,kind='file_upload_not_generation',usage_not_applicable=True)
            try:
                with httpx.Client(timeout=min(120,remaining),follow_redirects=False) as client:
                    response=client.get(ENDPOINT.split('/compatible-mode')[0]+'/api/v1/uploads',params={'action':'getPolicy','model':MODEL},headers={'Authorization':'Bearer '+self.key})
                    rec['policy_http_status']=response.status_code
                    if response.status_code!=200:raise ProtocolError('Upload policy HTTP '+str(response.status_code))
                    policy=response.json()['data']
                    host=urlparse(policy['upload_host'])
                    if host.scheme!='https' or not (host.hostname or '').endswith('.aliyuncs.com'):
                        raise ProtocolError('Unexpected official temporary-storage host')
                    filename=digest+'-'+uuid.uuid4().hex+'.png'
                    object_key=policy['upload_dir']+'/'+filename
                    fields={'OSSAccessKeyId':policy['oss_access_key_id'],'Signature':policy['signature'],'policy':policy['policy'],'x-oss-object-acl':policy['x_oss_object_acl'],'x-oss-forbid-overwrite':policy['x_oss_forbid_overwrite'],'key':object_key,'success_action_status':'200'}
                    response=client.post(policy['upload_host'],files={**{k:(None,v) for k,v in fields.items()},'file':(filename,data,media_type)},timeout=max(.1,min(120,deadline-time.monotonic())))
                    rec.update(upload_http_status=response.status_code,provider_request_id=response.headers.get('x-oss-request-id'),etag=response.headers.get('etag'))
                    if response.status_code!=200:raise ProtocolError('Temporary image upload HTTP '+str(response.status_code))
                    if rec['etag'] and rec['etag'].strip('"').lower()!=hashlib.md5(data).hexdigest():raise ProtocolError('Uploaded image ETag does not match exact bytes')
                    rec.update(oss_url='oss://'+object_key,expires_after_hours=48,automatic_provider_deletion=True)
                    return rec['oss_url']
            except Exception as exc:
                rec['error_type']=type(exc).__name__
                code=rec.get('upload_http_status',rec.get('policy_http_status'))
                transient=code in (408,429,500,502,503,504,520,521,522,523,524) or type(exc).__name__ in ('ConnectError','ConnectTimeout','ReadTimeout','WriteTimeout','ReadError','WriteError','RemoteProtocolError','PoolTimeout')
                if not transient or index>=len(self.retry_delays):raise
                delay=self.retry_delays[index]
                if deadline-time.monotonic()<=delay:raise TimeoutError('Episode wall clock exhausted before upload retry')
                time.sleep(delay)
            finally:
                rec['ended_utc']=now();append(self.out/'file-uploads.jsonl',rec)

def count_images(value):
    if isinstance(value, dict):
        return int(value.get('type') == 'image_url')+sum(count_images(x) for x in value.values())
    if isinstance(value, list):
        return sum(count_images(x) for x in value)
    return 0

def run_qwen_chat_agent(prompt, images, arm_toolkit, *, model, base_url=ENDPOINT,
                        api_key=None, max_turns=None, budget_s=5400., out_dir, arm='cells',
                        on_timeout=None, should_stop=None, max_tokens=128000, transport=None,
                        compact_bytes=24*1024**2, compact_images=450, compact_tokens=700000, retry_delays=(5,15,30), image_transport='official-oss',
                        **options):
    if model != MODEL or arm != 'cells' or options or max_turns is not None:
        raise ValueError('Pinned Qwen model/cells with unlimited Python calls required')
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    client = ChatClient(api_key or os.environ.get('DASHSCOPE_API_KEY'), out, endpoint=base_url, transport=transport,retry_delays=retry_delays,image_transport=image_transport)
    specs = deepcopy(arm_toolkit.get_tools_spec())
    if {x['name'] for x in specs} != {'python','finish'}:
        raise ValueError('Only python and finish authorized')
    tools = [dict(type='function', function=dict(name=x['name'],description=x.get('description',''),parameters=x['input_schema'])) for x in specs]
    latest_images = [image_block(p) for p in images]
    messages = [dict(role='system',content=prompt),dict(role='user',content=[dict(type='text',text='Begin the robot task using these current observations.')]+deepcopy(latest_images))]
    constant = dict(model=MODEL, stream=True, stream_options={'include_usage':True}, enable_thinking=True,
                    reasoning_effort=EFFORT, preserve_thinking=True, max_completion_tokens=max_tokens,
                    tools=tools, tool_choice='auto', parallel_tool_calls=False)
    deadline = time.monotonic()+budget_s
    ended = threading.Event()
    def expire():
        ended.set()
        if on_timeout:
            on_timeout()
    timer = threading.Timer(budget_s, expire)
    timer.daemon = True
    timer.start()
    errors, warnings, counts, seen = [], [], {}, set()
    compactions = nudges = 0
    status, returncode, last_usage = 'completed', 0, None
    try:
        while not ended.is_set() and not (should_stop and should_stop()):
            remaining = deadline-time.monotonic()
            if remaining <= 0:
                raise TimeoutError('Episode wall clock exhausted')
            body = dict(constant, messages=deepcopy(messages))
            if count_images(messages)>=compact_images or len(canonical(body))>=compact_bytes or (last_usage and last_usage['total_tokens']>=compact_tokens):
                # Explicit same-model, paid, recorded compaction. No tool execution.
                cm = deepcopy(messages)+[dict(role='user',content='Summarize the conversation for continuing this same robot episode. Preserve the task, Python variable/function definitions and state, object hypotheses grounded in public observations, attempted motions, failures and next steps. Do not invent benchmark scores or hidden scene information. Do not call tools.')]
                cb = {k:v for k,v in constant.items() if k not in ('tools','tool_choice','parallel_tool_calls')}
                reply = client.call(dict(cb,messages=cm),remaining,compaction=True)
                if reply['message'].get('tool_calls') or not reply['message'].get('content'):
                    raise ProtocolError('Compaction did not return a text summary')
                messages = [dict(role='system',content=prompt),dict(role='user',content=[dict(type='text',text='Continue the same episode; Python namespace and robot state persist. Previous conversation summary:\n'+reply['message']['content']),*deepcopy(latest_images)])]
                compactions += 1
                append(out/'qwen_events.jsonl',dict(type='compaction',request_id=client.records[-1]['request_id']))
                body = dict(constant,messages=deepcopy(messages))
            reply = client.call(body,deadline-time.monotonic())
            last_usage = client.records[-1]['usage']
            message = deepcopy(reply['message'])
            messages.append(message)
            save(out/'messages.json',client.evidence.externalize(messages))
            calls = message.get('tool_calls') or []
            if len(calls)>1:
                raise ProtocolError('Parallel tools rejected before execution')
            if not calls:
                nudges += 1
                if nudges>2:
                    warnings.append('Ended without finish after two neutral reminders')
                    break
                messages.append(dict(role='user',content='Continue using python, or call finish when the task is complete or you cannot progress.'))
                continue
            nudges = 0
            call = calls[0]
            name, cid = call['function']['name'], call.get('id')
            args = json.loads(call['function']['arguments'])
            if name not in ('python','finish') or not cid or cid in seen or not isinstance(args,dict):
                raise ProtocolError('Invalid, duplicate or unauthorized call')
            if ended.is_set() or (should_stop and should_stop()):
                break
            seen.add(cid)
            append(out/'qwen_events.jsonl',dict(type='tool_call',tool=name,call_id=cid,arguments=args))
            result = arm_toolkit.execute_tool(name,args)
            counts[name] = counts.get(name,0)+1
            blocks = deepcopy(getattr(result,'content_blocks',None))
            if blocks is None:
                blocks = [dict(type='text',text=str(result))]
            converted = [convert_block(x) for x in blocks]
            pictures = [x for x in converted if x['type']=='image_url']
            if pictures:
                latest_images = deepcopy(pictures)
            texts = [x['text'] for x in converted if x['type']=='text']
            messages.append(dict(role='tool',tool_call_id=cid,content='\n'.join(texts)))
            if pictures:
                messages.append(dict(role='user',content=[dict(type='text',text='Images returned by the preceding tool call:'),*pictures]))
            append(out/'qwen_events.jsonl',dict(type='tool_result',tool=name,call_id=cid,result=client.evidence.externalize(dict(content=blocks))))
            save(out/'messages.json',client.evidence.externalize(messages))
            if arm_toolkit.finish is not None:
                break
    except BaseException as exc:
        errors.append(type(exc).__name__+': '+str(exc).replace(client.key,'[redacted]')[:1000])
        status, returncode = ('timeout',None) if ended.is_set() or isinstance(exc,TimeoutError) else ('error',2)
    finally:
        timer.cancel()
    if ended.is_set():
        status,returncode = 'timeout',None
    complete = bool(client.records) and all(r['usage_complete'] for r in client.records)
    aggregate = {k:sum(r['usage'][k] for r in client.records) if complete else None for k in ('input_tokens','cached_input_tokens','cache_creation_input_tokens','output_tokens','total_tokens','estimated_api_cost_usd')}
    generation = dict(runtime='qwencloud-chat-completions',model=MODEL,effort=EFFORT,status=status,returncode=returncode,
                      requests=len(client.records),tool_calls=counts,errors=errors,warnings=warnings,compactions=compactions,
                      usage_complete=complete,reasoning_output_tokens=None,shell_commands=[],file_changes=0,**aggregate)
    save(out/'qwen-generation.json',generation)
    return generation
