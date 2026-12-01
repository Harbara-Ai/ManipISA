"""Read-only instrumentation shared by both frozen harnesses. Never changes packets."""
from __future__ import annotations
import functools, hashlib, json, os, threading, time, uuid
from datetime import datetime, timezone
from pathlib import Path

LOCK = threading.RLock()
def now(): return datetime.now(timezone.utc).isoformat()
def append(path, record):
    with LOCK:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with Path(path).open('a', encoding='utf-8') as f:
            f.write(json.dumps(record, ensure_ascii=False, allow_nan=False)+'\n')

def plain(x):
    if isinstance(x, dict): return {str(k):plain(v) for k,v in x.items()}
    if isinstance(x, (list,tuple)): return [plain(v) for v in x]
    if hasattr(x, 'tolist'): return plain(x.tolist())
    if isinstance(x,(str,int,float,bool)) or x is None:return x
    return str(type(x).__name__)

class ResponseLog:
    def __init__(self, response, path, record):
        self.response=response; self.path=path; self.record=record; self.start=time.perf_counter()
        self.buffer=b''; self.events=[]; self.closed=False; self.first=None
        self.raw=path.with_suffix('.response.sse').open('wb')
    def __getattr__(self,k):return getattr(self.response,k)
    def __enter__(self):return self
    def read1(self,n):
        chunk=self.response.read1(n)
        if chunk:
            if self.first is None:self.first=time.perf_counter()
            self.raw.write(chunk);self.raw.flush();self.buffer+=chunk
            while b'\n' in self.buffer:
                line,self.buffer=self.buffer.split(b'\n',1)
                if line.startswith(b'data:'):
                    try:
                        obj=json.loads(line[5:]); response=obj.get('response',{})
                        if response.get('usage') is not None:
                            self.events.append({'event_type':obj.get('type'), 'response_id':response.get('id'),
                                'model':response.get('model'), 'usage':response['usage'],
                                'system_fingerprint':response.get('system_fingerprint'), 'status':response.get('status')})
                    except (ValueError,AttributeError):pass
        return chunk
    def close(self, error=None):
        if self.closed:return
        self.closed=True;self.raw.close()
        self.record.update(ended_utc=now(),latency_s=time.perf_counter()-self.record.pop('_start'),
            first_byte_latency_s=None if self.first is None else self.first-self.record['_monotonic_start'],
            http_status=self.response.status,usage_events=self.events,error_type=error,
            missing_usage_reason=None if self.events else 'No provider usage event received',
            response_path=str(self.path.with_suffix('.response.sse')))
        self.record.pop('_monotonic_start',None)
        append(self.path.parent.parent/'llm_requests.raw.jsonl',self.record)
        self.response.close()
    def __exit__(self, typ, value, tb): self.close(None if typ is None else typ.__name__)

def install_proxy(module):
    original=module.DeepSeekResponsesProxy._open
    if getattr(original,'_main_telemetry',False):return
    @functools.wraps(original)
    def opened(self,path,body,content_type='application/json'):
        if path!='/responses':return original(self,path,body,content_type)
        dest=Path(self.log_path).parent/'requests';dest.mkdir(exist_ok=True)
        ident=uuid.uuid4().hex;target=dest/ident;target.with_suffix('.request.json').write_bytes(body)
        requested=json.loads(body);start=time.perf_counter()
        if requested.get('model')!='deepseek-flash' or requested.get('reasoning',{}).get('effort')!='high':
            raise RuntimeError('Formal model/effort drift; request blocked before upstream')
        record=dict(request_id=ident,started_utc=now(),request_path=str(target.with_suffix('.request.json')),
            request_sha256=hashlib.sha256(body).hexdigest(),requested_model=requested.get('model'),
            requested_reasoning=requested.get('reasoning'),_start=start,_monotonic_start=start)
        try:return ResponseLog(original(self,path,body,content_type),target,record)
        except BaseException as exc:
            record.update(ended_utc=now(),latency_s=time.perf_counter()-start,http_status=None,
                usage_events=[],error_type=type(exc).__name__,missing_usage_reason='Request failed before response')
            record.pop('_start',None);record.pop('_monotonic_start',None)
            append(dest.parent/'llm_requests.raw.jsonl',record);raise
    opened._main_telemetry=True;module.DeepSeekResponsesProxy._open=opened

def span_method(obj,name,category,path):
    original=getattr(obj,name,None)
    if original is None or getattr(original,'_main_telemetry',False):return
    @functools.wraps(original)
    def wrapped(*a,**kw):
        start=time.perf_counter();cpu=time.thread_time();started=now();error=None
        try:return original(*a,**kw)
        except BaseException as exc:error=type(exc).__name__;raise
        finally:append(path,dict(category=category,name=name,started_utc=started,ended_utc=now(),
            wall_time_s=time.perf_counter()-start,thread_cpu_time_s=time.thread_time()-cpu,
            thread_id=threading.get_ident(),error_type=error,
            tool_name=a[1] if name=='execute_tool' and len(a)>1 and isinstance(a[1],str) else None))
    wrapped._main_telemetry=True;setattr(obj,name,wrapped)
