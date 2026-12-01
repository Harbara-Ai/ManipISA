"""Windows file-backed transport for the pinned official PhysX detector.

Keep Kit's inherited handles unchanged. Read both the parent's merged native
stdout/stderr file and Kit's native log, using the original parser, stale-round
filter, throttling and fatal watchdog. Input logs are never truncated by reset.
This is host instrumentation; no log or private state is exposed to the policy.
"""
from __future__ import annotations
import atexit
import builtins
import ctypes
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import threading
import time
import types
import uuid

OFFICIAL_SOURCE_SHA256='e2bfb9f77ad7a2631f8b40ccbff37126a6c360b3d60f3069f04b6a41f7465c50'
MODULE_NAME='src.eval_client.physx_warning_monitor'
PROFILE='windows-physx-file-monitor-v2'


def _handle_identity(handle):
    from ctypes import wintypes as w
    class Info(ctypes.Structure):
        _fields_=[('attrs',w.DWORD),('created',w.FILETIME),('accessed',w.FILETIME),
            ('written',w.FILETIME),('volume',w.DWORD),('size_high',w.DWORD),
            ('size_low',w.DWORD),('links',w.DWORD),('index_high',w.DWORD),('index_low',w.DWORD)]
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.GetFileInformationByHandle.argtypes=[w.HANDLE,ctypes.POINTER(Info)]
    kernel.GetFileInformationByHandle.restype=w.BOOL
    info=Info()
    if not kernel.GetFileInformationByHandle(handle,ctypes.byref(info)):
        raise ctypes.WinError(ctypes.get_last_error())
    return info.volume,info.index_high,info.index_low


def _verify_output_handles(capture):
    import msvcrt
    from ctypes import wintypes as w
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.GetStdHandle.argtypes=[w.DWORD];kernel.GetStdHandle.restype=w.HANDLE
    with capture.open('rb') as stream:
        identity=_handle_identity(msvcrt.get_osfhandle(stream.fileno()))
    for fd,std in ((1,-11),(2,-12)):
        if _handle_identity(msvcrt.get_osfhandle(fd))!=identity:
            raise RuntimeError('CRT output is not the declared capture file')
        if _handle_identity(kernel.GetStdHandle(std & 0xffffffff))!=identity:
            raise RuntimeError('Win32 output is not the declared capture file')
    return identity


def install(root, mirror_directory, *, capture_path, kit_log_path, report_path=None):
    if os.name!='nt':raise RuntimeError('Windows Python required')
    source=Path(root).resolve()/'src/eval_client/physx_warning_monitor.py'
    raw=source.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=OFFICIAL_SOURCE_SHA256:
        raise RuntimeError('Unsupported official PhysX monitor source hash')
    capture,kit,mirror=map(lambda p:Path(p).resolve(),(capture_path,kit_log_path,mirror_directory))
    if not capture.is_file() or capture==kit or capture.is_relative_to(mirror) or kit.is_relative_to(mirror):
        raise RuntimeError('Distinct capture, Kit log and private mirror paths required')
    existing=sys.modules.get(MODULE_NAME)
    if existing:
        evidence=getattr(existing,'_manipisa_windows_evidence',{})
        if evidence.get('profile')==PROFILE and evidence.get('capture_path')==str(capture) and evidence.get('kit_log_path')==str(kit):return evidence
        raise RuntimeError('PhysX monitor was already imported')
    identity=_verify_output_handles(capture)
    mirror.mkdir(parents=True,exist_ok=True)
    evidence=dict(profile=PROFILE,official_source_sha256=OFFICIAL_SOURCE_SHA256,
        official_source_bytes_unchanged=True,capture_path=str(capture),kit_log_path=str(kit),
        mirror_directory=str(mirror),standard_handles_unchanged=True,started=False,
        parser_and_watchdog='pinned official implementation',kit_verified=False)
    save_lock=threading.Lock()
    def save():
        if report_path is None:return
        target=Path(report_path);target.parent.mkdir(parents=True,exist_ok=True)
        with save_lock:
            temp=target.with_suffix('.writing');temp.write_text(json.dumps(evidence,indent=2)+'\n');temp.replace(target)
    def module_import(name,globals=None,locals=None,fromlist=(),level=0):
        if name=='fcntl' and level==0:return types.SimpleNamespace(F_SETPIPE_SZ=1031)
        return builtins.__import__(name,globals,locals,fromlist,level)
    spec=importlib.util.spec_from_file_location(MODULE_NAME,source)
    module=importlib.util.module_from_spec(spec)
    module.__dict__['__builtins__']=dict(vars(builtins),__import__=module_import)
    sys.modules[MODULE_NAME]=module
    try:
        exec(compile(raw,str(source),'exec'),module.__dict__)
        original=module.PhysXWarningMonitor
        class FileMonitor(original):
            MIRROR_DIR=str(mirror)
            def __init__(self):
                super().__init__()
                self._io_lock=threading.RLock()
                self._inputs={p:dict(file=None,identity=None,position=0,buf=b'',generation=-1,throttle=None) for p in (capture,kit)}
                self._reader=None;self._capture_fault=None;self._marker=None;self._marker_sources=set()

            def _fault(self,exc):
                self._capture_fault=str(exc)
                with self._lock:
                    if self._fatal_message is None:self._fatal_message='Windows PhysX capture unavailable: '+str(exc)
                    self._fatal_requires_shell_restart=True
                self._fatal_event.set()

            def start(self,enabled=True):
                if self._started:return
                if not enabled:self._started=True;return
                if _verify_output_handles(capture)!=identity:raise RuntimeError('Capture handles changed before start')
                self._mirror_path=str(mirror/('physx_monitor_'+str(os.getpid())+'.log'))
                self._mirror_fp=open(self._mirror_path,'ab',buffering=0)
                self._started=True
                self._pump()
                if self._capture_fault:raise RuntimeError(self._capture_fault)
                self._reader=threading.Thread(target=self._watch,name='PhysX-native-file-reader',daemon=True)
                self._fatal_watchdog_thread=threading.Thread(target=self._fatal_watchdog_loop,name='PhysX-fatal-watchdog',daemon=True)
                self._reader.start();self._fatal_watchdog_thread.start()
                evidence['started']=True;save();atexit.register(self.shutdown)

            def _emit(self,saved_fd,data):
                # Never echo into capture: that would create a feedback loop.
                with self._lock:
                    if self._mirror_fp is not None:self._mirror_fp.write(data)

            def _pump(self):
                if not self._started or self._shutdown or self._capture_fault:return
                with self._io_lock:
                    try:
                        if _verify_output_handles(capture)!=identity:raise RuntimeError('Output handles changed')
                        for path,state in self._inputs.items():
                            if not path.exists():
                                if path==kit and state['file'] is None:continue
                                raise RuntimeError('Input log disappeared: '+str(path))
                            stat=path.stat();file_id=(stat.st_dev,stat.st_ino)
                            if state['file'] is None:
                                state['file']=path.open('rb',buffering=0);state['identity']=file_id
                            elif file_id!=state['identity'] or stat.st_size<state['position']:
                                raise RuntimeError('Input log replaced or truncated: '+str(path))
                            if state['generation']!=self._throttle_generation:
                                state['throttle']=module._ThrottleState(self.THROTTLE_INTERVAL_S,self.THROTTLE_KEY_CAP)
                                state['generation']=self._throttle_generation
                            remaining=stat.st_size-state['position']
                            if remaining>32*1024*1024:raise RuntimeError('Unprocessed native log backlog exceeded32MiB')
                            while remaining:
                                data=state['file'].read(min(65536,remaining))
                                if not data:raise RuntimeError('Unexpected native log EOF')
                                state['position']+=len(data);remaining-=len(data)
                                state['buf']+=data
                                segments,state['buf']=module._split_log_segments(state['buf'])
                                for segment,term in segments:
                                    if self._marker and self._marker in segment:self._marker_sources.add(path)
                                    self._process_log_segment(-1,segment,term,state['throttle'])
                                if len(state['buf'])>1024*1024:raise RuntimeError('Unterminated native log exceeded1MiB')
                    except Exception as exc:self._fault(exc)

            def _watch(self):
                while not self._shutdown and not self._capture_fault:
                    self._pump();time.sleep(.02)

            def reset(self):
                self._pump()
                # The inherited reset touches only the separate private mirror.
                # Its drain sleep leaves the reader active and its stale filter
                # remains exactly the official implementation.
                super().reset()

            def get_broken_envs(self):self._pump();return super().get_broken_envs()
            def is_fatal(self):self._pump();return super().is_fatal()

            def verify_carb_sink(self,carb,seconds=10):
                self._marker=('MANIPISA_PHYSX_CAPTURE_READY_'+uuid.uuid4().hex).encode()
                carb.log_warn(self._marker.decode())
                until=time.monotonic()+seconds
                while time.monotonic()<until:
                    self._pump()
                    if self._capture_fault:raise RuntimeError(self._capture_fault)
                    if kit in self._marker_sources:
                        evidence.update(kit_verified=True,marker_sources=[str(p) for p in self._marker_sources]);save();return
                    time.sleep(.02)
                self._fault('Native Carb log did not deliver the startup marker')
                raise RuntimeError(self._capture_fault)

            def shutdown(self):
                if self._shutdown:return
                self._shutdown=True
                if self._reader and self._reader is not threading.current_thread():self._reader.join(timeout=2)
                with self._io_lock:
                    for state in self._inputs.values():
                        if state['file']:state['file'].close()
                    if self._mirror_fp:self._mirror_fp.close();self._mirror_fp=None
                # Keep the private mirror as evidence; never alter native inputs.

        module.PhysXWarningMonitor=FileMonitor;module._MONITOR=FileMonitor()
        module._manipisa_windows_evidence=evidence;save();return evidence
    except BaseException:
        sys.modules.pop(MODULE_NAME,None);raise


def install_kit_startup_check():
    """Check the native log after AppLauncher, before any task environment."""
    from isaaclab.app import AppLauncher
    original=AppLauncher.__init__
    def checked(self,*args,**kwargs):
        original(self,*args,**kwargs)
        import carb
        sys.modules[MODULE_NAME].get_monitor().verify_carb_sink(carb)
    AppLauncher.__init__=checked
