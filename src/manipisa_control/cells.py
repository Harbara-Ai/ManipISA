"""Persistent Python worker with RPC-only access to the public robot facade.

The subprocess can be terminated on timeout. Syntax checks are defense in depth,
not an OS security boundary; run untrusted planners in a restricted container.
"""
import ast
import base64
import builtins
import contextlib
from dataclasses import dataclass, field
import io
import json
import math
import multiprocessing
from pathlib import Path
import threading
import time
import numpy as np
from .native import plain, png

PUBLIC_METHODS = frozenset({'state', 'pose_points', 'move_points', 'move_to', 'move_pose',
    'home', 'gripper', 'move_base', 'camera_meta', 'pixel_to_plane', 'project_point',
    'segment', 'locate', 'image', 'show'})
_FORBIDDEN = {'eval', 'exec', 'compile', 'open', 'input', 'globals', 'locals', 'vars',
              'getattr', 'setattr', 'delattr', 'type', 'object', 'super', 'breakpoint',
              'load', 'save', 'savez', 'savez_compressed', 'loadtxt', 'savetxt',
              'fromfile', 'tofile', 'ctypes', 'ctypeslib', 'memmap', 'f2py'}

def _audit(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and (node.attr.startswith('_') or node.attr in _FORBIDDEN):
            raise ValueError('private or file/process access is unavailable in robot cells')
        if isinstance(node, ast.Name) and (node.id.startswith('_') or node.id in _FORBIDDEN):
            raise ValueError('name is outside the robot cell API: ' + node.id)
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [n.name for n in node.names] if isinstance(node, ast.Import) else [node.module]
            if any(n not in ('numpy', 'math') for n in names): raise ValueError('only numpy and math may be imported')

class _Output(io.StringIO):
    def write(self, text):
        room = max(0, 12000 - self.tell())
        super().write(text[:room])
        return len(text)

def _worker(connection):
    class RemoteRobot:
        def __getattr__(self, name):
            if name not in PUBLIC_METHODS: raise AttributeError(name)
            def call(*args, **kwargs):
                connection.send(('call', name, args, kwargs))
                ok, value = connection.recv()
                if not ok: raise RuntimeError(value)
                return value
            return call
    permitted = {name: getattr(builtins, name) for name in (
        'abs', 'all', 'any', 'bool', 'dict', 'enumerate', 'filter', 'float', 'int', 'isinstance',
        'len', 'list', 'map', 'max', 'min', 'next', 'print', 'range', 'repr', 'reversed',
        'round', 'set', 'slice', 'sorted', 'str', 'sum', 'tuple', 'zip', 'Exception',
        'ValueError', 'RuntimeError', 'AssertionError')}
    def importer(name, *args, **kwargs):
        if name not in ('numpy', 'math'): raise ImportError('module unavailable')
        return np if name == 'numpy' else math
    permitted['__import__'] = importer
    displayed = []
    namespace = dict(__builtins__=permitted, __name__='robot_cell', robo=RemoteRobot(),
                     np=np, numpy=np, math=math, display=lambda image: displayed.append(image))
    namespace['log'] = print
    while True:
        try: source, index = connection.recv()
        except EOFError: return
        stdout = _Output(); stderr = _Output(); result = {'cell': index}; displayed.clear()
        try:
            tree = ast.parse(source, filename=f'<robot-cell-{index}>'); _audit(tree)
            tail = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                exec(compile(tree, f'<robot-cell-{index}>', 'exec'), namespace)
                if tail:
                    value = eval(compile(ast.Expression(tail.value), f'<robot-cell-{index}>', 'eval'), namespace)
                    if value is not None: result['value'] = repr(value)[:8000]
        except BaseException as exc:
            result['error'] = f'{type(exc).__name__}: {exc}'[:8000]
        result.update(stdout=stdout.getvalue(), stderr=stderr.getvalue())
        images = []
        for value in displayed[:8]:
            try: images.append(png(value))
            except Exception as exc: result.setdefault('display_errors', []).append(str(exc))
        connection.send(('done', result, images))

@dataclass
class ToolResult:
    result: dict
    images: list = field(default_factory=list)
    @property
    def content_blocks(self):
        blocks = [dict(type='text', text=json.dumps(plain(self.result), ensure_ascii=False))]
        blocks.extend(dict(type='image', source=dict(type='base64', media_type='image/png',
                      data=base64.b64encode(data).decode())) for data in self.images)
        return blocks
    def mcp(self):
        blocks = []
        for block in self.content_blocks:
            if block['type'] == 'image': blocks.append(dict(type='image', mimeType='image/png', data=block['source']['data']))
            else: blocks.append(block)
        return dict(content=blocks, isError=bool(self.result.get('error')))

class CellHost:
    def __init__(self, robo, *, workspace, images='on-motion', feedback='rich',
                 max_turns=None, program_timeout_s=60., arm='cells', **unused):
        if arm != 'cells': raise ValueError('this host supports persistent Python cells')
        if images not in ('on-motion', 'on-demand', 'none'): raise ValueError('invalid image policy')
        self.robo = robo; self.workspace = Path(workspace); self.workspace.mkdir(parents=True, exist_ok=True)
        self.images = images; self.feedback = feedback; self.max_turns = max_turns
        self.timeout = float(program_timeout_s); self.finish = None; self.turns = []
        self.turn_budget_exhausted = False; self.sandbox_flags = []; self._index = 0
        self._lock = threading.RLock(); self._cancelled = threading.Event()
        context = multiprocessing.get_context('spawn')
        self._pipe, child = context.Pipe()
        self._process = context.Process(target=_worker, args=(child,), daemon=True)
        self._process.start(); child.close()
    def get_tools_spec(self):
        return [dict(name='python', description='Execute one persistent Python cell. Use the documented robo API; at most one physical primitive per cell.',
                     input_schema=dict(type='object', properties={'code': {'type': 'string'}}, required=['code'], additionalProperties=False)),
                dict(name='finish', description='End planning and let the benchmark judge the scene. Your status is not an evaluator verdict.',
                     input_schema=dict(type='object', properties={'status': {'type': 'string', 'enum': ['success', 'failure', 'stuck']},
                         'summary': {'type': 'string'}}, required=['status', 'summary'], additionalProperties=False))]
    def cancel(self):
        self._cancelled.set(); self.robo._backend.cancel()
    def close(self):
        self._cancelled.set()
        if self._process.is_alive(): self._process.terminate()
        self._process.join(timeout=2); self._pipe.close()
    def execute_tool(self, name, arguments):
        with self._lock:
            if self.finish is not None: return ToolResult({'error': 'episode already finished'})
            if self._cancelled.is_set(): return ToolResult({'error': 'episode cancelled'})
            if name == 'finish':
                if arguments.get('status') not in ('success', 'failure', 'stuck') or not isinstance(arguments.get('summary'), str):
                    return ToolResult({'error': 'finish requires status and summary'})
                self.finish = dict(arguments); return ToolResult(dict(ok=True, **self.finish))
            if name != 'python' or set(arguments) != {'code'} or not isinstance(arguments['code'], str):
                return ToolResult({'error': 'python requires only a code string'})
            return self._python(arguments['code'])
    def _python(self, source):
        if self.max_turns is not None and self._index >= self.max_turns:
            self.turn_budget_exhausted = True; self.cancel()
            return ToolResult({'error': 'Python call budget exhausted'})
        if len(source) > 100000: return ToolResult({'error': 'cell exceeds 100000 characters'})
        if not self._process.is_alive(): return ToolResult({'error': 'Python worker is closed; episode cannot resume'})
        self._index += 1; self.robo._motion_used = False
        (self.workspace / f'cell-{self._index:04d}.py').write_text(source)
        before = len(self.robo._ledger); steps = self.robo._backend.env_steps()
        started = time.monotonic(); deadline = started + self.timeout; images = []
        self._pipe.send((source, self._index)); payload = {}
        while True:
            if self._cancelled.is_set() or time.monotonic() >= deadline:
                self.cancel(); self.close(); payload = {'error': 'Python cell cancelled or timed out'}; break
            if not self._process.is_alive(): payload = {'error': 'Python worker exited'}; break
            if not self._pipe.poll(.02): continue
            try: message = self._pipe.recv()
            except EOFError: payload = {'error': 'Python worker disconnected'}; break
            if message[0] == 'done':
                _, payload, images = message; break
            _, method, args, kwargs = message
            try:
                if method not in PUBLIC_METHODS: raise ValueError('method outside public robot API')
                result = getattr(self.robo, method)(*args, **kwargs)
                self._pipe.send((True, result))
            except Exception as exc: self._pipe.send((False, f'{type(exc).__name__}: {exc}'))
        calls = self.robo._ledger.records[before:]
        moved = any(call.stateful for call in calls)
        payload['moved'] = moved; payload['cell'] = self._index
        payload['primitive_calls'] = [dict(tool=c.tool, ok=c.ok, error=c.error, **plain(c.summary)) for c in calls]
        payload['env_steps'] = self.robo._backend.env_steps() - steps
        try: payload['state'] = plain(self.robo._summary_dict())
        except Exception as exc: payload['state_error'] = str(exc)
        requested = self.robo._take_show_requests()
        wanted = self.robo.ON_MOTION_IMAGES if self.images == 'on-motion' and moved else requested if self.images != 'none' else ()
        for name in dict.fromkeys(wanted):
            try: images.append(self.robo.artifact(name))
            except FileNotFoundError: continue
        row = dict(index=self._index, elapsed_s=time.monotonic() - started,
                   ok='error' not in payload, moved=moved, env_steps=payload['env_steps'])
        self.turns.append(row)
        with (self.workspace / 'turns.jsonl').open('a') as stream: stream.write(json.dumps(row) + '\n')
        return ToolResult(payload, images)
