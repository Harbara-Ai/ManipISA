"""Loopback-only authenticated endpoint for the persistent robot cell host."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hmac
import json
import secrets
import threading

class ArmMcpServer:
    def __init__(self, toolkit, host='127.0.0.1', **unused):
        if host not in ('127.0.0.1', '127.0.0.2'): raise ValueError('tool service must bind loopback')
        self.toolkit = toolkit; self.token = secrets.token_urlsafe(32)
        owner = self
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args): pass
            def do_POST(self):
                if not hmac.compare_digest(self.headers.get('Authorization', ''), 'Bearer ' + owner.token):
                    self.send_error(403); return
                try:
                    size = int(self.headers.get('Content-Length', '0'))
                    if not 0 <= size <= 200000: raise ValueError('oversized tool request')
                    body = json.loads(self.rfile.read(size) or b'{}')
                    if self.path == '/spec':
                        result = {'tools': [dict(name=t['name'], description=t['description'], inputSchema=t['input_schema'])
                                            for t in owner.toolkit.get_tools_spec()]}
                    elif self.path == '/tool': result = owner.toolkit.execute_tool(body['name'], body.get('arguments', {})).mcp()
                    else: self.send_error(404); return
                    data = json.dumps(result).encode()
                    self.send_response(200); self.send_header('Content-Type', 'application/json')
                    self.send_header('Content-Length', str(len(data))); self.end_headers(); self.wfile.write(data)
                except Exception as exc:
                    data = json.dumps({'isError': True, 'content': [{'type': 'text', 'text': str(exc)}]}).encode()
                    self.send_response(400); self.send_header('Content-Length', str(len(data))); self.end_headers(); self.wfile.write(data)
        self.server = ThreadingHTTPServer((host, 0), Handler); self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
    def start(self):
        self.thread.start()
        return f'http://{self.server.server_address[0]}:{self.server.server_address[1]}'
    def stop(self):
        if self.thread.is_alive(): self.server.shutdown(); self.thread.join(timeout=2)
        self.server.server_close()
