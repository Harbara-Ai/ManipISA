"""Standard JSON-RPC stdio MCP transport; forwards only python and finish."""
import argparse
import json
import sys
import urllib.request

def dispatch(request, invoke):
    method = request.get('method')
    if method == 'initialize':
        return dict(protocolVersion=request.get('params', {}).get('protocolVersion', '2024-11-05'),
                    capabilities={'tools': {}}, serverInfo={'name': 'manipisa', 'version': '1.0'})
    if method == 'ping': return {}
    if method == 'tools/list': return invoke('/spec', {})
    if method == 'tools/call': return invoke('/tool', request['params'])
    raise ValueError('unsupported MCP method')

def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--endpoint', required=True); parser.add_argument('--token', required=True)
    args = parser.parse_args()
    def invoke(path, body):
        request = urllib.request.Request(args.endpoint + path, data=json.dumps(body).encode(),
                  headers={'Content-Type': 'application/json', 'Authorization': 'Bearer ' + args.token})
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(request, timeout=600) as response: return json.load(response)
    for line in sys.stdin:
        request = None
        try:
            request = json.loads(line)
            if 'id' not in request: continue
            answer = dict(jsonrpc='2.0', id=request['id'], result=dispatch(request, invoke))
        except Exception as exc:
            answer = dict(jsonrpc='2.0', id=request.get('id') if isinstance(request, dict) else None,
                          error={'code': -32603, 'message': str(exc)})
        print(json.dumps(answer), flush=True)

if __name__ == '__main__': main()
