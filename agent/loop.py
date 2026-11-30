#!/usr/bin/env python3
"""Minimal standalone agent loop over the MCP tools, for endpoints without Claude Code.

  python agent/loop.py --image input.png --draft draft.svg --out OUT --arm attribution --max-turns 8

Same MCP server and task prompt as run_claude_code.py, with read_file / write_file / edit_file as file tools.
Endpoint: OPENAI_BASE_URL or ANTHROPIC_BASE_URL (+ API key), model id in AGENT_MODEL."""
import os
import re
import sys
import json
import time
import shutil
import argparse
import tempfile
import subprocess
import urllib.request

D = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(D)
sys.path.insert(0, ROOT)
from agent.run_claude_code import prompt          # noqa: E402

FILE_TOOLS = [
    {'name': 'read_file', 'description': 'Read a text file in the work dir (with line numbers).',
     'inputSchema': {'type': 'object', 'properties': {'path': {'type': 'string'}}, 'required': ['path']}},
    {'name': 'write_file', 'description': 'Write (overwrite) a text file in the work dir.',
     'inputSchema': {'type': 'object', 'properties': {'path': {'type': 'string'}, 'content': {'type': 'string'}},
                     'required': ['path', 'content']}},
    {'name': 'edit_file', 'description': 'Replace the exact text old_str (must occur exactly once) by new_str in a file of the work dir.',
     'inputSchema': {'type': 'object', 'properties': {'path': {'type': 'string'}, 'old_str': {'type': 'string'},
                                                      'new_str': {'type': 'string'}}, 'required': ['path', 'old_str', 'new_str']}},
]
TOOLS_LINE = re.compile(r'Tools: all Claude Code tools.*?comparison scripts\. ', re.S)


class MCP:
    """stdio client of agent/mcp_server.py."""

    def __init__(self, arm, wd, log):
        env = dict(os.environ, PYTHONPATH=ROOT + os.pathsep + os.environ.get('PYTHONPATH', ''))
        self.p = subprocess.Popen([sys.executable, '-m', 'agent.mcp_server', '--arm', arm, '--workdir', wd, '--log', log],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env, cwd=ROOT)
        self.n = 0
        self.rpc('initialize', {'protocolVersion': '2025-06-18', 'capabilities': {}, 'clientInfo': {'name': 'loop', 'version': '1'}})
        self.tools = self.rpc('tools/list', {})['tools']

    def rpc(self, method, params):
        self.n += 1
        self.p.stdin.write(json.dumps({'jsonrpc': '2.0', 'id': self.n, 'method': method, 'params': params}) + '\n')
        self.p.stdin.flush()
        while True:
            m = json.loads(self.p.stdout.readline())
            if m.get('id') == self.n:
                return m['result']

    def call(self, name, args):
        return self.rpc('tools/call', {'name': name, 'arguments': args})['content']

    def close(self):
        self.p.stdin.close()
        self.p.wait(timeout=30)


def file_tool(wd, name, a):
    p = a.get('path', '')
    if os.path.isabs(p) or '..' in p:
        return 'path must be a file name inside the work dir'
    fn = os.path.join(wd, p)
    if name == 'read_file':
        if not os.path.exists(fn):
            return 'no such file'
        return '\n'.join('%5d\t%s' % (i + 1, l) for i, l in enumerate(open(fn, encoding='utf-8', errors='replace').read().split('\n')))
    if name == 'write_file':
        open(fn, 'w', encoding='utf-8').write(a.get('content', ''))
        return 'wrote %s' % p
    s = open(fn, encoding='utf-8', errors='replace').read()
    c = s.count(a.get('old_str', '')) if a.get('old_str') else 0
    if c != 1:
        return 'old_str occurs %d times (must be exactly once); nothing changed' % c
    open(fn, 'w', encoding='utf-8').write(s.replace(a['old_str'], a.get('new_str', '')))
    return 'edited %s' % p


def post(url, body, headers):
    req = urllib.request.Request(url, json.dumps(body).encode(), dict(headers, **{'content-type': 'application/json'}))
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


class OpenAIChat:
    def __init__(self, base, key, model, tools, max_out):
        self.url = base.rstrip('/') + '/chat/completions'
        self.h = {'authorization': 'Bearer ' + (key or 'none')}
        self.model, self.max_out = model, max_out
        self.tools = [{'type': 'function', 'function': {'name': t['name'], 'description': t['description'],
                                                        'parameters': t['inputSchema']}} for t in tools]
        self.msgs = []

    def start(self, task):
        self.msgs = [{'role': 'user', 'content': task}]

    def step(self):
        """Returns (text, [(call id, name, args)], (tokens in, tokens out))."""
        r = post(self.url, {'model': self.model, 'messages': self.msgs, 'tools': self.tools, 'max_tokens': self.max_out}, self.h)
        m = r['choices'][0]['message']
        self.msgs.append({k: v for k, v in m.items() if k in ('role', 'content', 'tool_calls')})
        calls = [(c['id'], c['function']['name'], json.loads(c['function']['arguments'] or '{}')) for c in m.get('tool_calls') or []]
        u = r.get('usage') or {}
        return m.get('content') or '', calls, (u.get('prompt_tokens', 0), u.get('completion_tokens', 0))

    def results(self, res):
        imgs = []
        for cid, text, pngs in res:
            self.msgs.append({'role': 'tool', 'tool_call_id': cid, 'content': text})
            imgs += pngs
        if imgs:
            self.msgs.append({'role': 'user', 'content': [{'type': 'text', 'text': 'Images returned by the tools above:'}] +
                              [{'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + b}} for b in imgs]})


class AnthropicMessages:
    def __init__(self, base, key, model, tools, max_out):
        self.url = base.rstrip('/') + '/v1/messages'
        self.h = {'x-api-key': key or 'none', 'anthropic-version': '2023-06-01'}
        self.model, self.max_out = model, max_out
        self.tools = [{'name': t['name'], 'description': t['description'], 'input_schema': t['inputSchema']} for t in tools]
        self.msgs = []

    def start(self, task):
        self.msgs = [{'role': 'user', 'content': task}]

    def step(self):
        r = post(self.url, {'model': self.model, 'messages': self.msgs, 'tools': self.tools, 'max_tokens': self.max_out}, self.h)
        self.msgs.append({'role': 'assistant', 'content': r['content']})
        text = ''.join(b.get('text', '') for b in r['content'] if b['type'] == 'text')
        calls = [(b['id'], b['name'], b.get('input') or {}) for b in r['content'] if b['type'] == 'tool_use']
        u = r.get('usage') or {}
        return text, calls, (u.get('input_tokens', 0), u.get('output_tokens', 0))

    def results(self, res):
        self.msgs.append({'role': 'user', 'content': [
            {'type': 'tool_result', 'tool_use_id': cid, 'content': [{'type': 'text', 'text': text}] +
             [{'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/png', 'data': b}} for b in pngs]}
            for cid, text, pngs in res]})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--image', required=True)
    ap.add_argument('--draft', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--arm', required=True, choices=['baseline', 'attribution'])
    ap.add_argument('--max-turns', type=int, required=True)
    ap.add_argument('--max-out', type=int, default=16000)
    a = ap.parse_args()
    model = os.environ.get('AGENT_MODEL')
    if not model:
        sys.exit('set AGENT_MODEL and OPENAI_BASE_URL or ANTHROPIC_BASE_URL')
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    wd = tempfile.mkdtemp(prefix='run-')
    from PIL import Image
    W, H = Image.open(a.image).size
    shutil.copy(a.image, os.path.join(wd, 'input.png'))
    shutil.copy(a.draft, os.path.join(wd, 'program.svg'))
    task = TOOLS_LINE.sub('Tools: read_file, write_file and edit_file on the files in the current directory. ',
                          prompt(a.arm, W, H, a.max_turns)).replace('yourself with Edit.', 'yourself with edit_file.')
    open(os.path.join(out, 'TASK.txt'), 'w').write(task)

    mcp = MCP(a.arm, wd, os.path.join(out, 'mcp_log.jsonl'))
    tools = FILE_TOOLS + mcp.tools
    if os.environ.get('OPENAI_BASE_URL'):
        llm = OpenAIChat(os.environ['OPENAI_BASE_URL'], os.environ.get('OPENAI_API_KEY'), model, tools, a.max_out)
    elif os.environ.get('ANTHROPIC_BASE_URL'):
        llm = AnthropicMessages(os.environ['ANTHROPIC_BASE_URL'], os.environ.get('ANTHROPIC_API_KEY'), model, tools, a.max_out)
    else:
        sys.exit('set OPENAI_BASE_URL or ANTHROPIC_BASE_URL')
    llm.start(task)
    t0, tok_in, tok_out, counts, turns = time.time(), 0, 0, {}, 0
    with open(os.path.join(out, 'transcript.jsonl'), 'w') as tr:
        for turns in range(1, a.max_turns + 1):
            text, calls, (ti, to) = llm.step()
            tok_in += ti
            tok_out += to
            tr.write(json.dumps({'turn': turns, 'text': text, 'calls': [[n, x] for _i, n, x in calls]}) + '\n')
            if not calls:
                break
            res = []
            for cid, name, args in calls:
                counts[name] = counts.get(name, 0) + 1
                if name in ('read_file', 'write_file', 'edit_file'):
                    res.append((cid, file_tool(wd, name, args), []))
                else:
                    blocks = mcp.call(name, args)
                    res.append((cid, '\n'.join(b['text'] for b in blocks if b['type'] == 'text'),
                                [b['data'] for b in blocks if b['type'] == 'image']))
            llm.results(res)
    mcp.close()
    shutil.copy(os.path.join(wd, 'program.svg'), os.path.join(out, 'final.svg'))
    shutil.rmtree(wd, ignore_errors=True)
    rj = {'arm': a.arm, 'max_turns': a.max_turns, 'turns': turns, 'tok_in': tok_in, 'tok_out': tok_out,
          'tool_calls': counts, 'wall_s': round(time.time() - t0, 1)}
    json.dump(rj, open(os.path.join(out, 'run.json'), 'w'), indent=1)
    print(json.dumps(rj))


if __name__ == '__main__':
    main()
