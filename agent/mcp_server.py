#!/usr/bin/env python3
"""MCP stdio server exposing the agent tools on one work dir (input.png + program.svg).

  python -m agent.mcp_server --arm attribution --workdir DIR [--log calls.jsonl]

baseline arm: render, compare, pixel_diff. attribution arm adds findings, who_draws and fit,
and appends the findings report to compare and pixel_diff."""
import sys
import os
import io
import json
import time
import base64
import argparse
import traceback
import warnings

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ.setdefault('FONTCONFIG_FILE', os.path.join(ROOT, 'assets', 'fonts_score.conf'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
warnings.filterwarnings('ignore')

PATH = {'path': {'type': 'string', 'description': 'SVG file in the work dir (default program.svg)'}}
GENERIC = [
    {'name': 'render', 'description': 'Render an SVG file exactly as the scorer does (root viewBox forced to the input size) and return the PNG (also saved as render.png).',
     'inputSchema': {'type': 'object', 'properties': PATH}},
    {'name': 'compare', 'description': 'Side-by-side image: input.png (left) | render of the SVG (right). Also saved as compare.png.',
     'inputSchema': {'type': 'object', 'properties': PATH}},
    {'name': 'pixel_diff', 'description': 'Pixel difference between the render of the SVG and input.png: global L1 and LPIPS, a heatmap image (red = differs) and the largest difference boxes in pixel coordinates.',
     'inputSchema': {'type': 'object', 'properties': PATH}},
]
ATTRIBUTION = [
    {'name': 'findings', 'description': 'Attribution tool: per-element problems of the CURRENT program.svg measured against input.png, each with the code line and a concrete instruction (numbers are measured estimates). Verified edits come with their measured dLPIPS. Takes 10-60 s.',
     'inputSchema': {'type': 'object', 'properties': {}}},
    {'name': 'who_draws', 'description': 'Which element and code line draws pixel (x, y) of the render (and elements within 3 px), the CSS rule / attribute site that decides its colour and stroke, and the input region at that point.',
     'inputSchema': {'type': 'object', 'properties': {'x': {'type': 'number'}, 'y': {'type': 'number'}}, 'required': ['x', 'y']}},
    {'name': 'fit', 'description': 'Measure one element against input.png: best-fit position/size as native attribute values, fill / stroke colour and stroke width in the input, and where those values are set in the code. Give the element by its source line (or element id like "e12").',
     'inputSchema': {'type': 'object', 'properties': {'line': {'type': 'integer'}, 'element': {'type': 'string'}}}},
]
FINDINGS_HEADER = '\n\nAttribution findings for this program (same as the findings tool):\n'


def tool_list(arm):
    assert arm in ('baseline', 'attribution'), arm
    return GENERIC + (ATTRIBUTION if arm == 'attribution' else [])


def img_block(fn, max_w=1600):
    from PIL import Image
    im = Image.open(fn).convert('RGB')
    if im.width > max_w:
        im = im.resize((max_w, round(im.height * max_w / im.width)), Image.LANCZOS)
    b = io.BytesIO()
    im.save(b, 'PNG')
    return {'type': 'image', 'data': base64.b64encode(b.getvalue()).decode(), 'mimeType': 'image/png'}


class Server:
    def __init__(self, arm, workdir, log=None):
        self.arm, self.wd, self.log_path = arm, os.path.abspath(workdir), log
        self.tools = tool_list(arm)
        self._s = None

    @property
    def session(self):
        if self._s is None:
            from agent.tools.session import Session
            self._s = Session(self.wd)
        return self._s

    def call(self, name, a):
        """Returns (MCP content blocks, is_error)."""
        s = self.session
        p = a.get('path') or 'program.svg'
        if os.path.isabs(p) or '..' in p:
            return [{'type': 'text', 'text': 'path must be a file name inside the work dir'}], True
        if name in ('render', 'compare', 'pixel_diff'):
            txt, fn = getattr(s, name)(p)
            if name in ('compare', 'pixel_diff') and self.arm == 'attribution' and fn:
                txt += FINDINGS_HEADER + s.findings(p)
            out = [{'type': 'text', 'text': txt}]
            if fn:
                out.append(img_block(fn))
            return out, fn is None
        if name == 'findings':
            return [{'type': 'text', 'text': s.findings(p)}], False
        if name == 'who_draws':
            return [{'type': 'text', 'text': s.who_draws(a['x'], a['y'], p)}], False
        if name == 'fit':
            return [{'type': 'text', 'text': s.fit(a.get('element'), a.get('line'), p)}], False
        return [{'type': 'text', 'text': 'unknown tool %s' % name}], True

    def handle(self, m):
        mid, meth = m.get('id'), m.get('method')
        if meth == 'initialize':
            pv = (m.get('params') or {}).get('protocolVersion', '2025-06-18')
            return {'jsonrpc': '2.0', 'id': mid, 'result': {'protocolVersion': pv, 'capabilities': {'tools': {'listChanged': False}},
                                                            'serverInfo': {'name': 'render-attribution', 'version': '1.0'}}}
        if meth == 'tools/list':
            return {'jsonrpc': '2.0', 'id': mid, 'result': {'tools': self.tools}}
        if meth == 'tools/call':
            pr = m.get('params') or {}
            nm, a = pr.get('name'), pr.get('arguments') or {}
            t0 = time.time()
            if nm not in {t['name'] for t in self.tools}:
                out, err = [{'type': 'text', 'text': 'unknown tool %s' % nm}], True
            else:
                try:
                    out, err = self.call(nm, a)
                except Exception:
                    out, err = [{'type': 'text', 'text': 'tool error: ' + traceback.format_exc()[-800:]}], True
            if self.log_path:
                with open(self.log_path, 'a') as f:
                    f.write(json.dumps({'t': time.time(), 'tool': nm, 'args': a, 'seconds': round(time.time() - t0, 2), 'error': err,
                                        'text': '\n'.join(o['text'] for o in out if o['type'] == 'text')[:4000]}) + '\n')
            return {'jsonrpc': '2.0', 'id': mid, 'result': {'content': out, 'isError': bool(err)}}
        if meth == 'ping':
            return {'jsonrpc': '2.0', 'id': mid, 'result': {}}
        if mid is not None and meth is not None:
            empty = {'resources/list': 'resources', 'prompts/list': 'prompts', 'resources/templates/list': 'resourceTemplates'}
            if meth in empty:
                return {'jsonrpc': '2.0', 'id': mid, 'result': {empty[meth]: []}}
            return {'jsonrpc': '2.0', 'id': mid, 'error': {'code': -32601, 'message': 'method not found: %s' % meth}}
        return None                              # notifications


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--arm', default='attribution', choices=['baseline', 'attribution'])
    ap.add_argument('--workdir', required=True)
    ap.add_argument('--log', default=None, help='append one JSON line per tool call')
    args = ap.parse_args()
    srv = Server(args.arm, args.workdir, args.log)
    real_stdout = sys.stdout
    sys.stdout = sys.stderr                      # nothing but JSON-RPC may go to stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            m = json.loads(line)
        except Exception:
            continue
        r = srv.handle(m)
        if r is not None:
            real_stdout.write(json.dumps(r) + '\n')
            real_stdout.flush()


if __name__ == '__main__':
    main()
