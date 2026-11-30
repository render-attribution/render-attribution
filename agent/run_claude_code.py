#!/usr/bin/env python3
"""Run Claude Code non-interactively on one figure with turn budget K, with or without the attribution tools.

  python agent/run_claude_code.py --image input.png --draft draft.svg --out OUT --arm attribution --max-turns 4

Each run gets a fresh HOME, config and work dir (input.png + program.svg). With --sandbox the CLI runs in a Landlock jail.
Environment: ANTHROPIC_BASE_URL, ANTHROPIC_API_KEY, AGENT_MODEL, optional CLAUDE_BIN. final.svg in OUT is what is scored."""
import os
import sys
import json
import time
import shutil
import argparse
import tempfile
import threading
import subprocess
from urllib.parse import urlparse

D = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(D)


def prompt(arm, W, H, K):
    task = open(os.path.join(D, 'prompts', 'task.txt')).read()
    extra = ''
    if arm == 'attribution':
        extra = ' ' + open(os.path.join(D, 'prompts', 'attribution_tools.txt')).read().rstrip('\n')
    return task.format(W=W, H=H, K=K, EXTRA=extra)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--image', required=True, help='reference raster (PNG)')
    ap.add_argument('--draft', required=True, help='starting SVG program')
    ap.add_argument('--out', required=True)
    ap.add_argument('--arm', required=True, choices=['baseline', 'attribution'])
    ap.add_argument('--max-turns', type=int, required=True, help='turn budget K (paper: 2, 4, 8, 16)')
    ap.add_argument('--wall', type=int, default=1800, help='wall-clock limit in seconds')
    ap.add_argument('--max-out', type=int, default=16000, help='max output tokens per model call')
    ap.add_argument('--disable-prompt-caching', action='store_true', help='(used for the local open-model runs)')
    ap.add_argument('--sandbox', action='store_true', help='run the CLI inside a Landlock jail (agent/sandbox.py)')
    ap.add_argument('--tmp-root', default=None, help='where the per-run work dir is created (default: system temp)')
    a = ap.parse_args()

    model = os.environ.get('AGENT_MODEL')
    base = os.environ.get('ANTHROPIC_BASE_URL')
    if not model or not base:
        sys.exit('set ANTHROPIC_BASE_URL, ANTHROPIC_API_KEY and AGENT_MODEL')
    claude = shutil.which(os.environ.get('CLAUDE_BIN', 'claude'))
    if not claude:
        sys.exit('Claude Code CLI not found (set CLAUDE_BIN)')
    claude = os.path.realpath(claude)

    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    # neutral run dir, the agent sees neither the arm nor the figure id
    jr = tempfile.mkdtemp(prefix='run-', dir=a.tmp_root)
    wd, home, cfg, tmp = [os.path.join(jr, x) for x in ('work', 'home', 'config', 'tmp')]
    for x in (wd, home, cfg, tmp, os.path.join(home, '.cache')):
        os.makedirs(x)
    from PIL import Image
    W, H = Image.open(a.image).size
    shutil.copy(a.image, os.path.join(wd, 'input.png'))
    shutil.copy(a.draft, os.path.join(wd, 'program.svg'))
    task = prompt(a.arm, W, H, a.max_turns)
    open(os.path.join(out, 'TASK.txt'), 'w').write(task)

    # MCP server runs outside the sandbox, reached over one TCP connection
    pf = os.path.join(out, 'mcp_port')
    if os.path.exists(pf):
        os.remove(pf)
    menv = dict(os.environ, OMP_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='',
                PYTHONPATH=ROOT + os.pathsep + os.environ.get('PYTHONPATH', ''))
    menv.setdefault('FONTCONFIG_FILE', os.path.join(ROOT, 'assets', 'fonts_score.conf'))
    mcp_cmd = [sys.executable, '-m', 'agent.mcp_server', '--arm', a.arm, '--workdir', wd,
               '--log', os.path.join(out, 'mcp_log.jsonl')]
    mp = subprocess.Popen([sys.executable, os.path.join(D, 'mcp_bridge.py'), 'serve', pf, '--'] + mcp_cmd,
                          env=menv, cwd=ROOT, start_new_session=True)
    for _ in range(100):
        if os.path.exists(pf):
            break
        time.sleep(0.1)
    mport = int(open(pf).read())
    shutil.copy(os.path.join(D, 'mcp_bridge.py'), os.path.join(jr, 'mcp_bridge.py'))
    mcp = {'mcpServers': {'svg': {'type': 'stdio', 'command': sys.executable,
                                  'args': [os.path.join(jr, 'mcp_bridge.py'), 'connect', str(mport)]}}}
    json.dump(mcp, open(os.path.join(jr, 'mcp.json'), 'w'), indent=1)

    pybin = os.path.dirname(sys.executable)
    env = {'PATH': pybin + ':/usr/bin:/bin', 'HOME': home, 'CLAUDE_CONFIG_DIR': cfg, 'TMPDIR': tmp, 'TMP': tmp,
           'TEMP': tmp, 'CLAUDE_CODE_TMPDIR': tmp, 'XDG_CACHE_HOME': os.path.join(home, '.cache'), 'TERM': 'dumb',
           'LANG': 'C.UTF-8', 'SHELL': '/bin/bash', 'TORCH_HOME': os.path.join(home, '.cache', 'torch'),
           'ANTHROPIC_BASE_URL': base, 'ANTHROPIC_API_KEY': os.environ.get('ANTHROPIC_API_KEY', 'none'),
           'ANTHROPIC_MODEL': model, 'ANTHROPIC_SMALL_FAST_MODEL': model, 'ANTHROPIC_DEFAULT_HAIKU_MODEL': model,
           'ANTHROPIC_DEFAULT_SONNET_MODEL': model, 'ANTHROPIC_DEFAULT_OPUS_MODEL': model, 'ANTHROPIC_DEFAULT_FABLE_MODEL': model,
           'CLAUDE_CODE_SUBAGENT_MODEL': model,
           'CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC': '1', 'DISABLE_TELEMETRY': '1', 'DISABLE_ERROR_REPORTING': '1',
           'DISABLE_AUTOUPDATER': '1', 'DISABLE_BUG_COMMAND': '1', 'CLAUDE_CODE_DISABLE_FEEDBACK_SURVEY': '1',
           'CLAUDE_CODE_MAX_OUTPUT_TOKENS': str(a.max_out), 'MAX_THINKING_TOKENS': '0',
           'MCP_TIMEOUT': '60000', 'MCP_TOOL_TIMEOUT': '300000', 'ENABLE_TOOL_SEARCH': 'false',
           'BASH_DEFAULT_TIMEOUT_MS': '300000', 'OMP_NUM_THREADS': '2', 'CUDA_VISIBLE_DEVICES': ''}
    if a.disable_prompt_caching:
        env['DISABLE_PROMPT_CACHING'] = '1'
    u = urlparse(base)
    local = u.hostname in ('127.0.0.1', 'localhost')
    if local:                  # no web access for local endpoints
        env.update(HTTPS_PROXY='http://127.0.0.1:9', HTTP_PROXY='http://127.0.0.1:9', NO_PROXY='127.0.0.1,localhost')
    # link the LPIPS weights so the agent's own python can find them
    hub = os.path.join(os.environ.get('TORCH_HOME', os.path.expanduser('~/.cache/torch')), 'hub', 'checkpoints')
    os.makedirs(os.path.join(home, '.cache', 'torch', 'hub'))
    if os.path.isdir(hub):
        os.symlink(hub, os.path.join(home, '.cache', 'torch', 'hub', 'checkpoints'))

    cmd = [claude, '-p', task, '--bare', '--model', model, '--max-turns', str(a.max_turns),
           '--output-format', 'stream-json', '--verbose', '--disallowedTools', 'WebFetch', 'WebSearch',
           '--strict-mcp-config', '--mcp-config', os.path.join(jr, 'mcp.json'),
           '--dangerously-skip-permissions', '--no-session-persistence', '--setting-sources', '', '--disable-slash-commands']
    if a.sandbox:
        ro = ['/usr', '/bin', '/sbin', '/lib', '/lib64', '/etc', '/proc', '/sys', sys.prefix, sys.base_prefix,
              os.path.dirname(claude)] + ([hub] if os.path.isdir(hub) else [])
        port = u.port or (443 if u.scheme == 'https' else 80)
        cmd = [sys.executable, os.path.join(D, 'sandbox.py')] + sum([['--ro', p] for p in ro], []) + \
              ['--rw', jr, '--rw', '/dev', '--port', str(port), '--port', str(mport), '--'] + cmd

    state = {'tok_in': 0, 'tok_out': 0, 'n_api': 0, 'timed_out': False}
    tools, models, result = {}, set(), None
    t0 = time.time()
    with open(os.path.join(out, 'stream.jsonl'), 'w') as so, open(os.path.join(out, 'stderr.txt'), 'w') as se:
        p = subprocess.Popen(cmd, cwd=wd, env=env, stdout=subprocess.PIPE, stderr=se, stdin=subprocess.DEVNULL,
                             start_new_session=True, text=True)
        killer = threading.Timer(a.wall, lambda: (state.update(timed_out=True), os.killpg(p.pid, 9)))
        killer.start()
        seen = set()
        for line in p.stdout:
            so.write(json.dumps({'_t': round(time.time() - t0, 2)}) + '\t' + line)
            so.flush()
            try:
                ev = json.loads(line)
            except Exception:
                continue
            if ev.get('type') == 'assistant':
                m = ev.get('message') or {}
                models.add(m.get('model'))
                if m.get('id') not in seen:              # one model call can span several events
                    seen.add(m.get('id'))
                    state['n_api'] += 1
                    us = m.get('usage') or {}
                    state['tok_in'] += us.get('input_tokens', 0) + us.get('cache_read_input_tokens', 0) + us.get('cache_creation_input_tokens', 0)
                    state['tok_out'] += us.get('output_tokens', 0)
                for b in m.get('content') or []:
                    if b.get('type') == 'tool_use':
                        tools[b['name']] = tools.get(b['name'], 0) + 1
            elif ev.get('type') == 'result':
                result = ev
        p.wait()
        killer.cancel()
    wall = time.time() - t0
    try:
        os.killpg(mp.pid, 15)
    except ProcessLookupError:
        pass
    shutil.copy(os.path.join(wd, 'program.svg'), os.path.join(out, 'final.svg'))
    r = result or {}
    rj = {'arm': a.arm, 'max_turns': a.max_turns, 'wall_s': round(wall, 1), 'timed_out': state['timed_out'],
          'n_api': state['n_api'], 'tok_in': state['tok_in'], 'tok_out': state['tok_out'], 'tool_calls': tools,
          'models_seen': sorted(x for x in models if x), 'is_error': r.get('is_error'), 'num_turns': r.get('num_turns'),
          'subtype': r.get('subtype'), 'result_usage': r.get('usage')}
    json.dump(rj, open(os.path.join(out, 'run.json'), 'w'), indent=1)
    shutil.rmtree(jr, ignore_errors=True)
    print(json.dumps(rj))


if __name__ == '__main__':
    main()
