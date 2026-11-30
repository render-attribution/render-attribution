"""CPU smoke tests.  python tests/test_smoke.py   (or pytest tests/)"""
import json
import os
import shutil
import sys
import types

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'examples'))
os.environ.setdefault('FONTCONFIG_FILE', os.path.join(ROOT, 'assets', 'fonts_score.conf'))

from ragrpo import credit, match, score            # noqa: E402
from ragrpo.trace import svg                        # noqa: E402

TOL = 1e-5


def test_units():
    # tolerant Dice falls with shift
    H = W = 512
    def line(y):
        m = np.zeros((H, W), bool); m[y, 156:356] = True; return m
    ts = score.tolerance_ladder((H, W))
    v = [score.tolerant_dice(line(256 + d), line(256), ts) for d in (0, 1, 3, 10, 25, 40, 70)]
    assert v[0] == 1.0 and all(a > b for a, b in zip(v, v[1:])), v
    # routing keeps the total |A|
    rolls = [{'starts': np.arange(0, 40, 4), 'lens': np.full(10, 4), 'spans': [(0, 12, [0]), (20, 28, [0, 1])]} for _ in range(4)]
    S = np.array([[.9, .2], [.5, .4], [.1, .9], [.3, .3]])
    A = np.array([1.0, 0.2, -0.4, -0.8])
    At, _ = credit.route(rolls, S, 0.5, A)
    assert abs(sum(np.abs(a).sum() for a in At) - 10 * np.abs(A).sum()) < 1e-9
    sc = At[0][9] / A[0]
    assert all(abs(At[i][9] - sc * A[i]) < 1e-12 for i in range(4))
    # structure credit
    ref_sets = credit.member_sets([(0, 1, {0, 1, 2}), (2, 3, {3, 4})])
    pairs = {k: k for k in range(5)}
    q = {nm: credit.structure_scores(ref_sets, od, pairs)[0] for nm, od in {
        'exact': [(10, 20, {0, 1, 2}), (30, 40, {3, 4})], 'overshared': [(10, 20, {0, 1, 2, 3, 4})], 'none': [], 'split': [(10, 20, {0, 1})]}.items()}
    assert q['exact'] == [1.0, 1.0] and q['none'] == [0.0, 0.0] and q['overshared'] == [0.6, 0.4] and abs(q['split'][0] - 2 / 3) < 1e-12
    # failure localisation
    st = np.arange(0, 100, 10)
    assert credit.failure_weights(st, 'length', None).tolist() == [0] * 5 + [1] * 5
    assert credit.failure_weights(st, 'stop', 41).tolist() == [0] * 4 + [1] * 6
    assert credit.failure_weights(st, 'stop', None).sum() == 10
    # shuffled attribution
    d = credit.derange({0: 0, 1: 1, 2: 2}, (7, 3, 'fig', 0))
    assert all(d[k] != k for k in d) and d == credit.derange({0: 0, 1: 1, 2: 2}, (7, 3, 'fig', 0))
    print('unit checks ok')


def test_trainer_path():
    """Trainer scoring and advantages on the toy group plus one broken program."""
    from train.domains import SvgDomain
    from train.grpo import DEFAULTS, assign_advantages, score_programs, token_advantages
    toy = os.path.join(ROOT, 'examples', 'toy')

    class SerialPool:
        def map(self, fn, it, chunksize=None):
            return [fn(x) for x in it]
    ref = open(os.path.join(toy, 'reference.svg')).read()
    os.makedirs(os.path.join(ROOT, 'examples', 'out'), exist_ok=True)
    png = os.path.join(ROOT, 'examples', 'out', 'reference_200x130.png')
    import cairosvg
    cairosvg.svg2png(bytestring=ref.encode(), write_to=png, output_width=200, output_height=130)
    progs = [open(os.path.join(toy, f'sample{i}.svg')).read().encode() for i in range(1, 9)]
    progs.append(progs[0][:300] + b' <rect x="1 y=2 />\n<g>')        # parse error
    BT = [bytes([i]) for i in range(256)]                              # byte-level tokens
    ctx = {'BT': BT, 'tok': types.SimpleNamespace(eos_token_id=None), 'SPECIAL': set(), 'step': 1}
    out = {}
    for cr in ('grpo', 'ragrpo'):
        cfg = dict(DEFAULTS, domain='svg', credit=cr)
        dom = SvgDomain(cfg)
        figs = dom.prepare([{'sid': 'toy', 'gt': os.path.join(toy, 'reference.svg'), 'img': png}], SerialPool())
        g = {'outs': [{'ids': list(p), 'finish': 'stop'} for p in progs]}
        ctx['credit'] = cr
        score_programs(dom, figs, [g], SerialPool(), ctx, score.Lpips('cpu'))
        A, st = assign_advantages(dom, figs[0], g['outs'], cfg, ctx)
        out[cr] = (A, [token_advantages(o, a, cfg) for o, a in zip(g['outs'], A)], g['outs'])
    A, toks, outs = out['ragrpo']
    assert [o['an']['ok'] for o in outs] == [True] * 8 + [False] and outs[8]['R'] == -0.2
    assert np.allclose(out['grpo'][0], A)
    assert toks[8][:300].max() == 0 and toks[8][-1] == A[8]       # failure localisation
    assert all(np.allclose(t, a) for t, a in zip(out['grpo'][1][:8], A[:8]))
    assert sum(np.abs(t).sum() for t in toks[:8]) - sum(abs(a) * len(t) for t, a in zip(toks[:8], A[:8])) < 1e-6
    print('trainer path ok: A_i =', np.round(A, 3))


def test_editcost():
    from ragrpo import editcost_svg
    assert editcost_svg._selftest()


def test_tikz_trace():
    tec = os.environ.get('TECTONIC', 'tectonic')
    if not shutil.which(tec) and not os.path.exists(tec):
        print('skip TikZ (no tectonic)'); return
    from ragrpo.trace import tikz
    code = ('\\documentclass[tikz,border=2pt]{standalone}\n\\begin{document}\n\\begin{tikzpicture}[box/.style={draw,fill=blue!20}]\n'
            '\\node[box] (a) at (0,0) {A};\n\\node[box] (b) at (2,0) {B};\n\\draw[->] (a) -- (b);\n\\end{tikzpicture}\n\\end{document}\n')
    an = tikz.analyse('```latex\n' + code + '```')
    assert an['ok'], an.get('why')
    els = tikz.elements(an)
    assert len(els) == 3 and sorted(e['label'] for e in els) == ['', 'a', 'b'], els
    deps = tikz.dependency_spans(an, '```latex\n' + code + '```', level=2)
    users = sorted(sorted(ks) for _a, _b, ks in deps)
    assert [0, 1] in users and [2] in users, users
    print('TikZ trace ok:', len(els), 'elements,', len(deps), 'shared definitions')


def test_html_trace():
    try:
        import playwright  # noqa: F401
    except ImportError:
        print('skip HTML (no playwright)'); return
    from ragrpo.trace import html
    if not os.path.exists(html.TAILWIND_CSS):
        print('skip HTML (assets missing, see assets/html/README.md)'); return
    page = ('<html><head><style>.c{color:#333;font-size:20px}</style></head><body style="margin:0">'
            '<div style="background:#ddeeff;height:80px"><p class="c">Title</p></div><p class="c">Body text</p></body></html>')
    an = html.analyse(page, viewport=(640, 360))
    assert an['ok'], an.get('why')
    els = html.elements(an)
    deps = html.dependency_spans(an)
    assert len(els) >= 3 and any(len(ks) >= 2 for _a, _b, ks in deps), (els, deps)
    print('HTML trace ok:', len(els), 'elements,', len(deps), 'CSS rules')


if __name__ == '__main__':
    for t in (test_units, test_trainer_path, test_editcost, test_tikz_trace, test_html_trace):
        t()
    print('all smoke tests passed')
