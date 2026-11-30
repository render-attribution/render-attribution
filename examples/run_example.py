"""Render attribution on one toy SVG, from id render to RA-GRPO token advantages.

  python examples/run_example.py [--out examples/out]

Uses the SVG training settings (tau = 3% of the diagonal, lambda = 0.5). CPU only.
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault('FONTCONFIG_FILE', os.path.join(ROOT, 'assets', 'fonts_score.conf'))

from ragrpo import credit, match, rewards, score        # noqa: E402
from ragrpo.trace import svg, svg_deps                    # noqa: E402

TOY = os.path.join(ROOT, 'examples', 'toy')


def run(out_dir=None, verbose=True):
    ref_text = open(os.path.join(TOY, 'reference.svg')).read()
    samples = [open(os.path.join(TOY, f'sample{i}.svg')).read() for i in range(1, 9)]
    root, vb = svg.load_figure(ref_text)
    w, h = svg.target_size(vb)
    W0, H0 = int(vb[2]), int(vb[3])

    # 1. render and id render
    ref = svg.analyse(ref_text, w, h, None)
    ans = [svg.analyse(s, w, h, (W0, H0)) for s in samples]
    assert ref['ok'] and all(a['ok'] for a in ans)
    lp = score.Lpips('cpu')

    rows, R = [], []
    for s, an in zip(samples, ans):
        raw = s.encode()
        lpips_d, an['emap'] = lp(ref['render'], an['render'])
        # 2. matching and geometry term g_e
        f1, pairs, geo, keys = score.svg_match_and_geometry((an, ref, match.TAU, (raw, ref_text.encode())))
        # 3. element scores
        app = score.appearance_scores(an['emap'], ref['ids'], keys)
        rows.append({'raw': raw, 'pairs': pairs, 'keys': keys, 's': score.element_scores(app, geo, keys),
                     'app': app, 'geo': geo, 'deps': svg_deps.dependency_spans(raw, an['elems'])})
        R.append(rewards.appearance_reward(lpips_d, f1))

    # 4. GRPO and RA-GRPO advantages, with byte-level tokens
    A = credit.sequence_advantages(R)
    keys = rows[0]['keys']
    col = {k: t for t, k in enumerate(keys)}
    rolls = []
    for r, an in zip(rows, ans):
        col_of = {pk: col[gk] for gk, pk in r['pairs'].items() if gk in col and pk < len(an['elems'])}
        spans = [(an['elems'][pk]['start'], an['elems'][pk]['end'], [t]) for pk, t in col_of.items()]
        spans += [(a_, b_, [col_of[k] for k in ks if k in col_of]) for a_, b_, ks in r['deps'] if any(k in col_of for k in ks)]
        rolls.append({'starts': np.arange(len(r['raw'])), 'lens': np.ones(len(r['raw']), int), 'spans': spans})
    S = np.array([r['s'] for r in rows])
    At, stats = credit.route(rolls, S, credit.LAM, A)

    names = {k: ref_text.encode()[ref['elems'][k]['start']:ref['elems'][k]['end']].decode()[:34] for k in keys}
    # byte 0 belongs to no element, so it shows the rescale factor
    scale = float(At[0][0] / A[0])
    lines, pos = [], 0
    for ln in rows[0]['raw'].split(b'\n'):
        seg = At[0][pos:pos + len(ln)]
        pos += len(ln) + 1
        if not len(seg):
            continue
        lines.append({'line': ln.decode()[:70], 'advantage': sorted(set(np.round(seg, 4).tolist())),
                      'before_rescale': sorted(set(np.round(seg / scale, 4).tolist()))})
    result = {'reference_elements': [names[k] for k in keys], 'R': np.round(R, 6).tolist(), 'A_grpo': np.round(A, 6).tolist(),
              'element_scores': np.round(S, 6).tolist(), 'pairs_sample1': {int(k): int(v) for k, v in rows[0]['pairs'].items()},
              'rescale': round(scale, 6), 'sample1_lines': lines, 'sign_disagree': round(stats['sign_disagree'], 6)}
    if verbose:
        np.set_printoptions(precision=3, suppress=True)
        print('reference elements (columns):'); [print(f'  e{t}: {names[k]}') for t, k in enumerate(keys)]
        print('reward R  ', np.array(R)); print('GRPO A_i  ', A)
        print('element scores s_ie (rows = samples):\n', S)
        print('sample 1: matched pairs {reference element: sample element}', result['pairs_sample1'])
        print(f'sample 1: GRPO gives every token {A[0]:+.3f}; RA-GRPO per code line '
              f'((1 - lam) A_i + lam zbar, then x {scale:.3f} so the group keeps GRPO\'s total |A|):')
        for L in lines:
            print(f"  {', '.join(f'{v:+.2f}' for v in L['before_rescale']):>14} -> {', '.join(f'{v:+.2f}' for v in L['advantage']):>14}   {L['line'][:60]}")
    if out_dir:
        from PIL import Image
        os.makedirs(out_dir, exist_ok=True)
        pal = np.random.default_rng(0).integers(40, 230, size=(400, 3), dtype=np.uint8)
        for nm, an in [('reference', ref)] + [(f'sample{i + 1}', a) for i, a in enumerate(ans)]:
            Image.fromarray(an['render']).save(f'{out_dir}/{nm}_render.png')
            idv = np.where(an['ids'][..., None] >= 0, pal[np.clip(an['ids'], 0, 399)], 255).astype(np.uint8)
            Image.fromarray(idv).save(f'{out_dir}/{nm}_idrender.png')
        json.dump({k: v for k, v in result.items() if k != 'arrays'}, open(f'{out_dir}/result.json', 'w'), indent=1)
    result['arrays'] = {'R': np.asarray(R), 'A': A, 'S': S, 'At': At}     # for tests
    return result


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(ROOT, 'examples', 'out'))
    run(ap.parse_args().out)
