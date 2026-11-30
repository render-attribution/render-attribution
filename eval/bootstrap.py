"""Paired bootstrap 95% intervals of RA-GRPO minus GRPO per metric (the "Gain over GRPO" rows).

  python eval/bootstrap.py --table svg|tikz|html --a GRPO_OUTDIR --b RAGRPO_OUTDIR

Items are paired by id. 2000 draws, seed 0. Corpus metrics (cBLEU, KID) are recomputed on each resampled set.
Units follow the paper (x100, KID x10^3). DreamSim is shown as 100 (1 - d). The subscript is (hi - lo) / 2.
"""
import argparse
import json
import os

import numpy as np

NB = 2000

# (key in per_item.json, label, scale, lower is better); dreamsim is a distance shown as a similarity
TABLES = {
    'svg': [('dreamsim', 'DreamSim', 100, True), ('dino', 'DINO', 100, False), ('ssim', 'SSIM', 100, False),
            ('lpips', 'LPIPS', 100, True), ('ok', 'Render', 100, False)],
    'tikz': [('dreamsim', 'DreamSim', 100, True), ('siglip', 'SigLIP', 100, False), ('lpips', 'LPIPS', 100, True),
             ('KID', 'KID', 1, True), ('cBLEU', 'cBLEU', 100, False), ('ted', 'TED', 1, True), ('ok', 'Compile', 100, False)],
    'html': [('dreamsim', 'DreamSim', 100, True), ('block', 'Block', 100, False), ('text', 'Text', 100, False),
             ('position', 'Position', 100, False), ('color', 'Color', 100, False), ('clip', 'CLIP', 100, False)],
}


def boot(a, b, n=NB):
    """Mean of b - a and its 95% bootstrap interval."""
    d = np.asarray(b, float) - np.asarray(a, float)
    rng = np.random.RandomState(0)
    m = d[rng.randint(0, len(d), (n, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def boot_stat(fa, fb, n_items, n=NB):
    """Paired bootstrap of a corpus statistic f(item indices)."""
    rng = np.random.RandomState(0)
    a0, b0 = fa(np.arange(n_items)), fb(np.arange(n_items))
    ds = []
    for _ in range(n):
        ix = rng.randint(0, n_items, n_items)
        ds.append(fb(ix) - fa(ix))
    return a0, b0, b0 - a0, float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))


def kid_boot(Rt, Fa, Fb, n=NB):
    """Paired bootstrap of KID x10^3 (20 subsets per draw)."""
    from tikz_metrics import KID
    ka, kb = KID(Rt, Fa), KID(Rt, Fb)
    N = len(Rt)
    a0, b0 = ka(np.arange(N)), kb(np.arange(N))
    rng = np.random.RandomState(0)
    ds = []
    for _ in range(n):
        ix = rng.randint(0, N, N)
        s = rng.randint(1 << 30)
        ds.append(kb(ix, 20, np.random.RandomState(s)) - ka(ix, 20, np.random.RandomState(s)))
    return a0, b0, b0 - a0, float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))


def compare(table, A, B, da=None, db=None):
    """A, B are per-item rows {sid: {...}}. da, db are output dirs (for TikZ SigLIP features)."""
    sids = sorted(set(A) & set(B))
    out = []
    for key, lab, sc, low in TABLES[table]:
        if key == 'KID':
            za, zb = np.load(os.path.join(da, 'siglip.npz')), np.load(os.path.join(db, 'siglip.npz'))
            ia = {s: i for i, s in enumerate(za['sids'])}
            ib = {s: i for i, s in enumerate(zb['sids'])}
            Rt = za['tgt'][[ia[s] for s in sids]].astype(np.float64)
            a0, b0, d, lo, hi = kid_boot(Rt, za['pred'][[ia[s] for s in sids]].astype(np.float64),
                                         zb['pred'][[ib[s] for s in sids]].astype(np.float64))
        elif key == 'cBLEU':
            from tikz_metrics import bleu_from_stats
            Sa = np.array([A[s]['cb'] for s in sids], float)
            Sb = np.array([B[s]['cb'] for s in sids], float)
            a0, b0, d, lo, hi = boot_stat(lambda ix: bleu_from_stats(Sa[ix]), lambda ix: bleu_from_stats(Sb[ix]), len(sids))
        else:
            ss = [s for s in sids if A[s].get(key) is not None and B[s].get(key) is not None]
            a = [A[s][key] for s in ss]
            b = [B[s][key] for s in ss]
            a0, b0 = float(np.mean(a)), float(np.mean(b))
            d, lo, hi = boot(a, b)
        if key == 'dreamsim':                        # report 1 - d
            a0, b0 = 1 - a0, 1 - b0
        sign = -1 if low else 1
        out.append({'metric': lab, 'n': len(sids), 'A': sc * a0, 'B': sc * b0,
                    'gain': sc * sign * d, 'half_width': sc * (hi - lo) / 2,
                    'ci_excludes_0': bool(lo > 0 or hi < 0), 'ci': [sc * lo, sc * hi]})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--table', required=True, choices=sorted(TABLES))
    ap.add_argument('--a', required=True, help='output dir of the reference system (GRPO)')
    ap.add_argument('--b', required=True, help='output dir of the compared system (RA-GRPO)')
    ap.add_argument('--json', help='also write the results here')
    x = ap.parse_args()
    A = json.load(open(os.path.join(x.a, 'per_item.json')))
    B = json.load(open(os.path.join(x.b, 'per_item.json')))
    res = compare(x.table, A, B, x.a, x.b)
    print(f'{"metric":10s} {"n":>4s} {"A":>8s} {"B":>8s}   gain over A (half-width of the 95% CI)')
    for r in res:
        hw = '' if r['metric'] in ('Render', 'Compile') else f' ({r["half_width"]:.2f}){" *" if r["ci_excludes_0"] else ""}'
        print(f'{r["metric"]:10s} {r["n"]:4d} {r["A"]:8.2f} {r["B"]:8.2f}   {r["gain"]:+.2f}{hw}')
    if x.json:
        json.dump(res, open(x.json, 'w'), indent=1)


if __name__ == '__main__':
    main()
