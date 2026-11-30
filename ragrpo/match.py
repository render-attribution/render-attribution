"""Element matching (Sec. 3.4).

sim(e, e') = exp(-d^2 / (2 tau^2)), d = symmetric Chamfer distance between sampled ink pixels
(coordinates / image diagonal), tau = 3% of the diagonal. One-to-one Hungarian matching, pairs with
sim <= MIN_SIM dropped. F1 = 2 sum_e sim(e, m(e)) / (|E_ref| + |E_pred|).
"""
import numpy as np

TAU = 0.03          # fraction of the image diagonal
MIN_SIM = 1e-3


# ------------------------------------------------------------------------------------------------- SVG
def svg_points(an):
    """Visible non-background elements -> [{k, cls, pts, c, ext}], points / image diagonal."""
    ids = an['ids']
    H, W = ids.shape
    diag = float(np.hypot(H, W))
    out = []
    for k, e in enumerate(an['elems']):
        if e.get('bg') or e.get('n_vis', 1) == 0:
            continue
        ys, xs = np.nonzero(ids == k)
        if len(xs) == 0:
            continue
        sel = np.linspace(0, len(xs) - 1, min(len(xs), 120)).astype(int)
        p = np.stack([xs[sel], ys[sel]], 1) / diag
        out.append({'k': k, 'cls': e['cls'], 'pts': p, 'c': p.mean(0), 'ext': float(np.ptp(p, 0).max())})
    return out


def match_svg(pred_an, ref_an, tau=TAU):
    """SVG: text matches text, graphics match graphics.
    -> (F1, {ref idx: pred idx}, sim per ref element in svg_points order)"""
    from scipy.optimize import linear_sum_assignment
    P, G = svg_points(pred_an), svg_points(ref_an)
    if not P or not G:
        return 0.0, {}, np.zeros(len(G))
    S = np.zeros((len(G), len(P)))
    for i, g in enumerate(G):
        for j, p in enumerate(P):
            if g['cls'] != p['cls']:
                continue
            if np.linalg.norm(g['c'] - p['c']) > 6 * tau + 0.5 * max(g['ext'], p['ext']):  # sim would be ~0
                continue
            d = np.linalg.norm(g['pts'][:, None] - p['pts'][None], axis=-1)
            ch = 0.5 * (d.min(1).mean() + d.min(0).mean())
            S[i, j] = np.exp(-0.5 * (ch / tau) ** 2)
    r, c = linear_sum_assignment(-S)
    s = np.zeros(len(G)); pairs = {}
    for i, j in zip(r, c):
        if S[i, j] > MIN_SIM:
            s[i] = S[i, j]; pairs[G[i]['k']] = P[j]['k']
    f1 = 2 * s.sum() / (len(G) + len(P))
    return float(f1), pairs, s


def match_svg_safe(pred_an, ref_an, tau=TAU):
    """match_svg that returns (0, {}, [], []) on failure."""
    try:
        f1, pairs, sc = match_svg(pred_an, ref_an, tau)
        return float(f1), pairs, [float(x) for x in sc], [g['k'] for g in svg_points(ref_an)]
    except Exception:
        return 0.0, {}, [], []


# ------------------------------------------------------------------------------------------ TikZ / HTML
def label_sim(a, b):
    """difflib ratio of two normalized labels."""
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0
    import difflib
    return difflib.SequenceMatcher(None, a, b).ratio()


def chamfer(p, q):
    d = np.linalg.norm(p[:, None] - q[None], axis=-1)
    return 0.5 * (d.min(1).mean() + d.min(0).mean())


def compat(g, d):
    """TikZ / HTML compatibility by what is drawn. Both labelled gives label similarity (0 if < .5),
    one labelled .6, fill vs stroke .8, same kind 1."""
    if g['label'] and d['label']:
        ls = label_sim(g['label'], d['label'])
        return ls if ls >= 0.5 else 0.0
    if g['label'] or d['label']:
        return 0.6
    return 1.0 if d['kind'] == g['kind'] else 0.8


def diag_els(els, shape):
    """Rescale points from (x / W, y / H) to (x, y) / diagonal, as for SVG."""
    H, W = shape[:2]
    d = float(np.hypot(H, W))
    f = np.array([W / d, H / d])
    return [dict(e, pts=e['pts'] * f, c=np.asarray(e['c']) * f) for e in els]


def match_elements(pred_els, ref_els, tau=TAU):
    """TikZ / HTML: sim = compat * exp(-0.5 (chamfer / tau)^2).
    -> {'s', 'pairs' {ref idx: pred idx}, 'prec', 'rec', 'f1'}"""
    from scipy.optimize import linear_sum_assignment
    nG, nD = len(ref_els), len(pred_els)
    s = np.zeros(nG)
    if nG == 0 or nD == 0:
        return {'s': s, 'pairs': {}, 'prec': 0.0, 'rec': 0.0, 'f1': 0.0}
    score = np.zeros((nG, nD))
    for i, g in enumerate(ref_els):
        for j, d in enumerate(pred_els):
            ls = compat(g, d)
            if ls <= 0:
                continue
            if np.linalg.norm(g['c'] - d['c']) > 6 * tau + 0.5 * max(np.ptp(g['pts'], 0).max(), np.ptp(d['pts'], 0).max()):
                continue
            score[i, j] = ls * np.exp(-0.5 * (chamfer(g['pts'], d['pts']) / tau) ** 2)
    r, c = linear_sum_assignment(-score)
    pairs = {}
    for i, j in zip(r, c):
        if score[i, j] > MIN_SIM:
            s[i] = score[i, j]; pairs[int(i)] = int(j)
    rec = float(s.sum() / nG); prec = float(s.sum() / nD)
    f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
    return {'s': s, 'pairs': pairs, 'prec': prec, 'rec': rec, 'f1': f1}
