"""Fit a native SVG primitive (rect, line, ellipse, polygon, polyline) to a missing region by IoU.
Pixel i covers [i, i+1). Text is never synthesised here."""
import numpy as np
from scipy import ndimage as ndi
from . import svgdoc as SDoc

FLOOR = {'rect': 0.75, 'rect-outline': 0.6, 'ellipse': 0.75, 'ellipse-outline': 0.55, 'line': 0.55,
         'polygon': 0.75, 'polygon-outline': 0.55, 'polyline': 0.55}
# simpler primitives win near-ties
RANK = ['rect', 'line', 'rect-outline', 'ellipse', 'ellipse-outline', 'polygon', 'polygon-outline', 'polyline']


def _seg_dist(X, Y, p, q):
    p = np.asarray(p, float); q = np.asarray(q, float)
    d = q - p; L = float(d @ d)
    if L < 1e-9:
        return np.hypot(X - p[0], Y - p[1])
    t = np.clip(((X - p[0]) * d[0] + (Y - p[1]) * d[1]) / L, 0, 1)
    return np.hypot(X - (p[0] + t * d[0]), Y - (p[1] + t * d[1]))


def _poly_dist(X, Y, pts, closed):
    D = np.full(X.shape, np.inf)
    n = len(pts)
    for i in range(n - (0 if closed else 1)):
        D = np.minimum(D, _seg_dist(X, Y, pts[i], pts[(i + 1) % n]))
    return D


def _poly_fill(X, Y, pts):
    from matplotlib.path import Path
    P = Path(np.asarray(pts, float))
    return P.contains_points(np.c_[X.ravel(), Y.ravel()]).reshape(X.shape)


def _iou(a, b):
    i = float((a & b).sum()); u = float((a | b).sum())
    return i / u if u else 0.0


def _order_skeleton(sk):
    """Pixels of an open skeleton curve in walk order, or None for branches / loops."""
    ys, xs = np.nonzero(sk)
    if len(xs) < 3:
        return None
    S = set(zip(ys.tolist(), xs.tolist()))
    nb = lambda p: [(p[0] + a, p[1] + b) for a in (-1, 0, 1) for b in (-1, 0, 1) if (a or b) and (p[0] + a, p[1] + b) in S]
    ends = [p for p in S if len(nb(p)) == 1]
    if len(ends) != 2:
        return None
    path = [ends[0]]; seen = {ends[0]}
    while True:
        nx = [q for q in nb(path[-1]) if q not in seen]
        if not nx:
            break
        nx.sort(key=lambda q: abs(q[0] - path[-1][0]) + abs(q[1] - path[-1][1]))
        path.append(nx[0]); seen.add(nx[0])
    if len(path) < 0.9 * len(S):
        return None
    return np.array(path, float)


def fit(mask, bbox, thick, colour, u):
    """bbox and thick in px, u = user units per px. Returns dict(el, kind, iou, tried)."""
    from skimage import measure
    from skimage.morphology import skeletonize
    x0, y0, x1, y1 = [int(v) for v in bbox]
    pad = 3
    H, W = mask.shape
    wx0, wy0, wx1, wy1 = max(0, x0 - pad), max(0, y0 - pad), min(W - 1, x1 + pad), min(H - 1, y1 + pad)
    m = mask[wy0:wy1 + 1, wx0:wx1 + 1]
    Y, X = np.mgrid[wy0:wy1 + 1, wx0:wx1 + 1].astype(float)
    X += 0.5; Y += 0.5
    bw, bh = x1 - x0 + 1, y1 - y0 + 1
    area = float(m.sum())
    t = max(1.0, float(thick))
    ts = max(1.0, round(t * u * 2) / 2)
    F = lambda v: SDoc.fnum(v * u)
    hyp = {}

    def add(kind, raster, el):
        hyp[kind] = (_iou(raster, m), el)
    R = (X >= x0) & (X <= x1 + 1) & (Y >= y0) & (Y <= y1 + 1)
    add('rect', R, '<rect x="%s" y="%s" width="%s" height="%s" fill="%s"/>' % (F(x0), F(y0), F(bw), F(bh), colour))
    if bw >= 6 and bh >= 6:
        a0, b0, a1, b1 = x0 + t / 2, y0 + t / 2, x1 + 1 - t / 2, y1 + 1 - t / 2
        pts = [(a0, b0), (a1, b0), (a1, b1), (a0, b1)]
        Ro = _poly_dist(X, Y, pts, True) <= t / 2
        add('rect-outline', Ro, '<rect x="%s" y="%s" width="%s" height="%s" fill="none" stroke="%s" stroke-width="%s"/>' % (
            F(a0), F(b0), F(a1 - a0), F(b1 - b0), colour, SDoc.fnum(ts)))
    if bw >= 5 and bh >= 5:
        cx, cy, rx, ry = (x0 + x1 + 1) / 2, (y0 + y1 + 1) / 2, bw / 2, bh / 2
        E = ((X - cx) / rx) ** 2 + ((Y - cy) / ry) ** 2 <= 1
        add('ellipse', E, '<ellipse cx="%s" cy="%s" rx="%s" ry="%s" fill="%s"/>' % (F(cx), F(cy), F(rx), F(ry), colour))
        if bw >= 8 and bh >= 8:
            rxi, ryi = rx - t / 2, ry - t / 2
            if rxi > 1 and ryi > 1:
                # approximate distance to the center-line ellipse
                rr = np.sqrt(((X - cx) / rxi) ** 2 + ((Y - cy) / ryi) ** 2)
                Eo = np.abs(rr - 1) * min(rxi, ryi) <= t / 2
                add('ellipse-outline', Eo, '<ellipse cx="%s" cy="%s" rx="%s" ry="%s" fill="none" stroke="%s" stroke-width="%s"/>' % (
                    F(cx), F(cy), F(rxi), F(ryi), colour, SDoc.fnum(ts)))
    # line along the principal axis
    ys, xs = np.nonzero(m)
    if len(xs) >= 6:
        P = np.c_[xs + wx0 + 0.5, ys + wy0 + 0.5]
        mu = P.mean(0)
        _u, _s, Vt = np.linalg.svd(P - mu, full_matrices=False)
        v = Vt[0]
        pr = (P - mu) @ v
        lo, hi = pr.min(), pr.max()
        if hi - lo >= 8:
            p, q = mu + v * (lo + t / 2 * 0), mu + v * hi
            Ln = _seg_dist(X, Y, p, q) <= t / 2
            add('line', Ln, '<line x1="%s" y1="%s" x2="%s" y2="%s" stroke="%s" stroke-width="%s"/>' % (
                F(p[0]), F(p[1]), F(q[0]), F(q[1]), colour, SDoc.fnum(ts)))
    filled = ndi.binary_fill_holes(m)
    cs = measure.find_contours(np.pad(filled, 1).astype(float), 0.5)
    if cs:
        c = max(cs, key=len)
        ap = measure.approximate_polygon(c, max(1.0, 0.03 * max(bw, bh)))
        pts = [(x - 1 + wx0 + 0.5, y - 1 + wy0 + 0.5) for y, x in ap[:-1]] if len(ap) > 1 and np.allclose(ap[0], ap[-1]) else \
            [(x - 1 + wx0 + 0.5, y - 1 + wy0 + 0.5) for y, x in ap]
        if 3 <= len(pts) <= 10:
            Pg = _poly_fill(X, Y, pts)
            ptxt = ' '.join('%s,%s' % (F(a), F(b)) for a, b in pts)
            add('polygon', Pg, '<polygon points="%s" fill="%s"/>' % (ptxt, colour))
            if filled.sum() >= 2 * area and min(bw, bh) >= 8:
                cen = np.mean(pts, 0)
                pin = [tuple(cen + (np.array(p_) - cen) * (1 - (t / 2) / max(1e-6, np.linalg.norm(np.array(p_) - cen)))) for p_ in pts]
                Po = _poly_dist(X, Y, pin, True) <= t / 2
                add('polygon-outline', Po, '<polygon points="%s" fill="none" stroke="%s" stroke-width="%s"/>' % (
                    ' '.join('%s,%s' % (F(a), F(b)) for a, b in pin), colour, SDoc.fnum(ts)))
    # polyline along the skeleton of a thin open stroke
    if t <= 8 and area <= 0.5 * bw * bh and max(bw, bh) >= 10:
        sk = skeletonize(m)
        o = _order_skeleton(sk)
        if o is not None:
            ap = measure.approximate_polygon(o, 1.2)
            if 2 <= len(ap) <= 8:
                pts = [(x + wx0 + 0.5, y + wy0 + 0.5) for y, x in ap]
                Pl = _poly_dist(X, Y, pts, False) <= t / 2
                add('polyline', Pl, '<polyline points="%s" fill="none" stroke="%s" stroke-width="%s"/>' % (
                    ' '.join('%s,%s' % (F(a), F(b)) for a, b in pts), colour, SDoc.fnum(ts)))
    ok = [(k, v) for k, v in hyp.items() if v[0] >= FLOOR[k]]
    tried = {k: round(v[0], 3) for k, v in hyp.items()}
    if not ok:
        return {'el': None, 'kind': None, 'iou': max([v[0] for v in hyp.values()] or [0]), 'tried': tried}
    best = max(v[0] for _k, v in ok)
    ok = [(k, v) for k, v in ok if v[0] >= best - 0.03]
    k, v = min(ok, key=lambda kv: RANK.index(kv[0]))
    return {'el': v[1], 'kind': k, 'iou': round(v[0], 3), 'tried': tried}
