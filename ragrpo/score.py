"""Element scores (Sec. 3.4).

s_e = (a_e + g_e) / 2. a_e is 1 minus the mean LPIPS-VGG (layers 1-2) error over e's reference pixels.
g_e is the tolerant Dice between e and its match m(e), averaged over tolerances, 0 if unmatched.
For text, g_e is multiplied by the label similarity.
"""
import numpy as np

from .match import label_sim

W_APP = 0.5
TS_REF = (0, 1, 2, 4, 8, 16, 32, 64)        # Dice tolerances (px) at the reference diagonal
DIAG_REF = float(np.hypot(512, 512))


def tolerance_ladder(shape):
    """TS_REF scaled with the image diagonal."""
    sc = float(np.hypot(*shape[:2])) / DIAG_REF
    return tuple(t * sc for t in TS_REF)


def tolerant_dice(A, B, ts):
    """Mean over ts of (|A within t of B| + |B within t of A|) / (|A| + |B|), chessboard distance."""
    if A.shape != B.shape or not A.any() or not B.any():
        return 0.0
    from scipy.ndimage import distance_transform_cdt
    ys, xs = np.nonzero(A | B)
    H, W = A.shape
    m = int(np.ceil(max(ts))) + 1
    y0, y1, x0, x1 = max(ys.min() - m, 0), min(ys.max() + m + 1, H), max(xs.min() - m, 0), min(xs.max() + m + 1, W)
    a, b = A[y0:y1, x0:x1], B[y0:y1, x0:x1]
    da = distance_transform_cdt(~a, metric='chessboard')
    db = distance_transform_cdt(~b, metric='chessboard')
    dab, dba = db[a], da[b]
    n = float(a.sum() + b.sum())
    return float(np.mean([((dab <= t).sum() + (dba <= t).sum()) / n for t in ts]))


def appearance_scores(emap, ref_ids, keys):
    """-> {key: a_e} for every key with reference pixels."""
    if emap is None or emap.shape != ref_ids.shape:
        return {}
    flat = ref_ids.ravel()
    ok = flat >= 0
    ks = flat[ok].astype(np.int64)
    if not len(ks):
        return {}
    mx = int(ks.max()) + 1
    cnt = np.bincount(ks, minlength=mx)
    sm = np.bincount(ks, weights=emap.ravel()[ok].astype(np.float64), minlength=mx)
    return {k: float(1.0 - sm[k] / cnt[k]) for k in keys if 0 <= k < mx and cnt[k] > 0}


def element_scores(app, geo, keys):
    """s_e over keys. A missing term counts as 0."""
    return np.array([W_APP * app.get(k, 0.0) + (1 - W_APP) * geo.get(k, 0.0) for k in keys])


# ------------------------------------------------------------------------------------- geometry per domain
def svg_text_labels(an, raw):
    """{element index: normalized text} for <text> elements."""
    import re
    b = raw.encode('utf-8', 'replace') if isinstance(raw, str) else raw
    out = {}
    for k, e in enumerate(an.get('elems', [])):
        if e.get('cls') == 'text':
            t = re.sub(r'<[^>]*>', ' ', b[e['start']:e['end']].decode('utf-8', 'replace'))
            out[k] = re.sub(r'\s+', ' ', t).strip().lower()
    return out


def svg_match_and_geometry(args):
    """-> (F1, {ref k: pred k}, {ref k: g_e}, ref keys). Failure gives (0, {}, {}, [])."""
    pred_an, ref_an, tau, raws = args
    try:
        from .match import match_svg, svg_points
        f1, pairs, _sc = match_svg(pred_an, ref_an, tau)
        G = [g['k'] for g in svg_points(ref_an)]
        gl, ol = (svg_text_labels(ref_an, raws[1]), svg_text_labels(pred_an, raws[0])) if raws else ({}, {})
        geo = {}
        if pred_an['ids'].shape == ref_an['ids'].shape:
            ts = tolerance_ladder(ref_an['ids'].shape)
            for g, p in pairs.items():
                v = tolerant_dice(pred_an['ids'] == p, ref_an['ids'] == g, ts)
                if gl.get(g):
                    v *= label_sim(gl[g], ol.get(p, ''))
                geo[g] = v
        return float(f1), pairs, geo, G
    except Exception:
        return 0.0, {}, {}, []


def element_geometry(pred_an, ref_an, pred_els, ref_els, pairs):
    """TikZ / HTML: {ref list idx: g_e}, Dice times type compatibility."""
    from .match import compat
    geo = {}
    if pred_an['ids'].shape == ref_an['ids'].shape:
        ts = tolerance_ladder(pred_an['ids'].shape)
        for i, j in pairs.items():
            ge, de = ref_els[i], pred_els[j]
            geo[i] = tolerant_dice(pred_an['ids'] == de['k'], ref_an['ids'] == ge['k'], ts) * compat(ge, de)
    return geo


# ----------------------------------------------------------------------------------- LPIPS error maps
class Lpips:
    """LPIPS-Alex distance (reward) and LPIPS-VGG layer 1-2 error map (a_e). Inputs are uint8 HxWx3."""

    def __init__(self, device='cpu'):
        import lpips
        self.device = device
        self.alex = lpips.LPIPS(net='alex', verbose=False).to(device).eval()
        self.vgg = lpips.LPIPS(net='vgg', spatial=True, verbose=False).to(device).eval()

    def _t(self, x):
        import torch
        return torch.from_numpy(np.ascontiguousarray(np.asarray(x)[..., :3].transpose(2, 0, 1))[None]).float().to(self.device) / 127.5 - 1

    def __call__(self, ref, img):
        import torch
        with torch.no_grad():
            tt, rr = self._t(ref), self._t(img)
            d = float(self.alex(tt, rr))
            _v, layers = self.vgg(tt, rr, retPerLayer=True)
            emap = ((layers[0] + layers[1]) / 2)[0, 0].float().cpu().numpy()
        return d, emap
