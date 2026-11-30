"""GT-free segmentation of the input raster into element-like regions by color connected components.

segment() returns dict(lab, regions, bg, palette). lab is a per-pixel region id, -1 for none, -2 for background."""
import numpy as np
from scipy import ndimage as ndi
from . import common as C


def segment(T):
    H, W, _ = T.shape
    border = np.concatenate([T[0], T[-1], T[:, 0], T[:, -1]])
    cols, cnt = np.unique(border.reshape(-1, 3), axis=0, return_counts=True)
    bg = cols[cnt.argmax()].astype(int)
    Ti = T.astype(np.int16)
    mx = ndi.maximum_filter(Ti, size=(3, 3, 1)); mn = ndi.minimum_filter(Ti, size=(3, 3, 1))
    flat = (mx - mn).max(-1) <= 3
    fc = T[flat].reshape(-1, 3)
    pal = []
    if len(fc):
        key = (fc[:, 0].astype(np.int64) << 16) | (fc[:, 1].astype(np.int64) << 8) | fc[:, 2]
        u, c = np.unique(key, return_counts=True)
        order = np.argsort(-c)
        for j in order:
            if c[j] < 12:
                break
            rgb = np.array([(u[j] >> 16) & 255, (u[j] >> 8) & 255, u[j] & 255])
            if pal and C.delta_e(rgb[None], np.array(pal)).min() < 2.5:
                continue
            pal.append(rgb)
            if len(pal) >= 64:
                break
    if not any((p == bg).all() for p in pal):
        pal.insert(0, bg)
    P = np.array(pal)
    labP = C.rgb2lab(P)
    labT = C.rgb2lab(T.reshape(-1, 3))
    d = np.linalg.norm(labT[:, None, :] - labP[None], axis=-1)
    near = d.argmin(1); dmin = d.min(1)
    colour_id = np.where(dmin <= 7, near, -1).reshape(H, W)
    # antialiased pixels go to ink color p if they lie on the blend from the surrounding color q to p
    mixed = colour_id < 0
    if mixed.any() and len(P) > 1:
        cnts = np.stack([ndi.uniform_filter((colour_id == ci).astype(np.float32), 7) for ci in range(len(P))], -1)
        q = cnts.argmax(-1)[mixed]
        c = T[mixed].astype(np.float64)
        best_r = np.full(len(c), 1e9); best_p = np.full(len(c), -1)
        Q = P[q].astype(np.float64)
        for ci in range(len(P)):
            v = P[ci].astype(np.float64)[None] - Q
            nv = (v ** 2).sum(-1)
            al = np.clip(((c - Q) * v).sum(-1) / np.maximum(nv, 1e-9), 0, 1)
            res = np.linalg.norm(c - (Q + al[:, None] * v), axis=-1)
            ok = (nv > 100) & (al >= 0.25) & (res < best_r) & (q != ci)
            best_r[ok] = res[ok]; best_p[ok] = ci
        asg = np.where(best_r <= 14, best_p, -1)
        # sub-pixel antialiased text, pick the ink color with the most uniform per-channel alpha
        rest = asg < 0
        if rest.any():
            cr, Qr = c[rest], Q[rest]
            bs = np.full(len(cr), 9.0); bp = np.full(len(cr), -1)
            for ci in range(len(P)):
                v = P[ci].astype(np.float64)[None] - Qr
                big = np.abs(v) > 30
                al = np.where(big, (cr - Qr) / np.where(big, v, 1), np.nan)
                inr = np.all(np.where(big, (al > -0.08) & (al < 1.08), np.abs(cr - Qr) < 30), -1) & big.any(-1)
                mal = np.nanmean(al, -1)
                spread = np.nanmax(al, -1) - np.nanmin(al, -1)
                ok = inr & (mal >= 0.3) & (spread <= 0.9) & (spread < bs) & (q[rest] != ci)
                bs[ok] = spread[ok]; bp[ok] = ci
            asg2 = asg.copy(); asg2[np.where(rest)[0]] = bp; asg = asg2
        cid = colour_id.copy(); cid[mixed] = asg; colour_id = cid
    bgi = int(np.where((P == bg).all(1))[0][0])
    lab = np.full((H, W), -1, np.int32)
    lab[colour_id == bgi] = -2
    regions = []
    st = np.ones((3, 3), bool)
    for ci in range(len(P)):
        if ci == bgi:
            continue
        m = colour_id == ci
        if not m.any():
            continue
        cc, n = ndi.label(m, structure=st)
        if n == 0:
            continue
        sl = ndi.find_objects(cc)
        sizes = np.bincount(cc.ravel(), minlength=n + 1)
        for j in range(1, n + 1):
            if sizes[j] < 3:
                continue
            rid = len(regions)
            sub = cc[sl[j - 1]] == j
            lab[sl[j - 1]][sub] = rid
            ys, xs = sl[j - 1]
            regions.append({'id': rid, 'colour': P[ci].astype(int), 'cidx': ci,
                            'bbox': (xs.start, ys.start, xs.stop - 1, ys.stop - 1), 'area': int(sizes[j])})
    # leftover mixed pixels join the nearest region within 2 px
    if regions:
        unk = lab == -1
        dist, (iy, ix) = ndi.distance_transform_edt(lab < 0, return_indices=True)
        grow = unk & (dist <= 2) & (lab[iy, ix] >= 0)
        lab[grow] = lab[iy[grow], ix[grow]]
    _group_text(lab, regions, H, W)
    keep = sorted({r['id'] for r in regions if r.get('alive', True)})
    remap = -np.ones(len(regions) + 1, np.int32)
    out = []
    for new, old in enumerate(keep):
        remap[old] = new
    lab2 = np.where(lab >= 0, remap[np.clip(lab, 0, len(regions))], lab)
    objs = ndi.find_objects(np.where(lab2 >= 0, lab2 + 1, 0))
    for new, old in enumerate(keep):
        r = dict(regions[old]); r['id'] = new
        s = objs[new] if new < len(objs) else None
        if s is None:
            continue
        m = lab2[s] == new
        r['bbox'] = (s[1].start, s[0].start, s[1].stop - 1, s[0].stop - 1)
        r['area'] = int(m.sum())
        r['thick'] = float(2 * ndi.distance_transform_edt(np.pad(m, 1))[1:-1, 1:-1].max())
        bw, bh = r['bbox'][2] - r['bbox'][0] + 1, r['bbox'][3] - r['bbox'][1] + 1
        r['fill_ratio'] = r['area'] / float(bw * bh)
        r.setdefault('cls', 'graphic')
        out.append(r)
    return {'lab': lab2, 'regions': out, 'bg': bg, 'palette': P}


def _group_text(lab, regions, H, W):
    """Merge same-color glyph components into text lines and blocks, in place."""
    if not regions:
        return
    hmax = max(10, int(0.09 * H)) if H < 300 else max(10, int(0.06 * H))
    hmax = min(hmax, 48)
    gl = []
    for r in regions:
        x0, y0, x1, y1 = r['bbox']
        w, h = x1 - x0 + 1, y1 - y0 + 1
        if h <= hmax and w <= 3 * hmax and h >= 2 and not (w >= 0.8 * hmax and h >= 0.8 * hmax and r['area'] >= 0.85 * w * h):
            gl.append(r['id'])
    par = {i: i for i in gl}

    def find(i):
        while par[i] != i:
            par[i] = par[par[i]]; i = par[i]
        return i
    B = {i: regions[i]['bbox'] for i in gl}
    gl_sorted = sorted(gl, key=lambda i: B[i][0])
    for a_i, i in enumerate(gl_sorted):
        xi0, yi0, xi1, yi1 = B[i]; hi = yi1 - yi0 + 1
        for j in gl_sorted[a_i + 1:]:
            xj0, yj0, xj1, yj1 = B[j]
            if xj0 > xi1 + 0.9 * max(hi, 8):
                break
            if regions[j]['cidx'] != regions[i]['cidx']:
                continue
            hj = yj1 - yj0 + 1
            ov = min(yi1, yj1) - max(yi0, yj0) + 1
            if ov >= 0.4 * min(hi, hj) and (xj0 - xi1) <= 0.9 * max(hi, hj, 6):
                par[find(j)] = find(i)
    lines = {}
    for i in gl:
        lines.setdefault(find(i), []).append(i)
    L = []
    for root, mem in lines.items():
        if len(mem) < 2:
            continue
        bb = np.array([B[i] for i in mem])
        L.append({'mem': mem, 'bbox': (bb[:, 0].min(), bb[:, 1].min(), bb[:, 2].max(), bb[:, 3].max()),
                  'cidx': regions[mem[0]]['cidx']})
    par2 = list(range(len(L)))

    def f2(i):
        while par2[i] != i:
            par2[i] = par2[par2[i]]; i = par2[i]
        return i
    for i in range(len(L)):
        for j in range(i + 1, len(L)):
            a, b = L[i]['bbox'], L[j]['bbox']
            if L[i]['cidx'] != L[j]['cidx']:
                continue
            ha, hb = a[3] - a[1] + 1, b[3] - b[1] + 1
            gap = max(a[1], b[1]) - min(a[3], b[3])
            xov = min(a[2], b[2]) - max(a[0], b[0])
            ca, cb = (a[0] + a[2]) / 2, (b[0] + b[2]) / 2
            if 0 <= gap <= 0.8 * max(ha, hb) and (xov > 0.3 * min(a[2] - a[0], b[2] - b[0]) or abs(ca - cb) < 0.1 * max(a[2] - a[0], b[2] - b[0]) + 3 or abs(a[0] - b[0]) <= 3):
                par2[f2(j)] = f2(i)
    remap = np.arange(len(regions) + 1, dtype=np.int32)
    for i, l in enumerate(L):
        root = L[f2(i)]['mem'][0]
        for g in l['mem']:
            if g != root:
                remap[g] = root
                regions[g]['alive'] = False
        regions[root]['cls'] = 'text'
    # chain small same-color pieces into dashed lines
    dash = [r['id'] for r in regions if r.get('alive', True) and r.get('cls') != 'text'
            and r['area'] <= 160 and max(r['bbox'][2] - r['bbox'][0], r['bbox'][3] - r['bbox'][1]) <= 24]
    par3 = {i: i for i in dash}

    def f3(i):
        while par3[i] != i:
            par3[i] = par3[par3[i]]; i = par3[i]
        return i
    ds = sorted(dash, key=lambda i: regions[i]['bbox'][0])
    for a_i, i in enumerate(ds):
        bi = regions[i]['bbox']
        for j in ds[a_i + 1:]:
            bj = regions[j]['bbox']
            if bj[0] > bi[2] + 10:
                break
            if regions[j]['cidx'] != regions[i]['cidx']:
                continue
            gy = max(bi[1], bj[1]) - min(bi[3], bj[3])
            if gy <= 10:
                par3[f3(j)] = f3(i)
    chains = {}
    for i in dash:
        chains.setdefault(f3(i), []).append(i)
    for root, mem in chains.items():
        if len(mem) >= 3:
            for g in mem:
                if g != root:
                    remap[g] = root; regions[g]['alive'] = False
    pos = lab >= 0
    lab[pos] = remap[lab[pos]]
