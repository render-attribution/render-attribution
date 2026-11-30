"""Attribution core: element correspondence, measurement and verified edits, from the input image and code only.

  tool = Tool(img_path); st = State(tool, svg_text)

Steps: match elements to input regions, fit each element's geometry and colors against the input pixels,
pick the code site to edit, and verify every candidate edit by re-rendering."""
import re
import difflib
import numpy as np
from scipy import ndimage as ndi
from ragrpo.trace import svg as D
from ragrpo.match import match_svg
from ragrpo.score import tolerance_ladder, tolerant_dice
from . import common as C
from . import target as TG
from . import svgdoc as SDoc
from . import attach as AT

TAU = 0.03


def _bbox(m):
    ys, xs = np.nonzero(m)
    if not len(xs):
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def _premul(rgba):
    a = rgba[..., 3:4].astype(np.float32) / 255.0
    return np.concatenate([rgba[..., :3].astype(np.float32) * a, a], -1)


class State:
    """One analyzed program: doc, render, id map, error map and global metrics."""

    def __init__(self, tool, text):
        self.text = text
        self.doc = SDoc.Doc(text)
        self.an = D.analyse(text, tool.w, tool.h, (tool.W0, tool.H0)) if self.doc.ok else {'ok': False}
        self.ok = bool(self.an.get('ok'))
        if not self.ok:
            return
        self.R = self.an['render']; self.ids = self.an['ids']
        self.E = np.abs(self.R.astype(np.int16) - tool.T.astype(np.int16)).sum(-1) / 765.0
        self.l1 = float(self.E.mean())
        self._lp = None
        self.tool = tool
        n = len(self.an['elems'])
        self.vis = [k for k, e in enumerate(self.an['elems']) if e['n_vis'] > 0 and not e['bg']]
        objs = ndi.find_objects(np.where(self.ids >= 0, self.ids + 1, 0), max_label=n)
        self.bbox = {}
        for k in range(n):
            s = objs[k] if k < len(objs) else None
            if s is not None:
                self.bbox[k] = (s[1].start, s[0].start, s[1].stop - 1, s[0].stop - 1)

    @property
    def lp(self):
        if self._lp is None:
            self._lp = C.lpips_alex(self.R, self.tool.T)
        return self._lp


class Tool:
    """The input image, its segmentation into regions, and the measurement and verification steps."""

    def __init__(self, img_path, max_elems=60):
        self.T, self.W0, self.H0, self.sc = C.load_target(img_path)
        self.h, self.w = self.T.shape[:2]
        self.diag = float(np.hypot(self.w, self.h))
        self.R = int(np.clip(round(TAU * self.diag), 6, 30))      # geometry search radius in px
        self.seg = TG.segment(self.T)
        self.max_elems = max_elems
        lab = self.seg['lab']
        self.tan = {'ids': np.where(lab >= 0, lab, -1),
                    'elems': [{'cls': r['cls'], 'bg': False, 'n_vis': r['area'] if r['area'] >= 25 else 0}
                              for r in self.seg['regions']]}

    def correspond(self, st):
        """Returns dict(pairs, geo, missing, spurious, fragments, cover)."""
        f1, pairs, _s = match_svg(self.tan, st.an, TAU)             # pairs = {output k: region}
        ts = tolerance_ladder(st.ids.shape)
        lab = self.seg['lab']
        geo = {}
        for k, r in pairs.items():
            geo[k] = tolerant_dice(st.ids == k, lab == r, ts)
        tgt_ink = lab >= 0
        # a target pixel is explained if the render has its color within 2 px
        regs_ = self.seg['regions']
        cidx = np.array([r['cidx'] for r in regs_] + [-1])
        tc = np.where(tgt_ink, cidx[np.clip(lab, 0, len(regs_))], -1)
        P = self.seg['palette'].astype(float)
        rl = C.rgb2lab(st.R.reshape(-1, 3).astype(float))
        dd = np.linalg.norm(rl[:, None] - C.rgb2lab(P)[None], axis=-1)
        rc = np.where(dd.min(1) <= 10, dd.argmin(1), -1).reshape(st.R.shape[:2])
        expl = np.zeros_like(tgt_ink)
        for ci in np.unique(tc[tc >= 0]):
            expl |= (tc == ci) & ndi.binary_dilation(rc == ci, iterations=2)
        expl |= tgt_ink & (st.E <= 0.06)
        regs = self.seg['regions']
        # missing = blobs of target ink no code explains
        missing = []
        un = tgt_ink & ~expl
        # ignore slivers next to offset elements, keep only pixels where nothing is drawn
        un &= st.E >= 0.06
        cc, n = ndi.label(un, structure=np.ones((3, 3), bool))
        textm = np.zeros(len(regs) + 1, bool)
        for r in regs:
            textm[r['id']] = r['cls'] == 'text'
        for j, sl in enumerate(ndi.find_objects(cc)):
            if sl is None:
                continue
            m = cc[sl] == j + 1
            area = int(m.sum())
            if area < 40:
                continue
            px = self.T[sl][m]
            key = (px[:, 0].astype(np.int64) << 16) | (px[:, 1].astype(np.int64) << 8) | px[:, 2]
            u_, c_ = np.unique(key, return_counts=True)
            kk = u_[c_.argmax()]
            col = np.array([(kk >> 16) & 255, (kk >> 8) & 255, kk & 255])
            ls = lab[sl][m]
            tf = float(textm[np.clip(ls, 0, len(regs))].mean()) if len(ls) else 0.0
            bb = (sl[1].start, sl[0].start, sl[1].stop - 1, sl[0].stop - 1)
            full = np.zeros_like(un); full[sl] = m
            th = float(2 * ndi.distance_transform_edt(np.pad(m, 1))[1:-1, 1:-1].max())
            bw, bh = bb[2] - bb[0] + 1, bb[3] - bb[1] + 1
            missing.append({'id': len(missing), 'mask': full, 'bbox': bb, 'area': area, 'colour': col,
                            'cls': 'text' if tf >= 0.5 else 'graphic', 'thick': th, 'fill_ratio': area / float(bw * bh)})
        spurious = []
        for k in st.vis:
            if k in pairs:
                continue
            m = st.ids == k
            if m.sum() < 15:
                continue
            sup = float((st.E[m] <= 0.06).mean())
            if sup < 0.3:
                spurious.append(k)
        # fragments = several elements inside one target region
        own = {}
        for k in st.vis:
            m = st.ids == k
            n = int(m.sum())
            if n < 10:
                continue
            ls = lab[m]; ls = ls[ls >= 0]
            if not len(ls):
                continue
            c = np.bincount(ls); r = int(c.argmax())
            if c[r] >= 0.8 * n:
                own.setdefault(r, []).append(k)
        frags = [ks for r, ks in own.items() if len(ks) >= 2]
        return {'f1': f1, 'pairs': pairs, 'geo': geo, 'missing': missing, 'spurious': spurious, 'fragments': frags}

    def window(self, bb, pad):
        x0, y0, x1, y1 = bb
        return max(0, x0 - pad), max(0, y0 - pad), min(self.w - 1, x1 + pad), min(self.h - 1, y1 + pad)

    def fit_geometry(self, st, k):
        """Returns dict(dx, dy, sx, sy, cx, cy, err0, err1) in px, or None."""
        doc = st.doc
        tag = st.an['elems'][k]['tag']
        S = doc.render_variant(self.w, self.h, self.W0, self.H0, only={k})
        B = doc.render_variant(self.w, self.h, self.W0, self.H0, hide={k})
        if S is None or B is None:
            return None
        bb = _bbox(S[..., 3] > 0)
        if bb is None:
            return None
        R = self.R
        win = self.window(bb, R + 6)
        x0, y0, x1, y1 = win
        sl = (slice(y0, y1 + 1), slice(x0, x1 + 1))
        Sp = _premul(S[sl])
        hh, ww = Sp.shape[:2]
        Spad = np.pad(Sp, ((3 * R + 16, 3 * R + 16), (3 * R + 16, 3 * R + 16), (0, 0)))
        Bw = _premul(B[sl]); Bc = Bw[..., :3] + 255.0 * (1 - Bw[..., 3:4])
        T = self.T[sl].astype(np.float32)
        occ = (st.ids[sl] > k)  # later elements stay on top
        has_occ = bool(occ.any())
        Rcur = st.R[sl].astype(np.float32)
        cx, cy = (bb[0] + bb[2]) / 2.0 - x0, (bb[1] + bb[3]) / 2.0 - y0
        bw, bh = bb[2] - bb[0] + 1, bb[3] - bb[1] + 1
        thin_x, thin_y = bw <= 6, bh <= 6
        P = 3 * R + 16

        Bc2, T2, occ2, Rcur2 = Bc[::2, ::2], T[::2, ::2], occ[::2, ::2], Rcur[::2, ::2]

        def comp(dx, dy, sx, sy, s=1):
            if sx == 1 and sy == 1 and float(dx).is_integer() and float(dy).is_integer():
                dx, dy = int(dx), int(dy)
                M = Spad[P - dy:P - dy + hh:s, P - dx:P - dx + ww:s]
            else:
                mat = np.array([1.0 / sy, 1.0 / sx, 1.0])
                off = np.array([cy - (cy + dy) / sy, cx - (cx + dx) / sx, 0.0])
                M = ndi.affine_transform(Sp, mat, offset=off, order=0, mode='constant', cval=0.0)
            Bx, Ox, Rx = (Bc, occ, Rcur) if s == 1 else (Bc2, occ2, Rcur2)
            out = M[..., :3] + Bx * (1 - M[..., 3:4])
            if has_occ:
                out = np.where(Ox[..., None], Rx, out)
            return out

        def err(dx, dy, sx=1.0, sy=1.0, s=1):
            Tx = T if s == 1 else T2
            return float(np.abs(comp(dx, dy, sx, sy, s) - Tx).mean() / 255.0)
        e0 = err(0, 0)
        best = (e0, 0, 0, 1.0, 1.0)
        step = max(2, R // 6)
        cb = (err(0, 0, s=2), 0, 0)
        for dy in range(-R, R + 1, step):
            for dx in range(-R, R + 1, step):
                e = err(dx, dy, s=2)
                if e < cb[0] - 1e-6:
                    cb = (e, dx, dy)
        if (cb[1], cb[2]) != (0, 0):
            e = err(cb[1], cb[2])
            if e < best[0] - 1e-6:
                best = (e, cb[1], cb[2], 1.0, 1.0)
        for _ in range(2):
            _e, bx, by, _sx, _sy = best
            for dy in range(by - step + 1, by + step):
                for dx in range(bx - step + 1, bx + step):
                    if (dx, dy) == (bx, by):
                        continue
                    e = err(dx, dy)
                    if e < best[0] - 1e-6:
                        best = (e, dx, dy, 1.0, 1.0)
        e, dx, dy, sx, sy = best
        if tag == 'text':
            for s in (0.8, 0.85, 0.9, 0.95, 1.05, 1.1, 1.15, 1.2, 1.25):
                e2 = err(dx, dy, s, s)
                if e2 < best[0] - 1e-6:
                    best = (e2, dx, dy, s, s)
            e, dx, dy, sx, sy = best
            if sx != 1.0:
                for s in (sx - 0.025, sx + 0.025):
                    e2 = err(dx, dy, s, s)
                    if e2 < best[0] - 1e-6:
                        best = (e2, dx, dy, s, s)
                e, dx, dy, sx, sy = best
                for ddy in (-1, 0, 1):
                    for ddx in (-1, 0, 1):
                        e2 = err(dx + ddx, dy + ddy, sx, sy)
                        if e2 < best[0] - 1e-6:
                            best = (e2, dx + ddx, dy + ddy, sx, sy)
        elif tag not in ('use',):
            L, Rr = cx - bw / 2 + dx, cx + bw / 2 + dx
            Tt, Bt = cy - bh / 2 + dy, cy + bh / 2 + dy
            for edge in ('l', 'r', 't', 'b'):
                if edge in 'lr' and thin_x or edge in 'tb' and thin_y:
                    continue
                offs = sorted(set(list(range(-R, R + 1, 3)) + [-2, -1, 1, 2]) - {0})
                for o in offs:
                    l2, r2, t2, b2 = L, Rr, Tt, Bt
                    if edge == 'l': l2 += o
                    if edge == 'r': r2 += o
                    if edge == 't': t2 += o
                    if edge == 'b': b2 += o
                    sx2, sy2 = (r2 - l2) / bw, (b2 - t2) / bh
                    if sx2 < 0.5 or sy2 < 0.5:
                        continue
                    dx2, dy2 = (l2 + r2) / 2 - cx, (t2 + b2) / 2 - cy
                    e2 = err(dx2, dy2, sx2, sy2)
                    if e2 < best[0] - 1e-6:
                        best = (e2, dx2, dy2, sx2, sy2)
                e, dx, dy, sx, sy = best
                L, Rr = cx - bw * sx / 2 + dx, cx + bw * sx / 2 + dx
                Tt, Bt = cy - bh * sy / 2 + dy, cy + bh * sy / 2 + dy
            for edge in ('l', 'r', 't', 'b'):
                if edge in 'lr' and thin_x or edge in 'tb' and thin_y:
                    continue
                for o in (-2, -1, 1, 2):
                    l2, r2, t2, b2 = L, Rr, Tt, Bt
                    if edge == 'l': l2 += o
                    if edge == 'r': r2 += o
                    if edge == 't': t2 += o
                    if edge == 'b': b2 += o
                    sx2, sy2 = (r2 - l2) / bw, (b2 - t2) / bh
                    if sx2 < 0.5 or sy2 < 0.5:
                        continue
                    e2 = err((l2 + r2) / 2 - cx, (t2 + b2) / 2 - cy, sx2, sy2)
                    if e2 < best[0] - 1e-6:
                        best = (e2, (l2 + r2) / 2 - cx, (t2 + b2) / 2 - cy, sx2, sy2)
                e, dx, dy, sx, sy = best
                L, Rr = cx - bw * sx / 2 + dx, cx + bw * sx / 2 + dx
                Tt, Bt = cy - bh * sy / 2 + dy, cy + bh * sy / 2 + dy
        e1, dx, dy, sx, sy = best
        return {'dx': dx, 'dy': dy, 'sx': sx, 'sy': sy, 'cx': cx + x0, 'cy': cy + y0, 'err0': e0, 'err1': e1,
                'S': S, 'B': B, 'bb': bb}

    def measure_colours(self, st, k, fit):
        """Input color of k's fill and stroke by least squares on the render. Returns {'fill': rgb, 'fill_res': ...}."""
        doc = st.doc
        B = fit['B']
        Bc = B[..., :3].astype(np.float32) * (B[..., 3:4] / 255.0) + 255.0 * (1 - B[..., 3:4] / 255.0)
        dx, dy = int(round(fit['dx'])), int(round(fit['dy']))
        occ = st.ids > k
        x0, y0, x1, y1 = self.window(fit['bb'], abs(dx) + abs(dy) + 3)
        sl = (slice(y0, y1 + 1), slice(x0, x1 + 1))
        out = {}
        for part in ('fill', 'stroke'):
            cur = doc.value(k, part, 'black' if part == 'fill' else None)
            if C.parse_colour(cur) is None:
                continue
            outs = []
            for col in ('#000000', '#ffffff'):
                pnt = (col, 'none') if part == 'fill' else ('none', col)
                S = doc.render_variant(self.w, self.h, self.W0, self.H0, only={k}, paint={k: pnt})
                if S is None:
                    break
                if dx or dy:
                    S = np.roll(np.roll(S, dy, 0), dx, 1)
                a = S[..., 3:4].astype(np.float32) / 255.0
                outs.append(S[..., :3].astype(np.float32) * a + Bc * (1 - a))
            if len(outs) < 2:
                continue
            ob, ow = outs[0][sl], outs[1][sl]
            dlt = ow - ob
            m = (np.abs(dlt).sum(-1) > 60) & ~occ[sl]
            if m.sum() < 6:
                continue
            Tm = self.T[sl].astype(np.float32)[m]; obm, dm = ob[m], dlt[m]
            c = np.clip((((Tm - obm) * dm).sum(0) / np.maximum((dm ** 2).sum(0), 1e-6)) * 255.0, 0, 255)
            pred = obm + dm * c[None] / 255.0
            res = float(np.abs(pred - Tm).mean() / 255.0)
            if res > 0.08:
                continue
            c = np.round(c).astype(int)
            pal = self.seg['palette']
            dp = C.delta_e(c[None].astype(float), pal.astype(float))
            if dp.min() <= 5:
                c = pal[int(dp.argmin())].astype(int)       # snap to an input palette color
            out[part] = c
            out[part + '_res'] = res
            out[part + '_n'] = int(m.sum())
        return out

    def stroke_thickness(self, st, k, fit, colour):
        """Returns (render, input) stroke thickness in px."""
        doc = st.doc
        Fk = doc.render_variant(self.w, self.h, self.W0, self.H0, only={k}, paint={k: ('none', None)})
        if Fk is None:
            return None
        sm = Fk[..., 3] >= 128
        if sm.sum() < 20:
            return None
        from skimage.morphology import skeletonize
        sk = skeletonize(sm)
        dto = ndi.distance_transform_edt(np.pad(sm, 1))[1:-1, 1:-1]
        to = 2 * float(np.median(dto[sk])) if sk.any() else None
        dx, dy = int(round(fit['dx'])), int(round(fit['dy']))
        sk2 = ndi.shift(sk, (dy, dx), order=0, mode='constant', cval=False)
        if not hasattr(self, 'Tlab'):
            self.Tlab = C.rgb2lab(self.T.reshape(-1, 3)).reshape(self.h, self.w, 3)
        tm = np.linalg.norm(self.Tlab - C.rgb2lab(np.asarray(colour, float)[None])[0], axis=-1) <= 25
        dtt = ndi.distance_transform_edt(np.pad(tm, 1))[1:-1, 1:-1]
        on = sk2 & tm
        if on.sum() < 0.5 * max(sk2.sum(), 1):
            return None
        tt = 2 * float(np.median(dtt[on]))
        return to, tt

    def candidates(self, st, corr):
        doc = st.doc
        cands = []
        order = sorted(st.vis, key=lambda k: -float(st.E[st.ids == k].sum()))[:self.max_elems]
        for k in order:
            i = doc.leaf_node[k]
            if i is None:
                continue
            bb = st.bbox.get(k)
            if bb is None:
                continue
            win = self.window(bb, 3)
            if float(st.E[win[1]:win[3] + 1, win[0]:win[2] + 1].mean()) < 0.004:
                continue
            fit = self.fit_geometry(st, k)
            if fit is None:
                continue
            tag = st.an['elems'][k]['tag']
            dx, dy, sx, sy = fit['dx'], fit['dy'], fit['sx'], fit['sy']
            if fit['err1'] < fit['err0'] - 2e-4 and (abs(dx) >= 0.5 or abs(dy) >= 0.5 or abs(sx - 1) > 0.01 or abs(sy - 1) > 0.01):
                u = 1.0 / self.sc
                dxu, dyu = round(dx * u), round(dy * u)
                if abs(sx - 1) < 0.01 and abs(sy - 1) < 0.01:
                    sx = sy = 1.0
                cands.append({'k': k, 'op': 'geom', 'args': (sx, sy, dxu, dyu, fit['cx'] * u, fit['cy'] * u),
                              'issue': 'position/size', 'pred_gain': fit['err0'] - fit['err1']})
            cols = self.measure_colours(st, k, fit)
            for part in ('fill', 'stroke'):
                if part not in cols:
                    continue
                cur = C.parse_colour(doc.value(k, part))
                if part == 'fill' and cur is None and doc.value(k, 'fill') is None:
                    cur = (0, 0, 0)
                if cur is None:
                    continue
                newc = cols[part]
                de = float(C.delta_e(np.array(cur)[None], newc[None])[0])
                if de >= 2.0:
                    if (newc == self.seg['bg']).all():
                        # never paint a part in the background color, delete it or set it to none
                        other = 'fill' if part == 'stroke' else 'stroke'
                        ov = doc.value(k, other, 'black' if other == 'fill' and tag not in ('line', 'polyline') else None)
                        if tag in ('line', 'polyline') or C.parse_colour(ov) is None:
                            cands.append({'k': k, 'op': 'delete', 'issue': 'spurious element (target shows background)'})
                        else:
                            cands.append({'k': k, 'op': 'prop', 'prop': part, 'value': 'none', 'old': C.hexc(cur),
                                          'issue': 'colour (part absent in target)', 'dE': round(de, 1)})
                    else:
                        cands.append({'k': k, 'op': 'prop', 'prop': part, 'value': C.hexc(newc), 'old': C.hexc(cur),
                                      'issue': 'colour', 'dE': round(de, 1)})
            scol = cols.get('stroke')
            if scol is not None or (tag in ('line', 'polyline', 'path') and C.parse_colour(doc.value(k, 'stroke'))):
                colour = scol if scol is not None else np.array(C.parse_colour(doc.value(k, 'stroke')))
                th = self.stroke_thickness(st, k, fit, colour)
                if th and th[0] and th[1]:
                    to, tt = th
                    swv = doc.value(k, 'stroke-width', '1')
                    m = SDoc.NUM.match(swv or '1')
                    if m and to > 0:
                        sw = float(m.group(1))
                        new = round(sw * tt / to * 2) / 2
                        if new > 0 and abs(new - sw) >= 0.5 and abs(tt - to) >= 0.9 and 0.33 <= tt / to <= 3:
                            cands.append({'k': k, 'op': 'prop', 'prop': 'stroke-width', 'value': SDoc.fnum(new),
                                          'old': swv, 'issue': 'stroke width'})
        for k in corr['spurious']:
            cands.append({'k': k, 'op': 'delete', 'issue': 'spurious element'})
        for r in corr['missing']:
            c = self.add_candidate(st, r)
            if c:
                cands.append(c)
        return cands

    def add_candidate(self, st, reg):
        """Insert a native primitive for a missing region. Text and unfittable regions are only reported."""
        rid = reg['id']
        if reg['cls'] == 'text':
            return None
        x0, y0, x1, y1 = reg['bbox']
        u = 1.0 / self.sc
        col = C.hexc(reg['colour'])
        from . import prims as PR
        f = PR.fit(reg['mask'], reg['bbox'], reg['thick'], col, u)
        if f['el'] is None:
            return None
        el, kind = f['el'], f['kind']
        # insert right after the last element under the region
        under = [k for k in st.vis if (st.bbox.get(k) and not (st.bbox[k][2] < x0 or st.bbox[k][0] > x1 or
                                                                 st.bbox[k][3] < y0 or st.bbox[k][1] > y1))]
        after = max(under) if under else None
        return {'op': 'add', 'el': el, 'after': after, 'issue': 'missing element', 'region': rid, 'kind': kind,
                'bbox': [int(v) for v in reg['bbox']], 'fit_iou': f['iou']}

    def materialise(self, st, c):
        """Returns (new text, target element set, info) or None."""
        doc = st.doc
        if c['op'] == 'geom':
            ed = doc.geom_edit(c['k'], *c['args'])
            if not ed:
                return None
            if c.get('follow'):
                fe, fol = AT.follow_edits(st, c['k'], c['args'])
                if not fe:
                    return None
                return doc.apply(ed + fe), {c['k']} | fol, {'followers': sorted(int(x) for x in fol)}
            return doc.apply(ed), {c['k']}, {}
        if c['op'] == 'prop':
            k, p = c['k'], c['prop']
            i = doc.leaf_node[k]
            site = doc.resolve(i, p)
            info = {'site': site['kind']}
            if site['kind'] == 'rule':
                info['rule'] = site['rule']['sel']; info['rule_line'] = doc.line_of(site['rule']['lo'])
            if site['kind'] != 'default' and not site['own']:
                users = doc.users_of_site(site, p)
                info['site_users'] = users
                if c.get('shared'):
                    return doc.apply([(site['span'][0], site['span'][1], c['value'].encode())]), set(users), info
            e, _s = doc.set_prop_winning(k, p, c['value'])
            info['element_override'] = site['kind'] not in ('default',) and not site['own']
            return doc.apply([e]), {k}, info
        if c['op'] == 'delete':
            return doc.apply([doc.remove_leaf(c['k'])]), {c['k']}, {}
        if c['op'] == 'add':
            if c['after'] is None or c['after'] >= len(doc.els):
                # before the first drawable after a full-canvas background, else first
                pos = doc.els[0][0] if doc.els else doc.seg[1] - 6
                if doc.els and st.an['elems'][0]['bg']:
                    pos = doc.els[0][1]
            else:
                pos = doc.els[c['after']][1]
            ind = b'\n  '
            return doc.apply([(pos, pos, ind + c['el'].encode())]), {'new'}, {}
        return None

    def attempt(self, st, c):
        """Apply and verify a candidate, retrying a geometry patch once with attached connectors moved along."""
        m = self.materialise(st, c)
        if m is None:
            return None
        new, tset, info = m
        ok, rec, st1 = self.verify(st, new, tset, c['op'])
        if not ok and rec.get('why') == 'attachment' and c['op'] == 'geom' and not c.get('follow'):
            k = c['k']
            if all(b['element'] == k for b in rec['broken_attachments']):
                c2 = dict(c, follow=True)
                m2 = self.materialise(st, c2)
                if m2 is not None:
                    new2, tset2, info2 = m2
                    ok2, rec2, st12 = self.verify(st, new2, tset2, 'geom')
                    rec2['retry_of_attachment_failure'] = True
                    if ok2:
                        return ok2, rec2, st12, new2, tset2, info2, c2
        return ok, rec, st1, new, tset, info, c

    def verify(self, st, new_text, tset, op):
        """Re-render and accept only if local and global error drop, nothing else changes,
        no connector attachment breaks and LPIPS does not rise. Returns (ok, record)."""
        st1 = State(self, new_text)
        if not st1.ok:
            return False, {'why': 'render failed'}, None
        n0, n1 = len(st.an['elems']), len(st1.an['elems'])
        if op == 'delete':
            (kd,) = tuple(tset)
            mp = {j: (j - (j > kd)) for j in range(n0) if j != kd}
        elif op == 'add':
            if n1 != n0 + 1:
                return False, {'why': 'index'}, None
            ins = n0
            for j in range(n0):
                if st.doc.b[st.doc.els[j][0]:st.doc.els[j][1]] != st1.doc.b[st1.doc.els[j][0]:st1.doc.els[j][1]]:
                    ins = j; break
            mp = {j: j + (j >= ins) for j in range(n0)}
            tset = {ins}
        else:
            if n1 != n0:
                return False, {'why': 'element count changed'}, None
            mp = {j: j for j in range(n0)}
        F = np.zeros_like(st.ids, bool)
        for k in tset:
            if op != 'add' and k in mp or op == 'delete':
                F |= st.ids == k
            if op != 'delete':
                F |= st1.ids == (k if op == 'add' else mp[k])
        F = ndi.binary_dilation(F, iterations=3)
        bbF = _bbox(F)
        if bbF is None:
            return False, {'why': 'empty footprint'}, None
        # every other element must stay unchanged outside the footprint
        side = []
        dR = np.abs(st.R.astype(np.int16) - st1.R.astype(np.int16)).max(-1)
        for j in st.vis:
            if j in tset and op != 'add':
                continue
            m = (st.ids == j) & ~F
            if not m.any():
                continue
            ch = float((dR[m] > 24).mean())
            own = float((st1.ids[m] == mp.get(j, -9)).mean())
            if ch > 0.005 or own < 0.99:
                side.append({'element': int(j), 'line': st.doc.line(j), 'changed_px': int((dR[m] > 24).sum())})
        win = self.window(bbF, 2)
        x0, y0, x1, y1 = win
        el0 = float(st.E[y0:y1 + 1, x0:x1 + 1].mean()); el1 = float(st1.E[y0:y1 + 1, x0:x1 + 1].mean())
        rec = {'d_local_err': round(el1 - el0, 5), 'd_l1': round(st1.l1 - st.l1, 6), 'side_effects': side}
        ok = (el1 < el0 - 1e-5) and (st1.l1 < st.l1) and not side
        if ok:
            removed = set(tset) if op == 'delete' else set()
            br = AT.check(st, st1, mp, removed)
            if br:
                rec['broken_attachments'] = [{'connector_line': st.doc.line(a), 'end': e_, 'element_line': st.doc.line(j),
                                              'connector': int(a), 'element': int(j)} for a, e_, j in br]
                rec['why'] = 'attachment'
                ok = False
        if ok:
            rec['d_lpips'] = round(st1.lp - st.lp, 5)
            ok = st1.lp <= st.lp + 1e-6
        else:
            rec['d_lpips'] = None
        if not ok and 'why' not in rec:
            rec['why'] = 'side effects' if side else ('no improvement')
        return ok, rec, st1

    def shared_variants(self, st, cands):
        """Also propose one edit at a shared CSS rule or group when its users agree on the new value."""
        doc = st.doc
        by_site = {}
        for c in cands:
            if c['op'] != 'prop' or c['issue'].startswith('colour (part'):
                continue
            i = doc.leaf_node[c['k']]
            site = doc.resolve(i, c['prop'])
            if site['kind'] == 'default' or site['own']:
                continue
            key = (c['prop'], site['kind'], site['span'])
            by_site.setdefault(key, (site, []))[1].append(c)
        out = list(cands)
        for (p, kind, span), (site, cs) in by_site.items():
            users = set(doc.users_of_site(site, p)) & set(st.vis)
            have = {c['k']: c for c in cs}
            if len(users) < 2 or len(have) < max(2, 0.5 * len(users)):
                continue
            vals = [C.parse_colour(have[u]['value']) if p != 'stroke-width' else float(have[u]['value']) for u in have]
            if p == 'stroke-width':
                same = max(vals) - min(vals) < 1e-6
            elif any(v is None for v in vals):
                same = all(v is None for v in vals)
            else:
                same = max(float(C.delta_e(np.array(vals[0])[None], np.array(v)[None])[0]) for v in vals) < 6
            if not same:
                continue
            c0 = dict(have[min(have)]); c0['shared'] = True
            if p != 'stroke-width' and vals[0] is not None:
                from collections import Counter
                c0['value'] = Counter(have[u]['value'] for u in have).most_common(1)[0][0]
            out.append(c0)
        return out

    def final_findings(self, st, corr):
        """Missing text lines and missing graphics, with position in user units, color and size."""
        lab = self.seg['lab']; regs = self.seg['regions']
        u = 1.0 / self.sc
        text_bbs = [st.bbox[k] for k in st.vis if st.an['elems'][k]['cls'] == 'text' and k in st.bbox]
        byreg = {}
        out = []
        for mb in corr['missing']:
            if mb['cls'] != 'text':
                if mb['area'] >= 150:
                    x0, y0, x1, y1 = mb['bbox']
                    out.append({'issue': 'missing graphic', 'bbox_units': [round(v * u, 1) for v in mb['bbox']],
                                'colour': C.hexc(mb['colour']), 'area_px': int(mb['area']),
                                'text': 'target has a %s graphic no code draws at x %.0f-%.0f, y %.0f-%.0f (%d px) that no native '
                                        'primitive reproduces -- draw it' % (C.hexc(mb['colour']), x0 * u, (x1 + 1) * u, y0 * u, (y1 + 1) * u, mb['area'])})
                continue
            ls = lab[mb['mask']]; ls = ls[ls >= 0]
            if not len(ls):
                continue
            byreg.setdefault(int(np.bincount(ls).argmax()), []).append(mb)
        for r, mbs in byreg.items():
            R = regs[r]
            bb = R['bbox']
            if any(not (tb[2] < bb[0] - 2 or tb[0] > bb[2] + 2 or tb[3] < bb[1] - 2 or tb[1] > bb[3] + 2) for tb in text_bbs):
                continue
            un = sum(m['area'] for m in mbs)
            if un < 0.3 * R['area'] or R['cls'] != 'text':
                continue
            x0, y0, x1, y1 = bb
            gh = (y1 - y0 + 1)
            out.append({'issue': 'missing text', 'bbox_units': [round(v * u, 1) for v in (x0, y0, x1 + 1, y1 + 1)],
                        'colour': C.hexc(R['colour']), 'glyph_height_units': round(gh * u, 1),
                        'font_size_est_units': round(gh * u / 0.8, 1),
                        'text': 'target has text no code draws at x %.0f-%.0f, y %.0f-%.0f (colour %s, ink height ~%.0f, '
                                'font-size ~%.0f if one line) -- add a <text> there (content must be read from the image)' % (
                                    x0 * u, (x1 + 1) * u, y0 * u, (y1 + 1) * u, C.hexc(R['colour']), gh * u, gh * u / 0.8)})
        return out

    def summary_line(self, st, c, new, info):
        doc = st.doc
        if c['op'] == 'geom':
            k = c['k']
            ch = attr_changes(st.text, new)
            s = 'line %d <%s>: %s' % (doc.line(k), st.an['elems'][k]['tag'], ', '.join(ch) or 'geometry')
            if info.get('followers'):
                s += '  [+ end points of %d attached connector(s) (lines %s) moved with it, so they stay attached]' % (
                    len(info['followers']), ','.join(str(doc.line(m)) for m in info['followers']))
            return s
        if c['op'] == 'prop':
            k = c['k']
            s = 'line %d <%s>: %s %s -> %s' % (doc.line(k), st.an['elems'][k]['tag'], c['prop'], c.get('old'), c['value'])
            if c.get('shared'):
                s += '  [edited the shared %s at line %d; affects %d elements]' % (
                    'rule ' + info.get('rule', '') if info.get('site') == 'rule' else info.get('site'),
                    info.get('rule_line', 0), len(info.get('site_users', [])))
            elif info.get('element_override'):
                s += '  [value came from %s%s shared by %d elements; overridden on the element with style= so it wins the cascade]' % (
                    info.get('site'), (' ' + info['rule'] + ' (line %d)' % info['rule_line']) if info.get('rule') else '',
                    len(info.get('site_users', [])))
            return s
        if c['op'] == 'delete':
            return 'line %d <%s>: delete (no support in the target)' % (doc.line(c['k']), st.an['elems'][c['k']]['tag'])
        if c['op'] == 'add':
            return 'insert %s (target region at px %s has no code)' % (c['el'][:90], c['bbox'])
        return c.get('issue', '')


ATTRV = re.compile(r'([\w:-]+)="([^"]*)"')


def attr_changes(a, b):
    """Summarize changed attributes, e.g. 'x 112->115, width 40->42'."""
    out = []
    al, bl = a.splitlines(), b.splitlines()
    sm = difflib.SequenceMatcher(None, al, bl, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag != 'replace':
            continue
        A = dict(ATTRV.findall(' '.join(al[i1:i2]))); B = dict(ATTRV.findall(' '.join(bl[j1:j2])))
        for k in B:
            if k in A and A[k] != B[k]:
                va, vb = A[k], B[k]
                if len(va) > 40:
                    va, vb = va[:18] + '...', vb[:18] + '...'
                out.append('%s %s->%s' % (k, va, vb))
            elif k not in A:
                out.append('+%s="%s"' % (k, B[k][:30]))
    return out
