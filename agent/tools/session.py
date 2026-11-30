"""Agent-facing tools on one work dir (input.png + program.svg), CPU only.

Generic tools: render, compare, pixel_diff. Attribution tools: who_draws, fit, findings.
Coordinates are input pixels, and 1 px = 1 user unit unless a transform is in the way."""
import os
import hashlib
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi
from ragrpo.trace import svg as D
from . import common as C
from . import attrib as A
from . import svgdoc as SDoc
from . import findings as F


def _font(sz=14):
    try:
        return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', sz)
    except Exception:
        return ImageFont.load_default()


def _png(arr, path):
    Image.fromarray(np.asarray(arr, np.uint8)).save(path)
    return path


class Session:
    """Tools on one work dir. Methods return the text the agent reads, plus an image path for image tools."""

    def __init__(self, workdir, img=None):
        self.wd = workdir
        self.img = img or os.path.join(workdir, 'input.png')
        self._tool = None
        self.T, self.W0, self.H0, self.sc = C.load_target(self.img)
        self.h, self.w = self.T.shape[:2]
        self.cache = {}

    @property
    def tool(self):
        if self._tool is None:
            self._tool = A.Tool(self.img)
        return self._tool

    def read(self, path='program.svg'):
        p = path if os.path.isabs(path) else os.path.join(self.wd, path)
        return open(p, encoding='utf-8', errors='replace').read()

    def state(self, text):
        h = hashlib.md5(text.encode('utf-8', 'replace')).hexdigest()
        if h not in self.cache:
            self.cache = {k: v for k, v in list(self.cache.items())[-6:]}
            self.cache[h] = A.State(self.tool, text)
        return self.cache[h]

    def quick_render(self, text):
        an = D.analyse(text, self.w, self.h, (self.W0, self.H0))
        return an

    def _render_info(self, an, text):
        if not an.get('ok'):
            why = an.get('why')
            msg = 'RENDER FAILED: %s' % why
            if an.get('err_byte') is not None:
                ln = text.encode()[:an['err_byte']].count(b'\n') + 1
                msg += ' (XML error near line %d)' % ln
            return msg
        E = np.abs(an['render'].astype(np.int16) - self.T.astype(np.int16)).sum(-1) / 765.0
        return 'rendered %dx%d (viewBox forced to 0 0 %d %d); mean abs pixel error vs input (L1) %.4f' % (
            self.W0, self.H0, self.W0, self.H0, float(E.mean()))

    def render(self, path='program.svg', out='render.png'):
        text = self.read(path)
        an = self.quick_render(text)
        info = self._render_info(an, text)
        if not an.get('ok'):
            return info, None
        fn = _png(an['render'], os.path.join(self.wd, out))
        return info + '; saved %s' % os.path.basename(fn), fn

    def compare(self, path='program.svg', out='compare.png'):
        text = self.read(path)
        an = self.quick_render(text)
        info = self._render_info(an, text)
        R = an['render'] if an.get('ok') else np.full_like(self.T, 255)
        gap = 12
        H = self.h + 22
        canvas = Image.new('RGB', (2 * self.w + gap, H), (200, 200, 200))
        canvas.paste(Image.fromarray(self.T), (0, 22)); canvas.paste(Image.fromarray(R), (self.w + gap, 22))
        d = ImageDraw.Draw(canvas)
        d.text((4, 3), 'INPUT (target)', fill=(0, 0, 0), font=_font(14))
        d.text((self.w + gap + 4, 3), 'RENDER of %s' % os.path.basename(path), fill=(0, 0, 0), font=_font(14))
        fn = os.path.join(self.wd, out); canvas.save(fn)
        return info + '; side-by-side saved %s (left = input, right = render)' % os.path.basename(fn), fn

    def pixel_diff(self, path='program.svg', out='diff.png', max_boxes=15):
        text = self.read(path)
        an = self.quick_render(text)
        info = self._render_info(an, text)
        if not an.get('ok'):
            return info, None
        R = an['render']
        E = np.abs(R.astype(np.int16) - self.T.astype(np.int16)).sum(-1) / 765.0
        lp = C.lpips_alex(R, self.T)
        bgc = np.array(self.tool.seg['bg']) if self._tool is not None else _mode_border(self.T)
        isbgT = np.abs(self.T.astype(int) - bgc).sum(-1) < 30
        isbgR = np.abs(R.astype(int) - bgc).sum(-1) < 30
        M = E > 0.08
        Md = ndi.binary_dilation(M, iterations=2)
        cc, n = ndi.label(Md)
        boxes = []
        for j, sl in enumerate(ndi.find_objects(cc)):
            if sl is None:
                continue
            m = (cc[sl] == j + 1) & M[sl]
            a = int(m.sum())
            if a < 15:
                continue
            tb, rb = isbgT[sl][m], isbgR[sl][m]
            miss = float((~tb & rb).mean()); extra = float((tb & ~rb).mean())
            kind = 'input has ink, render is blank' if miss > 0.6 else ('render has ink, input is blank' if extra > 0.6 else
                    ('both have ink but differ' if miss + extra < 0.4 else 'mixed'))
            boxes.append({'x0': int(sl[1].start), 'y0': int(sl[0].start), 'x1': int(sl[1].stop), 'y1': int(sl[0].stop),
                          'px': a, 'err': float(E[sl][m].sum()), 'kind': kind})
        boxes.sort(key=lambda b: -b['err'])
        tot = float(E[M].sum()) or 1.0
        base = (255 - (255 - self.T.astype(float)) * 0.35)
        heat = base.copy()
        a = np.clip(E / 0.5, 0, 1)[..., None]
        heat = heat * (1 - a) + np.array([230, 0, 0]) * a
        im = Image.fromarray(heat.astype(np.uint8)); d = ImageDraw.Draw(im)
        for i, b in enumerate(boxes[:max_boxes]):
            d.rectangle([b['x0'] - 1, b['y0'] - 1, b['x1'], b['y1']], outline=(0, 90, 255), width=1)
            d.text((b['x0'], max(0, b['y0'] - 12)), str(i + 1), fill=(0, 90, 255), font=_font(11))
        fn = os.path.join(self.wd, out); im.save(fn)
        L = [info + '; LPIPS %.4f; %d px differ (>0.08); heatmap saved %s (faded input, red = differs, blue boxes numbered)' % (
            lp, int(M.sum()), os.path.basename(fn))]
        for i, b in enumerate(boxes[:max_boxes]):
            L.append('%d. box x %d-%d, y %d-%d: %d px differ (%.0f%% of all error): %s' % (
                i + 1, b['x0'], b['x1'], b['y0'], b['y1'], b['px'], 100 * b['err'] / tot, b['kind']))
        if len(boxes) > max_boxes:
            L.append('(+%d smaller boxes)' % (len(boxes) - max_boxes))
        return '\n'.join(L), fn

    def _elem(self, st, element=None, line=None):
        """Element index from 'e12' / 12 or a source line."""
        if element is not None:
            s = str(element).strip().lstrip('e#')
            if s.isdigit() and int(s) < len(st.an['elems']):
                return int(s)
        if line is not None:
            ks = [k for k in range(len(st.doc.els)) if st.doc.line(k) == int(line)]
            ks = [k for k in ks if k in st.vis] or ks
            if ks:
                return ks[0]
        return None

    def _desc(self, st, k):
        e = st.an['elems'][k]
        return 'e%d (line %d <%s>)' % (k, st.doc.line(k), e['tag'])

    def _sites(self, st, k):
        doc = st.doc
        i = doc.leaf_node[k]
        out = []
        if i is None:
            return out
        for p in ('fill', 'stroke', 'stroke-width', 'font-size'):
            s = doc.resolve(i, p)
            if s['kind'] == 'default':
                continue
            where = {'style': 'inline style', 'attr': 'attribute', 'rule': 'CSS rule'}[s['kind']]
            ln = doc.line_of(s['span'][0])
            txt = '%s=%s from %s at line %d' % (p, s['value'], where + (' "%s"' % s['rule']['sel'] if s['kind'] == 'rule' else ''), ln)
            if not s['own'] or s['kind'] == 'rule':
                us = doc.users_of_site(s, p)
                if len(us) > 1:
                    txt += ' (shared by %d elements: lines %s)' % (len(us), ','.join(str(doc.line(u)) for u in us[:8]))
                if s['kind'] == 'attr' and not s['own']:
                    txt += ' (inherited from a parent <%s>)' % doc.nodes[s['node']]['tagname']
            out.append(txt)
        return out

    def who_draws(self, x, y, path='program.svg'):
        """Element, code line and style sites that draw pixel (x, y), plus the input region there."""
        st = self.state(self.read(path))
        if not st.ok:
            return 'program does not render: %s' % st.an.get('why')
        xi, yi = int(round(float(x) * self.sc)), int(round(float(y) * self.sc))
        if not (0 <= xi < self.w and 0 <= yi < self.h):
            return 'point (%s,%s) is outside the %dx%d canvas' % (x, y, self.W0, self.H0)
        L = []
        tc = C.hexc(self.T[yi, xi]); rc = C.hexc(st.R[yi, xi])
        L.append('pixel (%d,%d): input %s, render %s' % (xi, yi, tc, rc))
        k = int(st.ids[yi, xi])
        if k >= 0 and st.an['elems'][k]['bg']:
            L.append('top element here is the full-canvas background (line %d)' % st.doc.line(k)); k = -1
        near = st.ids[max(0, yi - 3):yi + 4, max(0, xi - 3):xi + 4]
        ks = [int(v) for v in np.unique(near) if v >= 0 and not st.an['elems'][int(v)]['bg']]
        if k < 0 and not ks:
            L.append('no element draws within 3 px of this point (the render is background here)')
        if k >= 0:
            ks = [k] + [j for j in ks if j != k]
        for j in ks[:4]:
            bb = st.bbox.get(j)
            L.append(('drawn by ' if j == k else 'nearby: ') + self._desc(st, j) + ': %s' % st.doc.snippet(j, 160) +
                     ('  bbox x %d-%d, y %d-%d' % (bb[0] / self.sc, (bb[2] + 1) / self.sc, bb[1] / self.sc, (bb[3] + 1) / self.sc) if bb else ''))
            for s in self._sites(st, j):
                L.append('    ' + s)
        lab = self.tool.seg['lab']
        r = int(lab[yi, xi])
        if r >= 0:
            R = self.tool.seg['regions'][r]
            x0, y0, x1, y1 = R['bbox']
            L.append('input region here: %s %s, bbox x %d-%d, y %d-%d (%d px)' % (
                R['cls'], C.hexc(R['colour']), x0 / self.sc, (x1 + 1) / self.sc, y0 / self.sc, (y1 + 1) / self.sc, R['area']))
        return '\n'.join(L)

    def fit(self, element=None, line=None, path='program.svg'):
        """Best-fit geometry, colors and stroke width of one element as native attribute values."""
        st = self.state(self.read(path))
        if not st.ok:
            return 'program does not render: %s' % st.an.get('why')
        k = self._elem(st, element, line)
        if k is None or k not in st.vis:
            return 'no visible element %s' % (element if element is not None else 'at line %s' % line)
        tool = self.tool
        doc = st.doc
        tag = st.an['elems'][k]['tag']
        L = [self._desc(st, k) + ': ' + doc.snippet(k, 200)]
        bb = st.bbox.get(k)
        if bb:
            L.append('rendered bbox x %d-%d, y %d-%d' % (bb[0] / self.sc, (bb[2] + 1) / self.sc, bb[1] / self.sc, (bb[3] + 1) / self.sc))
        fit = tool.fit_geometry(st, k)
        if fit is None:
            L.append('cannot fit geometry for this element')
            return '\n'.join(L)
        u = 1.0 / self.sc
        dx, dy, sx, sy = fit['dx'], fit['dy'], fit['sx'], fit['sy']
        moved = fit['err1'] < fit['err0'] - 2e-4 and (abs(dx) >= 0.5 or abs(dy) >= 0.5 or abs(sx - 1) > 0.01 or abs(sy - 1) > 0.01)
        conf = 'good' if fit['err1'] < 0.02 else ('fair' if fit['err1'] < 0.05 else 'poor (shape itself differs; a move/resize cannot explain the input)')
        if moved:
            ed = doc.geom_edit(k, sx if abs(sx - 1) >= 0.01 else 1.0, sy if abs(sy - 1) >= 0.01 else 1.0, round(dx * u), round(dy * u), fit['cx'] * u, fit['cy'] * u)
            ch = A.attr_changes(st.text, doc.apply(ed)) if ed else []
            L.append('geometry: best fit to the input moves it by (%+.0f, %+.0f) px, scale x %.3f y %.3f -> set %s '
                     '(local error %.4f -> %.4f, fit %s)' % (dx * u, dy * u, sx, sy, ', '.join(ch) or '(not editable natively)',
                                                          fit['err0'], fit['err1'], conf))
        else:
            L.append('geometry: already at the best position/size found (local error %.4f, fit %s)' % (fit['err0'], conf))
        if tag == 'text':
            te = F.text_extent(tool, st, k)
            if te:
                ib, rb = te
                wi, wr = ib[2] - ib[0] + 1, rb[2] - rb[0] + 1
                hi, hr = ib[3] - ib[1] + 1, rb[3] - rb[1] + 1
                fsv = doc.value(k, 'font-size', '16')
                mfs = SDoc.NUM.match(fsv or '16')
                sug = ''
                if mfs and abs(wi / wr - 1) > 0.04:
                    sug = ' -> font-size ~%s if the words are the same (or a different font-family / weight)' % SDoc.fnum(round(float(mfs.group(1)) * wi / wr * 2) / 2)
                L.append('text ink: input x %d-%d, y %d-%d (%d x %d px); render x %d-%d, y %d-%d (%d x %d px): width ratio %.2f, height ratio %.2f%s' % (
                    ib[0] * u, (ib[2] + 1) * u, ib[1] * u, (ib[3] + 1) * u, wi * u, hi * u, rb[0] * u, (rb[2] + 1) * u, rb[1] * u, (rb[3] + 1) * u,
                    wr * u, hr * u, wi / wr, hi / hr, sug))
        cols = tool.measure_colours(st, k, fit)
        for part in ('fill', 'stroke'):
            cur = doc.value(k, part, 'black' if part == 'fill' else None)
            if part == 'fill' and tag in ('line', 'polyline') and part not in cols:
                continue
            if part in cols:
                newc = cols[part]
                cc = C.parse_colour(cur)
                de = float(C.delta_e(np.array(cc)[None], newc[None])[0]) if cc is not None else None
                ok = de is not None and de < 2
                L.append('%s: code %s, input %s%s (fit residual %.3f over %d px)' % (
                    part, cur, C.hexc(newc), '  (matches)' if ok else '  (dE %.1f -> set %s=%s)' % (de or 0, part, C.hexc(newc)),
                    cols[part + '_res'], cols[part + '_n']))
            elif C.parse_colour(cur) is not None:
                L.append('%s: code %s; input colour not measurable here (occluded, or not one flat colour)' % (part, cur))
        scol = cols.get('stroke')
        if scol is not None or (tag in ('line', 'polyline', 'path') and C.parse_colour(doc.value(k, 'stroke'))):
            colour = scol if scol is not None else np.array(C.parse_colour(doc.value(k, 'stroke')))
            th = tool.stroke_thickness(st, k, fit, colour)
            if th and th[0] and th[1]:
                swv = doc.value(k, 'stroke-width', '1')
                m = SDoc.NUM.match(swv or '1')
                if m:
                    sw = float(m.group(1)); new = round(sw * th[1] / th[0] * 2) / 2
                    L.append('stroke-width: code %s (renders %.1f px thick), input stroke %.1f px thick%s' % (
                        swv, th[0], th[1], '' if abs(new - sw) < 0.5 else ' -> set stroke-width=%s' % SDoc.fnum(new)))
        for s in self._sites(st, k):
            L.append('site: ' + s)
        return '\n'.join(L)

    def findings(self, path='program.svg', timeout_s=150, max_items=14, as_json=False):
        """Findings report: verified edits first, then remaining problems by pixel error."""
        text = self.read(path)
        st = self.state(text)
        if not st.ok:
            return 'program does not render: %s' % st.an.get('why')
        items = F.tier2(self.tool, st, timeout_s)
        items = F.order_items(items)
        self.last_items = items
        if as_json:
            return items
        return F.format_tier2(items, st, max_items)


def _mode_border(T):
    b = np.concatenate([T[0], T[-1], T[:, 0], T[:, -1]])
    key = (b[:, 0].astype(int) << 16) | (b[:, 1].astype(int) << 8) | b[:, 2]
    u, c = np.unique(key, return_counts=True)
    k = u[c.argmax()]
    return np.array([(k >> 16) & 255, (k >> 8) & 255, k & 255])
