"""Byte-level model of an SVG program for the attribution tools.

Leaf elements share indices with the id render, so pixel -> element -> code span is direct. Property lookup follows
the real CSS cascade and returns the site that decides the value. Edits are minimal byte edits in native parameters."""
import re, difflib
import numpy as np
from lxml import etree
from ragrpo.trace import svg as D
from ragrpo.trace import svg_deps as SD

ATTR = re.compile(rb'([A-Za-z_:][\w:.-]*)\s*=\s*("([^"]*)"|\'([^\']*)\')')
DECL = re.compile(rb'([A-Za-z-]+)\s*:\s*([^;]*?)\s*(?=;|$)')
NUM = re.compile(r'^\s*(-?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*(px)?\s*$')
INHERIT = {'fill', 'stroke', 'stroke-width', 'stroke-dasharray', 'stroke-linecap', 'stroke-linejoin', 'font-family',
           'font-size', 'font-weight', 'font-style', 'text-anchor', 'dominant-baseline', 'fill-opacity', 'stroke-opacity',
           'visibility', 'letter-spacing', 'marker-end', 'marker-start', 'fill-rule'}
PAINT_PROPS = ('fill', 'stroke', 'stroke-width', 'stroke-dasharray', 'stroke-linecap', 'stroke-linejoin', 'opacity',
               'fill-opacity', 'stroke-opacity', 'font-family', 'font-size', 'font-weight', 'font-style', 'text-anchor',
               'dominant-baseline', 'letter-spacing', 'marker-end', 'marker-start', 'fill-rule')
SVGNS = 'http://www.w3.org/2000/svg'


def fnum(v, nd=2):
    s = ('%.*f' % (nd, v)).rstrip('0').rstrip('.')
    return '0' if s in ('-0', '') else s


class Doc:
    def __init__(self, text):
        self.text = text if isinstance(text, str) else text.decode('utf-8', 'replace')
        self.b = self.text.encode('utf-8')
        self.seg = D.svg_segment(self.b)
        self.ok = self.seg is not None
        if not self.ok:
            self.els, self.nodes = [], []
            return
        lo, hi = self.seg
        self.els = D.find_elements(self.b, lo, hi)
        self.nodes = SD._nodes(self.b, lo, hi)
        self.by_start = {n['start']: i for i, n in enumerate(self.nodes)}
        self.leaf_node = [self.by_start.get(s) for s, _e, _t in self.els]
        for i, n in enumerate(self.nodes):
            m = D.TAG.match(self.b, n['start'])
            off = m.start(3) if m else n['start']
            at = {}
            for a in ATTR.finditer(self.b, off, m.end(3) if m else n['tag_end']):
                g = 3 if a.group(3) is not None else 4
                at[a.group(1).decode()] = (a.group(g).decode('utf-8', 'replace'), a.start(g), a.end(g), a.start(), a.end())
            n['at'] = at
            n['tagname'] = n['name'].decode()
            n['children'] = []
        for i, n in enumerate(self.nodes):
            if n['parent'] is not None:
                self.nodes[n['parent']]['children'].append(i)
        self._rules()

    def _rules(self):
        self.rules = []
        for n in self.nodes:
            if n['name'] != b'style' or n['end'] <= n['tag_end']:
                continue
            blo, bhi = n['tag_end'], n['end']
            body = self.b[blo:bhi]
            for m in SD.RULE.finditer(body):
                sel = m.group(1)
                if sel.strip().startswith(b'@') or b'<' in sel:
                    continue
                if b'CDATA[' in sel:
                    sel = sel.split(b'CDATA[')[-1]
                comps = [SD._compound(s) for s in sel.split(b',') if s.strip()]
                dbase = blo + m.start(2)
                decls = {}
                for d in DECL.finditer(m.group(2)):
                    decls[d.group(1).decode().lower()] = (d.group(2).decode('utf-8', 'replace').strip(), dbase + d.start(2),
                                                          dbase + d.end(2), dbase + d.start(), dbase + d.end())
                a = blo + m.start(1) + (len(m.group(1)) - len(m.group(1).lstrip()))
                self.rules.append({'lo': a, 'hi': blo + m.end(), 'sel': sel.strip().decode('utf-8', 'replace'),
                                   'comps': comps, 'decls': decls, 'order': len(self.rules)})

    def line_of(self, byte):
        return self.b[:byte].count(b'\n') + 1

    def line(self, k):
        return self.line_of(self.els[k][0])

    def snippet(self, k, n=70):
        s, _e, _t = self.els[k]
        i = self.leaf_node[k]
        te = self.nodes[i]['tag_end'] if i is not None else s + n
        t = self.b[s:te].decode('utf-8', 'replace')
        return t if len(t) <= n else t[:n - 3] + '...'

    def classes(self, i):
        v = self.nodes[i]['at'].get('class')
        return set(v[0].split()) if v else set()

    def style_decls(self, i):
        """Inline style of node i as {prop: (value, vlo, vhi, dlo, dhi)}."""
        v = self.nodes[i]['at'].get('style')
        if not v:
            return {}
        out = {}
        for d in DECL.finditer(self.b, v[1], v[2]):
            out[d.group(1).decode().lower()] = (d.group(2).decode('utf-8', 'replace').strip(), d.start(2), d.end(2), d.start(), d.end())
        return out

    def rules_matching(self, i):
        n = self.nodes[i]
        tag = n['name'].split(b':')[-1]
        cls = {c.encode() for c in self.classes(i)}
        idv = n['at'].get('id')
        eid = idv[0].encode() if idv else None
        out = []
        for r in self.rules:
            best = None
            for t, c, j in r['comps']:
                if (t is None or t == tag) and c <= cls and (j is None or j == eid) and (t or c or j):
                    spec = (1 if j else 0, len(c), 1 if t else 0)
                    best = spec if best is None or spec > best else best
            if best is not None:
                out.append((best, r['order'], r))
        out.sort(key=lambda x: (x[0], x[1]))
        return [r for _s, _o, r in out]

    def resolve(self, i, prop):
        """Returns the deciding site dict(kind = style / rule / attr / default, node, value, span, own)."""
        n0 = i
        while i is not None:
            st = self.style_decls(i)
            if prop in st:
                v = st[prop]
                return {'kind': 'style', 'node': i, 'value': v[0], 'span': (v[1], v[2]), 'own': i == n0}
            rs = [r for r in self.rules_matching(i) if prop in r['decls']]
            if rs:
                r = rs[-1]; v = r['decls'][prop]
                return {'kind': 'rule', 'node': i, 'rule': r, 'value': v[0], 'span': (v[1], v[2]), 'own': False,
                        'on_leaf': i == n0}
            if prop in self.nodes[i]['at']:
                v = self.nodes[i]['at'][prop]
                return {'kind': 'attr', 'node': i, 'value': v[0], 'span': (v[1], v[2]), 'own': i == n0}
            if prop not in INHERIT:
                break
            i = self.nodes[i]['parent']
            if i is not None and self.nodes[i]['name'] == b'svg' and self.nodes[i]['parent'] is None:
                pass
        return {'kind': 'default', 'node': None, 'value': None, 'span': None, 'own': False}

    def value(self, k, prop, default=None):
        i = self.leaf_node[k]
        if i is None:
            return default
        v = self.resolve(i, prop)['value']
        return v if v is not None else default

    def users_of_site(self, site, prop):
        """Leaf indices whose prop resolves to this exact site."""
        out = []
        for k, i in enumerate(self.leaf_node):
            if i is None:
                continue
            s = self.resolve(i, prop)
            if s['span'] == site['span'] and s['kind'] == site['kind']:
                out.append(k)
        return out

    def ancestors(self, k):
        i = self.leaf_node[k]
        out = []
        p = self.nodes[i]['parent'] if i is not None else None
        while p is not None:
            out.append(p); p = self.nodes[p]['parent']
        return out

    def ctm(self, k):
        """Affine from local to root user units of leaf k."""
        i = self.leaf_node[k]
        chain = [i] + self.ancestors(k)
        M = np.eye(3)
        for j in chain:
            if j is None or (self.nodes[j]['parent'] is None and self.nodes[j]['name'] == b'svg'):
                continue
            t = self.nodes[j]['at'].get('transform')
            if t:
                M = parse_transform(t[0]) @ M
        return M

    def attr_edit(self, i, name, val):
        """Returns a (lo, hi, new bytes) edit that sets attribute name on node i."""
        n = self.nodes[i]
        v = val.encode() if isinstance(val, str) else val
        if name in n['at']:
            a = n['at'][name]
            return (a[1], a[2], v)
        m = D.TAG.match(self.b, n['start'])
        p = m.start(2) + len(m.group(2))
        return (p, p, b' ' + name.encode() + b'="' + v + b'"')

    def style_set(self, i, prop, val):
        st = self.style_decls(i)
        v = val.encode()
        if prop in st:
            return (st[prop][1], st[prop][2], v)
        a = self.nodes[i]['at'].get('style')
        if a:
            body = self.b[a[1]:a[2]].rstrip()
            sep = b'' if (not body or body.endswith(b';')) else b';'
            return (a[1] + len(body), a[1] + len(body), sep + prop.encode() + b':' + v)
        return self.attr_edit(i, 'style', prop + ':' + val)

    def set_prop_winning(self, k, prop, val):
        """Element-level edit that takes effect, using inline style when a CSS rule would override an attribute."""
        i = self.leaf_node[k]
        s = self.resolve(i, prop)
        if s['own'] and s['kind'] in ('style', 'attr'):
            return (s['span'][0], s['span'][1], val.encode()), s
        if any(prop in r['decls'] for r in self.rules_matching(i)):
            return self.style_set(i, prop, val), s
        return self.attr_edit(i, prop, val), s

    def remove_leaf(self, k):
        s, e, _t = self.els[k]
        lo = s
        while lo > 0 and self.b[lo - 1:lo] in (b' ', b'\t'):
            lo -= 1
        hi = e
        if lo > 0 and self.b[lo - 1:lo] == b'\n' and self.b[hi:hi + 1] == b'\n':
            hi += 1
        return (lo, hi, b'')

    def geom_edit(self, k, sx, sy, dx, dy, cx, cy):
        """Map leaf k by p -> c + s (p - c) + d in its native parameters. Returns edits or None."""
        i = self.leaf_node[k]
        if i is None:
            return None
        M = self.ctm(k)
        P = np.array([[sx, 0, cx - sx * cx + dx], [0, sy, cy - sy * cy + dy], [0, 0, 1.0]])
        try:
            L = np.linalg.inv(M) @ P @ M
        except np.linalg.LinAlgError:
            return None
        if abs(L[0, 1]) > 1e-6 or abs(L[1, 0]) > 1e-6:
            return None
        a, e, d_, f = L[0, 0], L[0, 2], L[1, 1], L[1, 2]
        fx = lambda x: a * x + e
        fy = lambda y: d_ * y + f
        n = self.nodes[i]
        tag = n['tagname'].split(':')[-1]
        at = n['at']
        ed = []

        def num(nm, dflt=None):
            if nm not in at:
                return dflt
            m = NUM.match(at[nm][0])
            return float(m.group(1)) if m else None

        def put(nm, v, nd=2):
            o = at[nm][0].strip() if nm in at else '0'
            if re.fullmatch(r'-?\d+', o):          # keep integers as integers
                v = round(v)
            ed.append(self.attr_edit(i, nm, fnum(v, nd)))
        if tag in ('rect', 'image', 'use'):
            x, y, w, h = num('x', 0.0), num('y', 0.0), num('width'), num('height')
            if x is None or y is None:
                return None
            put('x', fx(x)); put('y', fy(y))
            if w is not None and abs(a - 1) > 1e-9:
                put('width', w * a)
            elif 'width' in at and w is None and abs(a - 1) > 1e-9:
                return None
            if h is not None and abs(d_ - 1) > 1e-9:
                put('height', h * d_)
            elif 'height' in at and h is None and abs(d_ - 1) > 1e-9:
                return None
            for r_, s_ in (('rx', a), ('ry', d_)):
                v = num(r_)
                if v is not None and abs(s_ - 1) > 1e-9:
                    put(r_, v * s_)
        elif tag == 'circle':
            x, y, r = num('cx', 0.0), num('cy', 0.0), num('r')
            if x is None or y is None or r is None:
                return None
            put('cx', fx(x)); put('cy', fy(y))
            if abs(a - 1) > 1e-9 or abs(d_ - 1) > 1e-9:
                put('r', r * np.sqrt(abs(a * d_)))
        elif tag == 'ellipse':
            x, y, rx, ry = num('cx', 0.0), num('cy', 0.0), num('rx'), num('ry')
            if None in (x, y, rx, ry):
                return None
            put('cx', fx(x)); put('cy', fy(y))
            if abs(a - 1) > 1e-9:
                put('rx', rx * a)
            if abs(d_ - 1) > 1e-9:
                put('ry', ry * d_)
        elif tag == 'line':
            v = [num(nm, 0.0) for nm in ('x1', 'y1', 'x2', 'y2')]
            if None in v:
                return None
            put('x1', fx(v[0])); put('y1', fy(v[1])); put('x2', fx(v[2])); put('y2', fy(v[3]))
        elif tag in ('polygon', 'polyline'):
            if 'points' not in at:
                return None
            vals = [float(x) for x in re.findall(r'-?\d*\.?\d+(?:[eE][-+]?\d+)?', at['points'][0])]
            if len(vals) < 4 or len(vals) % 2:
                return None
            ints = all(re.fullmatch(r'-?\d+', x) for x in re.findall(r'-?\d*\.?\d+(?:[eE][-+]?\d+)?', at['points'][0]))
            rr = (lambda v: round(v)) if ints else (lambda v: v)
            pts = ' '.join('%s,%s' % (fnum(rr(fx(vals[j]))), fnum(rr(fy(vals[j + 1])))) for j in range(0, len(vals), 2))
            ed.append(self.attr_edit(i, 'points', pts))
        elif tag == 'path':
            if 'd' not in at:
                return None
            nd = path_affine(at['d'][0], a, d_, e, f)
            if nd is None:
                return None
            ed.append(self.attr_edit(i, 'd', nd))
        elif tag == 'text':
            x, y = num('x', 0.0), num('y', 0.0)
            if x is None or y is None:
                return None
            put('x', fx(x)); put('y', fy(y))
            stack = list(n['children'])
            while stack:
                j = stack.pop()
                cn = self.nodes[j]
                for nm, ff in (('x', fx), ('y', fy)):
                    if nm in cn['at']:
                        m = NUM.match(cn['at'][nm][0])
                        if not m:
                            return None
                        v_ = ff(float(m.group(1)))
                        ed.append(self.attr_edit(j, nm, fnum(round(v_) if re.fullmatch(r'-?\d+', cn['at'][nm][0].strip()) else v_)))
                for nm, s_ in (('dy', d_), ('dx', a)):
                    if nm in cn['at'] and abs(s_ - 1) > 1e-9:
                        m = NUM.match(cn['at'][nm][0])
                        if m:
                            ed.append(self.attr_edit(j, nm, fnum(float(m.group(1)) * s_)))
                stack.extend(cn['children'])
            s = np.sqrt(abs(a * d_))
            if abs(s - 1) > 1e-3:
                fs = self.resolve(i, 'font-size')
                m = NUM.match(fs['value'] or '16')
                if not m:
                    return None
                newv = fnum(float(m.group(1)) * s, 1) + ('px' if (fs['value'] or '').strip().endswith('px') else '')
                e_, _s = self.set_prop_winning(k, 'font-size', newv)
                ed.append(e_)
        else:
            return None
        return ed

    def apply(self, edits):
        """Apply non-overlapping (lo, hi, new) edits and return the new text."""
        b = self.b
        for lo, hi, new in sorted(edits, key=lambda x: (-x[0], -x[1])):
            b = b[:lo] + new + b[hi:]
        return b.decode('utf-8', 'replace')

    def lxml(self):
        """lxml tree where every leaf carries data-pid = its index."""
        return D.tree_with_ids(self.text)

    def render_variant(self, w, h, W0, H0, hide=(), only=None, paint=None):
        """RGBA render on a transparent canvas with leaves hidden, isolated or repainted."""
        root = self.lxml()
        if root is None:
            return None
        root.set('viewBox', '0 0 %d %d' % (W0, H0))
        for a in ('width', 'height'):
            root.attrib.pop(a, None)
        for n in list(root.iter()):
            if not isinstance(n.tag, str) or n.get('data-pid') is None:
                continue
            k = int(n.get('data-pid'))
            off = (k in hide) or (only is not None and k not in only)
            if off:
                par = n.getparent()
                if par is not None:
                    par.remove(n)          # cairosvg still paints markers under display:none
                else:
                    n.set('style', (n.get('style') or '') + ';display:none')
            elif paint and k in paint:
                fl, sk = paint[k]
                add = ''
                if fl is not None:
                    add += ';fill:%s' % fl
                if sk is not None:
                    add += ';stroke:%s' % sk
                for d in n.iter():
                    if isinstance(d.tag, str):
                        d.set('style', (d.get('style') or '') + add)
        try:
            return D._render_rgba(etree.tostring(root), w, h)
        except Exception:
            return None


def unified_diff(a, b, name='figure.svg', ctx=1):
    return ''.join(difflib.unified_diff(a.splitlines(True), b.splitlines(True), name, name, n=ctx))


_TF = re.compile(r'(matrix|translate|scale|rotate|skewX|skewY)\s*\(([^)]*)\)')


def parse_transform(s):
    M = np.eye(3)
    for name, args in _TF.findall(s or ''):
        v = [float(x) for x in re.findall(r'-?\d*\.?\d+(?:[eE][-+]?\d+)?', args)]
        T = np.eye(3)
        if name == 'matrix' and len(v) == 6:
            T = np.array([[v[0], v[2], v[4]], [v[1], v[3], v[5]], [0, 0, 1]])
        elif name == 'translate' and v:
            T[0, 2] = v[0]; T[1, 2] = v[1] if len(v) > 1 else 0
        elif name == 'scale' and v:
            T[0, 0] = v[0]; T[1, 1] = v[1] if len(v) > 1 else v[0]
        elif name == 'rotate' and v:
            t = np.deg2rad(v[0]); c, s_ = np.cos(t), np.sin(t)
            R = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]])
            if len(v) >= 3:
                A = np.array([[1, 0, v[1]], [0, 1, v[2]], [0, 0, 1]]); B = np.array([[1, 0, -v[1]], [0, 1, -v[2]], [0, 0, 1]])
                R = A @ R @ B
            T = R
        elif name == 'skewX' and v:
            T[0, 1] = np.tan(np.deg2rad(v[0]))
        elif name == 'skewY' and v:
            T[1, 0] = np.tan(np.deg2rad(v[0]))
        M = M @ T
    return M


_PT = re.compile(r'[MmLlHhVvCcSsQqTtAaZz]|-?\d*\.?\d+(?:[eE][-+]?\d+)?')
ARITY = {'M': 2, 'L': 2, 'T': 2, 'H': 1, 'V': 1, 'C': 6, 'S': 4, 'Q': 4, 'A': 7, 'Z': 0}


def path_affine(d, a, dd, e, f):
    """Apply x -> a x + e, y -> dd y + f to path data."""
    toks = _PT.findall(d)
    out, cmd, buf = [], None, []
    try:
        for t in toks + ['Z_END']:
            if t == 'Z_END' or t.isalpha():
                if cmd is not None:
                    n = ARITY[cmd.upper()]
                    if n and len(buf) % n:
                        return None
                    ab = cmd.isupper(); u = cmd.upper()
                    for j in range(0, len(buf), n) if n else []:
                        g = buf[j:j + n]
                        if u == 'H':
                            g = [a * g[0] + e if ab else a * g[0]]
                        elif u == 'V':
                            g = [dd * g[0] + f if ab else dd * g[0]]
                        elif u == 'A':
                            x, y = (a * g[5] + e, dd * g[6] + f) if ab else (a * g[5], dd * g[6])
                            g = [abs(a) * g[0], abs(dd) * g[1], g[2], g[3], g[4], x, y]
                        else:
                            g2 = []
                            for q in range(0, n, 2):
                                g2 += [a * g[q] + e, dd * g[q + 1] + f] if ab else [a * g[q], dd * g[q + 1]]
                            g = g2
                        out.append(' '.join(fnum(v) for v in (g[:3] + [int(g[3]), int(g[4])] + g[5:] if u == 'A' else g)))
                if t == 'Z_END':
                    break
                cmd = t; out.append(t); buf = []
            else:
                if cmd is None:
                    return None
                buf.append(float(t))
    except (ValueError, KeyError):
        return None
    return ' '.join(out)
