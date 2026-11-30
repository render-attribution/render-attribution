"""VEC edit cost for SVG, the "edit cost" columns of the code table (an evaluation metric, not a reward).
Edit intents come from the reference render. Each intent costs the fewest literal edits that perform it, verified by
re-rendering. The score per intent is min(1, c_ref / c_program), 0 if no plan verifies. Entry point is score_programs().
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import hashlib, html, io, json, math, re, signal, sys, zlib
import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt, affine_transform
from scipy.optimize import linear_sum_assignment
import svg_figure as _F                 # noqa: E402  (sets sys.path and fonts)
from ragrpo.trace import svg as D       # noqa: E402

# --- constants
FAMILIES = ('T_move', 'T_recol', 'H1_del', 'H3_scale', 'H4_style', 'C_label', 'C_recol1')
CAP = {'T_move': 4, 'T_recol': 4, 'H1_del': 3, 'H3_scale': 3, 'H4_style': 4, 'C_label': 3, 'C_recol1': 3}
KIND_MAX = 0.8                 # a kind / group must hold < 80% of the visible elements
CONTAIN = 0.9                  # share of an element's pixels inside the container bbox
CONN_PX = 8                    # connector endpoint within 8 px of a shape
SCALE_K = 1.2                  # H3
WIDTH_K, DASH_K, FONT_K = 2.0, 2.0, 1.4   # H4, relative so one shared literal serves every member
DIFF = 24                      # render change: max channel |diff| > 24
PROBE_CAP_FIG = 80             # one-hot perturbation probes per (figure, program)
PROBE_CAP_INTENT = 12
NONCE_COLS = ['#13a87e', '#e0218a', '#7b2ff7', '#f5a300', '#00b3e6', '#8f1d1d']
NS = '{http://www.w3.org/2000/svg}'
XLINK = '{http://www.w3.org/1999/xlink}href'
SKIP = D.SKIP_TAGS             # content not drawn in place (defs, marker, ...)
NOT_INHERITED = frozenset(('clip', 'clip-path', 'display', 'filter', 'height', 'id', 'mask', 'opacity', 'overflow',
                           'rotate', 'stop-color', 'stop-opacity', 'style', 'transform', 'transform-origin', 'viewBox',
                           'width', 'x', 'y', 'dx', 'dy', XLINK, 'href'))      # = cairosvg.parser.NOT_INHERITED
COLOR_ATTRIBUTES = ('fill', 'flood-color', 'lighting-color', 'stop-color', 'stroke')
TRACK = frozenset(('fill', 'stroke', 'stroke-width', 'stroke-dasharray', 'font-size', 'display', 'visibility', 'opacity',
                   'fill-opacity', 'stroke-opacity', 'color', 'marker-start', 'marker-mid', 'marker-end', 'font',
                   'font-family', 'font-weight'))
STYLE_PROPS = ('fill', 'stroke', 'stroke-width', 'stroke-dasharray', 'font-size')
HIDE = 'display:none;visibility:hidden;marker-start:none;marker-mid:none;marker-end:none'
# CSS rules keyed on the value they style ([fill="#204e8a"]{fill:#204e8a}) are not counted as shared sources.
# Otherwise any flat program could append such rules to make kind edits cost 1.
VALUE_KEY_ATTRS = frozenset((
    'fill', 'fill-opacity', 'fill-rule', 'stroke', 'stroke-width', 'stroke-dasharray', 'stroke-dashoffset',
    'stroke-linecap', 'stroke-linejoin', 'stroke-miterlimit', 'stroke-opacity', 'opacity', 'color', 'display',
    'visibility', 'font', 'font-family', 'font-size', 'font-style', 'font-variant', 'font-weight', 'text-anchor',
    'dominant-baseline', 'letter-spacing', 'word-spacing', 'text-decoration', 'marker', 'marker-start', 'marker-mid',
    'marker-end', 'clip-path', 'clip-rule', 'mask', 'filter', 'stop-color', 'stop-opacity', 'transform', 'style',
    'x', 'y', 'width', 'height', 'cx', 'cy', 'r', 'rx', 'ry', 'x1', 'y1', 'x2', 'y2', 'd', 'points', 'dx', 'dy'))
FUNC_CAP = 40                  # perturbation checks of add-site rules per program
LOG = []                       # unsupported constructs seen in this process


def log(msg):
    if len(LOG) < 400:
        LOG.append(msg)


# --- small utils
def _tagname(qname):
    return qname.split(b':')[-1].decode('ascii', 'replace') if isinstance(qname, bytes) else qname.split('}')[-1]


def _num(s, default=None):
    try:
        return float(s)
    except (TypeError, ValueError):
        return default


_LEN = re.compile(r'^\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s*([a-z%]*)\s*$', re.I)
UNITS = {'mm': 96 / 25.4, 'cm': 96 / 2.54, 'in': 96.0, 'pt': 96 / 72.0, 'pc': 16.0, 'px': 1.0, '': 1.0}


def parse_len(s, font_px=16.0, ref=None):
    """Length string -> user units (cairosvg semantics, dpi 96), or None."""
    if s is None:
        return None
    m = _LEN.match(str(s).split(',')[0] if ',' not in str(s).strip() else str(s))
    if not m:
        return None
    v, u = float(m.group(1)), m.group(2).lower()
    if u in UNITS:
        return v * UNITS[u]
    if u == 'em':
        return v * font_px
    if u in ('ex', 'ch'):
        return v * font_px / 2
    if u == '%':
        return v * (ref or 0) / 100.0
    return None


def fmt_num(x):
    s = ('%.6f' % x).rstrip('0').rstrip('.')
    return s if s not in ('', '-0') else '0'


def scale_literal(lit, k):
    """Scale every number in a literal, keeping units ('2px' x 2 -> '4px')."""
    out, n = [], 0
    for tok in re.split(r'(\s*,\s*|\s+)', lit.strip()):
        m = _LEN.match(tok) if tok and not re.fullmatch(r'\s*,\s*|\s+', tok) else None
        if m:
            out.append(fmt_num(float(m.group(1)) * k) + m.group(2)); n += 1
        else:
            out.append(tok)
    return ''.join(out) if n else None


def rgb_of(v):
    """Paint string -> (r, g, b) in 0-255, 'url:<id>', or None."""
    if v is None:
        return None
    s = v.strip()
    if not s:
        return None
    if s.lower().startswith('url('):
        m = re.match(r'url\(\s*["\']?#?([^)"\']*)', s, re.I)
        return 'url:' + (m.group(1) if m else s)
    if s.lower() in ('none', 'transparent'):
        return None
    from cairosvg.colors import color
    try:
        r, g, b, a = color(s)
    except Exception:
        return None
    if a <= 0:
        return None
    return (int(round(r * 255)), int(round(g * 255)), int(round(b * 255)))


def _hex(c):
    return '#%02x%02x%02x' % tuple(int(x) for x in c)


# --- byte-level document model
_ATTR = re.compile(rb'([A-Za-z_:][\w:.-]*)\s*=\s*("[^"]*"|\'[^\']*\')', re.S)


def _decls(text, base):
    """'a:b; c:d !important' -> [(name, value, lo, hi, important)] with absolute byte offsets."""
    out, i, n = [], 0, len(text)
    while i < n:
        depth, q, j = 0, None, i
        while j < n:
            ch = text[j:j + 1]
            if q:
                if ch == q:
                    q = None
            elif ch in (b'"', b"'"):
                q = ch
            elif ch == b'(':
                depth += 1
            elif ch == b')':
                depth = max(0, depth - 1)
            elif ch == b';' and depth == 0:
                break
            j += 1
        part = text[i:j]
        c = part.find(b':')
        if c > 0:
            name = part[:c].strip().lower().decode('utf-8', 'replace')
            vlo = c + 1
            while vlo < len(part) and part[vlo:vlo + 1] in b' \t\r\n':
                vlo += 1
            vhi = len(part)
            while vhi > vlo and part[vhi - 1:vhi] in b' \t\r\n':
                vhi -= 1
            imp = False
            mm = re.search(rb'!\s*important\s*$', part[vlo:vhi], re.I)
            if mm:
                imp = True
                vhi = vlo + mm.start()
                while vhi > vlo and part[vhi - 1:vhi] in b' \t\r\n':
                    vhi -= 1
            if name and not name.startswith('-'):
                out.append((name, part[vlo:vhi].decode('utf-8', 'replace'), base + i + vlo, base + i + vhi, imp))
        i = j + 1
    return out


class Doc:
    """Nodes of the <svg> with byte spans. Leaves follow the order of analyse()'s 'elems'."""

    def __init__(self, b):
        self.b = b = b if isinstance(b, bytes) else b.encode('utf-8')
        seg = D.svg_segment(b)
        self.ok = seg is not None
        self.nodes, self.leaf_node, self.rules, self.styles = [], [], [], []
        if not self.ok:
            return
        lo, hi = self.seg = seg
        masked = bytearray(b[:hi])
        for m in D.COMMENT.finditer(b, lo, hi):
            masked[m.start():m.end()] = b' ' * (m.end() - m.start())
        self.masked = masked = bytes(masked)
        stack = []
        for m in D.TAG.finditer(masked, lo, hi):
            closing, qn, selfc = m.group(1), m.group(2), m.group(4)
            name = _tagname(qn)
            if closing:
                while stack:
                    i = stack.pop()
                    if self.nodes[i]['name'] == name:
                        self.nodes[i]['end'] = m.end(); self.nodes[i]['close'] = m.start()
                        break
                continue
            par = stack[-1] if stack else None
            nd = {'i': len(self.nodes), 'start': m.start(), 'name_end': m.end(2), 'attrs': (m.start(3), m.end(3)),
                  'tag_end': m.end(), 'end': m.end() if selfc else hi, 'close': None, 'name': name, 'parent': par,
                  'kids': [], 'selfc': bool(selfc)}
            if par is not None:
                self.nodes[par]['kids'].append(nd['i'])
            self.nodes.append(nd)
            if not selfc:
                stack.append(nd['i'])
        by_start = {n['start']: n['i'] for n in self.nodes}
        self.leaves = D.find_elements(b, lo, hi)
        self.leaf_node = [by_start.get(s) for s, _e, _n in self.leaves]
        self.node_leaf = {ni: k for k, ni in enumerate(self.leaf_node) if ni is not None}
        for n in self.nodes:
            n['attr'] = {}
            for am in _ATTR.finditer(masked, n['attrs'][0], n['attrs'][1]):
                an = am.group(1).decode('utf-8', 'replace')
                n['attr'][an] = (am.start(2) + 1, am.end(2) - 1)          # value span inside the quotes
            st = n['attr'].get('style')
            n['style_decls'] = _decls(b[st[0]:st[1]], st[0]) if st else []
        self.root = 0 if self.nodes and self.nodes[0]['name'] == 'svg' else None
        self._scan_css()
        # in-place drawing: skip subtree marker, depth
        for n in self.nodes:
            p = n['parent']
            n['in_skip'] = p is not None and (self.nodes[p]['in_skip'] or self.nodes[p]['name'] in SKIP)
            n['depth'] = 0 if p is None else self.nodes[p]['depth'] + 1

    def aval(self, ni, name):
        sp = self.nodes[ni]['attr'].get(name)
        return None if sp is None else html.unescape(self.b[sp[0]:sp[1]].decode('utf-8', 'replace'))

    def _scan_css(self):
        """Parse qualified rules of every <style> block. At-rules are skipped, as in cairosvg."""
        b = self.masked
        for n in self.nodes:
            if n['name'] != 'style' or n['close'] is None:
                continue
            t0, t1 = n['tag_end'], n['close']
            txt = bytearray(b[t0:t1])
            for m in re.finditer(rb'/\*.*?\*/', bytes(txt), re.S):
                txt[m.start():m.end()] = b' ' * (m.end() - m.start())
            for m in re.finditer(rb'<!\[CDATA\[|\]\]>', bytes(txt)):
                txt[m.start():m.end()] = b' ' * (m.end() - m.start())
            txt = bytes(txt)
            self.styles.append(n['i'])
            i, L = 0, len(txt)
            while i < L:
                while i < L and txt[i:i + 1] in b' \t\r\n':
                    i += 1
                if i >= L:
                    break
                if txt[i:i + 1] == b'@':                       # at-rule: skip ';' or a balanced block
                    j, depth = i, 0
                    while j < L:
                        ch = txt[j:j + 1]
                        if ch == b';' and depth == 0:
                            break
                        if ch == b'{':
                            depth += 1
                        elif ch == b'}':
                            depth -= 1
                            if depth == 0:
                                break
                        j += 1
                    i = j + 1
                    log('css_at_rule')
                    continue
                j = txt.find(b'{', i)
                if j < 0:
                    break
                k = txt.find(b'}', j)
                if k < 0:
                    k = L
                sel = txt[i:j].decode('utf-8', 'replace').strip()
                body = txt[j + 1:k]
                rid = len(self.rules)
                self.rules.append({'id': rid, 'style': n['i'], 'sel': sel, 'body': (t0 + j + 1, t0 + k),
                                   'decls': _decls(body, t0 + j + 1)})
                i = k + 1

    def depth_of(self, ni):
        return self.nodes[ni]['depth']

    def ancestors(self, ni):
        out, p = [], self.nodes[ni]['parent']
        while p is not None:
            out.append(p); p = self.nodes[p]['parent']
        return out

    def subtree(self, ni):
        out, st = [], [ni]
        while st:
            x = st.pop(); out.append(x); st.extend(self.nodes[x]['kids'])
        return out


# --- transforms / CTM
def parse_transform(s):
    M = np.eye(3)
    if not s:
        return M
    for name, args in re.findall(r'([a-zA-Z]+)\s*\(([^)]*)\)', s):
        a = [float(x) for x in re.findall(r'[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?', args)]
        name = name.lower()
        T = np.eye(3)
        try:
            if name == 'matrix' and len(a) == 6:
                T = np.array([[a[0], a[2], a[4]], [a[1], a[3], a[5]], [0, 0, 1.0]])
            elif name == 'translate':
                T[0, 2] = a[0]; T[1, 2] = a[1] if len(a) > 1 else 0.0
            elif name == 'scale':
                T[0, 0] = a[0]; T[1, 1] = a[1] if len(a) > 1 else a[0]
            elif name == 'rotate':
                t = math.radians(a[0]); c, s_ = math.cos(t), math.sin(t)
                R = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1.0]])
                if len(a) == 3:
                    A = np.array([[1, 0, a[1]], [0, 1, a[2]], [0, 0, 1.0]]); B = np.array([[1, 0, -a[1]], [0, 1, -a[2]], [0, 0, 1.0]])
                    R = A @ R @ B
                T = R
            elif name == 'skewx':
                T[0, 1] = math.tan(math.radians(a[0]))
            elif name == 'skewy':
                T[1, 0] = math.tan(math.radians(a[0]))
        except IndexError:
            log('bad_transform')
        M = M @ T
    return M


def root_ctm(doc, w, h, vb_forced):
    """Canvas px <- root user units, as analyse() renders it."""
    if vb_forced is not None:
        x0, y0, W, H = 0.0, 0.0, float(vb_forced[0]), float(vb_forced[1])
        par = (doc.aval(doc.root, 'preserveAspectRatio') or '') if doc.root is not None else ''
    else:
        r = doc.root
        vb = [float(x) for x in re.findall(r'[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?', doc.aval(r, 'viewBox') or '')] if r is not None else []
        if len(vb) == 4 and vb[2] > 0 and vb[3] > 0:
            x0, y0, W, H = vb
        else:
            W = parse_len(doc.aval(r, 'width')) or w; H = parse_len(doc.aval(r, 'height')) or h; x0 = y0 = 0.0
            log('root_no_viewbox')
        par = doc.aval(r, 'preserveAspectRatio') or '' if r is not None else ''
    par = par.strip().lower()
    sx, sy = w / W, h / H
    if par.startswith('none'):
        S = np.array([[sx, 0, -x0 * sx], [0, sy, -y0 * sy], [0, 0, 1.0]])
    else:
        s = max(sx, sy) if 'slice' in par else min(sx, sy)
        al = par.split()[0] if par else 'xmidymid'
        ox = {'xmin': 0.0, 'xmid': 0.5, 'xmax': 1.0}.get(al[:4], 0.5) * (w - W * s)
        oy = {'ymin': 0.0, 'ymid': 0.5, 'ymax': 1.0}.get(al[4:], 0.5) * (h - H * s)
        S = np.array([[s, 0, ox - x0 * s], [0, s, oy - y0 * s], [0, 0, 1.0]])
    return S


def node_ctms(doc, w, h, vb_forced):
    """CTM (including the node's own transform) and parent CTM of every node."""
    R = root_ctm(doc, w, h, vb_forced)
    own, par = {}, {}
    for n in doc.nodes:
        p = n['parent']
        P = R if p is None else own[p]
        if p is None:
            P = R
        par[n['i']] = P
        M = P @ parse_transform(doc.aval(n['i'], 'transform'))
        if n['name'] == 'svg' and p is not None:
            log('nested_svg')
        own[n['i']] = M
    return own, par


def lin_scale(M):
    return math.sqrt(abs(np.linalg.det(M[:2, :2]))) or 1.0


# --- cascade resolver (mirrors cairosvg.parser.Node)
# A source is (kind, ref, dnode). ref identifies the literal and dnode is where it was declared.
RANK = {'default': 0, 'attr': 1, 'css': 2, 'style': 3, 'css!': 4, 'style!': 5}
DEFAULT_SRC = ('default', None, None, ())


class Resolved:
    """Resolved style state of every drawn part of every leaf."""
    pass


def _inject_vn(doc):
    b = doc.b
    lo, hi = doc.seg
    mb = bytearray(b[lo:hi])
    for n in reversed(doc.nodes):
        p = n['name_end'] - lo
        mb[p:p] = b' data-vn="%d"' % n['i']
    return bytes(mb)


def _value_keyed(tokens):
    """True if a selector tests the value of a presentation or geometry attribute."""
    for t in tokens or ():
        ty = getattr(t, 'type', None)
        if ty == '[] block':
            first = next((x for x in t.content if getattr(x, 'type', None) not in ('whitespace', 'comment')), None)
            matches_value = any(getattr(x, 'type', None) == 'literal' and '=' in x.value for x in t.content)
            if first is not None and getattr(first, 'type', None) == 'ident' and first.lower_value in VALUE_KEY_ATTRS \
                    and matches_value:                  # [fill] alone is not keyed on a value
                return True
        elif ty == 'function':
            if _value_keyed(t.arguments):
                return True
        elif ty in ('() block', '{} block'):
            if _value_keyed(t.content):
                return True
    return False


def resolve(doc):
    """cairosvg cascade for the TRACK properties, with sources. -> Resolved or None."""
    import cssselect2, tinycss2
    from cairosvg import css as CCSS
    from cairosvg.features import match_features
    from defusedxml import ElementTree as DET
    R = Resolved(); R.doc = doc; R.ok = False
    if not doc.ok or doc.root is None:
        return R
    txt = _inject_vn(doc).decode('utf-8', 'replace')
    if not txt.rstrip().endswith('</svg>'):
        txt = D._salvage(txt) or txt
    try:
        et = DET.fromstring(txt.encode('utf-8'))
    except Exception:
        return R
    wroot = cssselect2.ElementWrapper.from_xml_root(et)
    W = {}
    for w_ in wroot.iter_subtree():
        v = w_.etree_element.get('data-vn')
        if v is not None:
            W[int(v)] = w_
    R.W = W
    nm, im = cssselect2.Matcher(), cssselect2.Matcher()
    rules_by_style = {}
    for r in doc.rules:
        rules_by_style.setdefault(r['style'], []).append(r)
    R.rule_sel = {}                 # doc rule id -> [(compiled selector, specificity, normal order)]
    R.value_keyed = set()           # rule ids keyed on an attribute value
    R.aligned = True
    for el in et.iter():
        if not (el.tag == NS + 'style' and el.get('type', 'text/css') == 'text/css' and el.text):
            continue
        vn = int(el.get('data-vn'))
        mine = rules_by_style.get(vn, [])
        qrules = [r for r in tinycss2.parse_stylesheet(el.text, skip_comments=True, skip_whitespace=True) if r.type == 'qualified-rule']
        al = len(qrules) == len(mine)
        for qi, rule in enumerate(qrules):
            normal, important = CCSS.parse_declarations(rule.content)
            dr = mine[qi] if al else None
            if dr is not None and _value_keyed(rule.prelude):
                R.value_keyed.add(dr['id']); log('value_keyed_selector')
            if dr is not None:
                names = [d[0] for d in dr['decls']]
                want = [n_ for n_, _v in (normal + important)]
                if sorted(names) != sorted(want):
                    # declaration parse differs, keep values but drop editable spans
                    log('css_decl_misaligned'); dr = None
            def ref_of(name, imp):
                if dr is None:
                    return ('css', None, None)
                idx = [j for j, d in enumerate(dr['decls']) if d[0] == name and d[4] == imp]
                return ('css', dr['id'], idx[-1] if idx else None)
            npay = [(n_, v_, ref_of(n_, False)) for n_, v_ in normal]
            ipay = [(n_, v_, ref_of(n_, True)) for n_, v_ in important]
            for sel in cssselect2.compile_selector_list(rule.prelude):
                if sel.pseudo_element is None and not sel.never_matches:
                    if npay:
                        nm.add_selector(sel, npay)
                        if dr is not None:
                            R.rule_sel.setdefault(dr['id'], []).append((sel, sel.specificity, nm.order))
                    if ipay:
                        im.add_selector(sel, ipay)
            if dr is not None and not npay and ipay:
                R.rule_sel.setdefault(dr['id'], [])
        if not al:
            R.aligned = False; log('css_rules_misaligned')
    R.nm, R.im = nm, im
    R.state, R.own = {}, {}         # chain key -> {prop: (value, src)} and {prop: own src}
    R.parts = {k: [] for k in range(len(doc.leaves))}
    R.chain = {}
    R.ctm_inst = {}
    R.inst_of = {}                  # instance key -> doc vn
    leafset = set(doc.leaf_node)

    def cascade(wr, vn, key, pst):
        el = wr.etree_element
        st = {} if pst is None else {a: v for a, v in pst.items() if a not in NOT_INHERITED}
        own = {}
        for a, v in el.attrib.items():
            if a in TRACK:
                s_ = ('attr', ('attr', vn, a), key, (1,))
                st[a] = (v, s_); own[a] = s_
        sa = el.get('style')
        snorm, simp = CCSS.parse_declarations(sa) if sa else ([], [])
        sdecls = doc.nodes[vn]['style_decls']

        def sref(name, imp):
            idx = [j for j, d in enumerate(sdecls) if d[0] == name and d[4] == imp]
            return ('style', vn, idx[-1] if idx else None)
        norm = nm.match(wr)
        imp = im.match(wr)
        for spec, order, _ps, pay in norm:
            for name, val, ref in pay:
                if name in TRACK:
                    s_ = ('css', ref, key, (2, spec, order)); st[name] = (val.strip(), s_); own[name] = s_
        for name, val in snorm:
            if name in TRACK:
                s_ = ('style', sref(name, False), key, (3,)); st[name] = (val.strip(), s_); own[name] = s_
        for spec, order, _ps, pay in imp:
            for name, val, ref in pay:
                if name in TRACK:
                    s_ = ('css!', ref, key, (4, spec, order)); st[name] = (val.strip(), s_); own[name] = s_
        for name, val in simp:
            if name in TRACK:
                s_ = ('style!', sref(name, True), key, (5,)); st[name] = (val.strip(), s_); own[name] = s_
        for a in COLOR_ATTRIBUTES:
            if a in st and st[a][0] == 'currentColor':
                st[a] = (st.get('color', ('black', DEFAULT_SRC))[0], st[a][1])
        for a in [a for a in st if st[a][0] == 'inherit']:
            if pst is not None and a in pst:
                st[a] = pst[a]
            else:
                del st[a]
        R.state[key] = st; R.own[key] = own
        return st

    def text_parts(wr, vn, key, st, leaf, chain):
        """The text node and its text-content descendants."""
        el = wr.etree_element
        has = bool((el.text or '').strip()) or any((c.tail or '').strip() for c in el)
        if has:
            R.parts[leaf].append({'leaf': leaf, 'key': key, 'vn': vn, 'chain': chain, 'tag': doc.nodes[vn]['name'], 'text': True})
        for cw in wr.iter_children():
            cvn = cw.etree_element.get('data-vn')
            if cvn is None:
                continue
            cvn = int(cvn)
            ck = (cvn, key[1]) if isinstance(key, tuple) else cvn
            cst = cascade(cw, cvn, ck, st)
            R.chain[ck] = chain + (ck,)
            text_parts(cw, cvn, ck, cst, leaf, chain + (ck,))

    def walk(wr, pst, chain, inst=None, depth=0, leaf_of_inst=None):
        vn = wr.etree_element.get('data-vn')
        if vn is None:
            return
        vn = int(vn)
        key = vn if inst is None else (vn, inst)
        st = cascade(wr, vn, key, pst)
        ch = chain + (key,)
        R.chain[key] = ch
        if inst is not None:
            R.inst_of[key] = vn
        name = doc.nodes[vn]['name']
        leaf = doc.node_leaf.get(vn) if inst is None else leaf_of_inst
        if inst is None and vn in leafset or (inst is not None and name in ('rect', 'circle', 'ellipse', 'line', 'polyline', 'polygon', 'path', 'text', 'use')):
            if name == 'text':
                text_parts(wr, vn, key, st, leaf, ch)
                return
            if name == 'use':
                href = wr.etree_element.get(XLINK) or wr.etree_element.get('href') or ''
                tgt = None
                if href.startswith('#'):
                    for w_ in wroot.iter_subtree():
                        if w_.etree_element.get('id') == href[1:]:
                            tgt = w_; break
                if tgt is None or depth > 4:
                    log('use_unresolved'); return
                tag = '%d' % vn if inst is None else '%s/%d' % (inst, vn)
                walk(tgt, st, ch, inst=tag, depth=depth + 1, leaf_of_inst=leaf)
                return
            if name in ('image',):
                return
            R.parts[leaf].append({'leaf': leaf, 'key': key, 'vn': vn, 'chain': ch, 'tag': name, 'text': False})
            return
        if name in SKIP and inst is None:
            # defs content is resolved where it is used
            for cw in wr.iter_children():
                walk_nodraw(cw, st, ch)
            return
        for cw in wr.iter_children():
            if not match_features(cw.etree_element):
                continue
            walk(cw, st, ch, inst, depth, leaf_of_inst)
            if name == 'switch':
                break

    def walk_nodraw(wr, pst, chain):
        vn = wr.etree_element.get('data-vn')
        if vn is None:
            return
        vn = int(vn)
        st = cascade(wr, vn, vn, pst)
        R.chain[vn] = chain + (vn,)
        for cw in wr.iter_children():
            walk_nodraw(cw, st, chain + (vn,))

    root_w = W.get(doc.root)
    if root_w is None:
        return R
    try:
        walk(root_w, None, ())
    except RecursionError:
        log('recursion'); return R
    R.ok = True
    return R


def part_value(R, part, prop):
    st = R.state.get(part['key'], {})
    return st.get(prop, (None, DEFAULT_SRC))


def ctm_of_key(R, own, key):
    """Canvas CTM of a chain key, including <use> instances as cairosvg draws them."""
    if not isinstance(key, tuple):
        return own.get(key, np.eye(3))
    doc = R.doc
    M, prev_use = np.eye(3), None
    for k in R.chain[key]:
        vn = k[0] if isinstance(k, tuple) else k
        if not isinstance(k, tuple):
            M = own.get(k, np.eye(3))
        else:
            if prev_use is not None:
                M = M @ np.array([[1, 0, parse_len(doc.aval(prev_use, 'x')) or 0.0], [0, 1, parse_len(doc.aval(prev_use, 'y')) or 0.0], [0, 0, 1.0]])
            M = M @ parse_transform(doc.aval(vn, 'transform'))
        prev_use = vn if doc.nodes[vn]['name'] == 'use' else None
    return M


# --- byte-level edits on a program
class Edits:
    """Edits on the original bytes of doc. apply() returns the new bytes."""

    def __init__(self, doc):
        self.doc, self.rep, self.sty, self.tf, self.css, self.dele = doc, {}, {}, {}, {}, set()

    def copy(self):
        e = Edits(self.doc)
        e.rep = dict(self.rep); e.sty = {k: list(v) for k, v in self.sty.items()}; e.tf = {k: list(v) for k, v in self.tf.items()}
        e.css = {k: list(v) for k, v in self.css.items()}; e.dele = set(self.dele)
        return e

    def merge(self, other):
        e = self.copy()
        e.rep.update(other.rep)
        for k, v in other.sty.items():
            e.sty.setdefault(k, []).extend(v)
        for k, v in other.tf.items():
            e.tf.setdefault(k, []).extend(v)
        for k, v in other.css.items():
            e.css.setdefault(k, []).extend(v)
        e.dele |= other.dele
        return e

    def replace(self, lo, hi, new):
        self.rep[(lo, hi)] = new.encode('utf-8') if isinstance(new, str) else new
        return self

    def add_style(self, vn, decl):
        self.sty.setdefault(vn, []).append(decl)
        return self

    def prefix_transform(self, vn, t):
        self.tf.setdefault(vn, []).append(t)
        return self

    def add_css(self, rid, decl):
        self.css.setdefault(rid, []).append(decl)
        return self

    def delete(self, vn):
        self.dele.add(vn)
        return self

    def n_ops(self):
        return len(self.rep) + sum(len(v) for v in self.sty.values()) + sum(len(v) for v in self.tf.values()) + \
            sum(len(v) for v in self.css.values()) + len(self.dele)

    def apply(self):
        doc, b = self.doc, self.doc.b
        ops = []                                                     # (lo, hi, new bytes)
        dead = [(doc.nodes[v]['start'], doc.nodes[v]['end']) for v in self.dele]
        inside = lambda lo, hi: any(a <= lo and hi <= z for a, z in dead)
        for (lo, hi), nb in self.rep.items():
            if not inside(lo, hi):
                ops.append((lo, hi, nb))
        ins = {}
        for vn in set(self.sty) | set(self.tf):
            n = doc.nodes[vn]
            if inside(n['start'], n['tag_end']):
                continue
            add_attr = b''
            if vn in self.sty and self.sty[vn]:
                d = ';'.join(self.sty[vn]).encode('utf-8')
                sp = n['attr'].get('style')
                if sp:
                    cur = b[sp[0]:sp[1]].strip()
                    ops.append((sp[1], sp[1], (b';' if cur and not cur.endswith(b';') else b'') + d))
                else:
                    add_attr += b' style="' + d + b'"'
            if vn in self.tf and self.tf[vn]:
                t = ' '.join(reversed(self.tf[vn])).encode('utf-8')     # later prefixes are outermost
                sp = n['attr'].get('transform')
                if sp:
                    ops.append((sp[0], sp[0], t + b' '))
                else:
                    add_attr += b' transform="' + t + b'"'
            if add_attr:
                p = n['attrs'][1]
                ins[p] = ins.get(p, b'') + add_attr
        for p, s in ins.items():
            ops.append((p, p, s))
        for rid, decls in self.css.items():
            r = doc.rules[rid]
            if not inside(*r['body']):
                ops.append((r['body'][1], r['body'][1], (';' + ';'.join(decls) + ';').encode('utf-8')))
        for a, z in dead:
            if not any(a2 <= a and z <= z2 and (a2, z2) != (a, z) for a2, z2 in dead):
                ops.append((a, z, b''))
        ops.sort(key=lambda x: (x[0], x[1]), reverse=True)
        out = bytearray(b)
        limit = len(b) + 1
        for lo, hi, nb in ops:
            if hi > limit:
                raise ValueError('overlapping edits')
            out[lo:hi] = nb
            limit = lo
        return bytes(out)


# --- rendering with a soft alarm
class _TO(Exception):
    pass


def _alarm(sig, frm):
    raise _TO()


_STYLE_BLK = re.compile(rb'(<style\b[^>]*>)(.*?)(</style\s*>)', re.S | re.I)


def _mask_css_comments(b):
    """Blank out /* */ comments in <style> with spaces. The id render's simple CSS splitter misreads them."""
    if b'/*' not in b:
        return b
    return _STYLE_BLK.sub(lambda m: m.group(1) + re.sub(rb'/\*.*?\*/', lambda c: b' ' * len(c.group(0)), m.group(2),
                                                           flags=re.S) + m.group(3), b)


def analyse(b, w, h, vb, budget=20):
    """ragrpo.trace.svg.analyse with a SIGALRM budget. C-level hangs are caught by the runner's hard deadline."""
    old = signal.signal(signal.SIGALRM, _alarm); signal.alarm(budget)
    try:
        b = _mask_css_comments(b.encode('utf-8') if isinstance(b, str) else b)
        a = D.analyse(b, w, h, vb)
        return a if a.get('ok') else None
    except Exception:
        return None
    finally:
        signal.alarm(0); signal.signal(signal.SIGALRM, old)


def _premult(rgba):
    al = rgba[..., 3:4].astype(np.float32) / 255.0
    return np.concatenate([(rgba[..., :3].astype(np.float32) * al).round(), rgba[..., 3:4].astype(np.float32)], -1).astype(np.uint8)


def analyse_grey(b, w, h, vb, budget=20):
    """analyse() returning premultiplied RGBA instead of a render on white, so no backdrop color hides a member."""
    orig = D._on_white
    D._on_white = _premult
    try:
        return analyse(b, w, h, vb, budget)
    finally:
        D._on_white = orig


def chg(a, b):
    return np.abs(a.astype(np.int16) - b.astype(np.int16)).max(-1) > DIFF


def dil(m, k):
    return binary_dilation(m, iterations=int(k)) if k and m.any() else m


# --- a program under evaluation
class Prog:
    """A program with its analysis, document, cascade and CTMs. Renders are cached by content hash."""

    def __init__(self, raw, w, h, vb, name='P'):
        self.name, self.w, self.h, self.vb = name, w, h, vb
        self.b = raw.encode('utf-8') if isinstance(raw, str) else raw
        self.cache = {}
        self.an = self.render(self.b)
        self.ok = self.an is not None
        self.doc = Doc(self.b)
        self.R = resolve(self.doc) if self.ok and self.doc.ok else None
        if self.ok and (self.R is None or not self.R.ok):
            log('resolver_failed')
        self.own, self.par = node_ctms(self.doc, w, h, vb) if self.doc.ok and self.doc.root is not None else ({}, {})
        self.n_render = 0
        self.probes = 0
        if self.ok:
            E = self.an['elems']
            self.vis = {k for k, e in enumerate(E) if e['n_vis'] > 0}
            self.masks = {k: self.an['ids'] == k for k in self.vis}
            self.iso_masks()
            self.id_unreliable()

    def render(self, b):
        k = hashlib.sha1(b).hexdigest()
        if k not in self.cache:
            self.cache[k] = analyse(b, self.w, self.h, self.vb)
            if len(self.cache) > 300:
                self.cache.pop(next(iter(self.cache)))
        return self.cache[k]

    def render_edits(self, ed, grey=False):
        try:
            nb = ed.apply()
        except Exception:
            return None
        self.n_render += 1
        if not grey:
            return self.render(nb)
        k = 'grey:' + hashlib.sha1(nb).hexdigest()
        if k not in self.cache:
            self.cache[k] = analyse_grey(nb, self.w, self.h, self.vb)
            if len(self.cache) > 300:
                self.cache.pop(next(iter(self.cache)))
        return self.cache[k]

    def hide(self, leaves, base=None):
        ed = base.copy() if base is not None else Edits(self.doc)
        for k in leaves:
            vn = self.doc.leaf_node[k]
            if vn is not None and vn not in ed.dele:
                # cairosvg still draws markers and <use> trees under display:none, so also hide those
                ed.add_style(vn, HIDE)
                if self.doc.nodes[vn]['name'] == 'use':
                    # markers set on the referenced content are still drawn, so point the href nowhere
                    for an, sp in self.doc.nodes[vn]['attr'].items():
                        if an == 'href' or an.endswith(':href'):
                            ed.replace(sp[0], sp[1], '#__vec_hidden__')
        return ed

    def render_alpha(self, b):
        """Alpha coverage rendered as analyse() renders, without the id render."""
        import cairosvg
        from lxml import etree
        from PIL import Image
        seg = D.svg_segment(b)
        if seg is None:
            return None
        old = signal.signal(signal.SIGALRM, _alarm); signal.alarm(20)
        try:
            txt = D._salvage(b[seg[0]:seg[1]].decode('utf-8', 'replace'))
            root = etree.fromstring(txt.encode('utf-8'), etree.XMLParser(huge_tree=True, recover=False))
            if self.vb is not None:
                root.set('viewBox', '0 0 %d %d' % self.vb)
                for k in ('width', 'height'):
                    if k in root.attrib:
                        del root.attrib[k]
            png = cairosvg.svg2png(bytestring=etree.tostring(root), output_width=self.w, output_height=self.h)
            return np.array(Image.open(io.BytesIO(png)).convert('RGBA'))[..., 3]
        except Exception:
            return None
        finally:
            signal.alarm(0); signal.signal(signal.SIGALRM, old)

    def iso_masks(self, thr=64):
        """Unoccluded antialiased mask of every drawable leaf, each rendered alone."""
        nl = len(self.an['elems'])
        self.iso = {}
        for k in range(nl):
            if not (k in self.vis or self.drawable(k)):
                continue
            ed = self.hide([x for x in range(nl) if x != k])
            try:
                a = self.render_alpha(ed.apply())
            except ValueError:
                a = None
            self.n_render += 1
            if a is not None and (a >= thr).any():
                self.iso[k] = a >= thr
        self.peeled = {k: m for k, m in self.iso.items() if k not in self.vis}

    def id_unreliable(self):
        """<use> leaves whose id-map pixels do not match their real footprint (e.g. symbol viewBox).

        These are treated like occluded leaves and use their isolated mask only."""
        ids = self.an['ids']
        bad = set()
        for k in sorted(self.vis):
            if self.an['elems'][k]['tag'] != 'use' or k not in self.iso:
                continue
            m, iso = self.masks[k], self.iso[k]
            ghost = int((iso & (ids != k) & ~(ids > k)).sum())
            phantom = int((m & ~dil(iso, 3)).sum())
            if (ghost > 20 and ghost > 0.2 * iso.sum()) or (phantom > 20 and phantom > 0.2 * m.sum()):
                bad.add(k)
        if bad:
            log('use_id_map_unreliable')
            for k in bad:
                self.vis.discard(k)
                self.masks.pop(k, None)
                self.peeled[k] = self.iso[k]
        self.id_bad = bad

    def drawable(self, k):
        if self.R is None or not self.R.ok:
            return False
        for p in self.R.parts.get(k, []):
            st = self.R.state.get(p['key'], {})
            if st.get('display', ('inline',))[0] == 'none' or st.get('visibility', ('visible',))[0] in ('hidden', 'collapse'):
                continue
            if p['text'] or rgb_of(st.get('fill', ('black',))[0]) is not None or rgb_of(st.get('stroke', ('none',))[0]) is not None:
                return True
        return False

    def rendered(self):
        """Leaves that paint pixels, visible or occluded."""
        return self.vis | set(self.peeled)

    def full_masks(self):
        """Isolated antialiased mask, else the id-map mask."""
        return {k: self.iso.get(k, self.masks.get(k)) for k in self.rendered() if k in self.iso or k in self.masks}

    def unresolved(self):
        """Drawable leaves with no id-map pixels (sub-pixel or off-canvas). Never members, protected as outsiders."""
        return {k for k in range(len(self.an['elems'])) if k not in self.vis and k not in self.peeled and self.drawable(k)}

    def mask(self, k):
        return self.masks.get(k) if k in self.masks else self.iso.get(k)

    def font_px(self, key):
        """Absolute font size in user px (default 12pt)."""
        st = self.R.state.get(key, {})
        ch = self.R.chain.get(key, (key,))
        par = ch[-2] if len(ch) > 1 else None
        pf = self.font_px(par) if par is not None else 16.0
        v = st.get('font-size', (None,))[0]
        if v is None:
            return pf
        s = v.strip().lower()
        if s.endswith('%'):
            x = _num(s[:-1]);
            return pf * x / 100 if x is not None else pf
        x = parse_len(s, pf)
        return x if x is not None else pf

    def eff(self, part, prop):
        """Is prop visible on this part?"""
        st = self.R.state.get(part['key'], {})
        if prop == 'font-size':
            return part['text']
        if prop == 'fill':
            if part['tag'] == 'line':
                return False
            if _num(st.get('fill-opacity', ('1',))[0].rstrip('%'), 1) == 0:
                return False
            return rgb_of(st.get('fill', ('black',))[0]) is not None
        sw = parse_len(st.get('stroke-width', ('1',))[0], self.font_px(part['key']))
        if sw is not None and sw <= 0:
            return False
        if _num(st.get('stroke-opacity', ('1',))[0].rstrip('%'), 1) == 0:
            return False
        return rgb_of(st.get('stroke', ('none',))[0]) is not None

    def vis_value(self, part, prop):
        """Canvas value of a part, used to form kinds."""
        st = self.R.state.get(part['key'], {})
        if prop in ('fill', 'stroke'):
            return rgb_of(st.get(prop, ('black' if prop == 'fill' else 'none',))[0])
        M = ctm_of_key(self.R, self.own, part['key'])
        sc = lin_scale(M)
        fp = self.font_px(part['key'])
        if prop == 'stroke-width':
            v = parse_len(st.get('stroke-width', ('1',))[0], fp)
            return None if v is None else round(v * sc, 2)
        if prop == 'stroke-dasharray':
            v = st.get('stroke-dasharray', ('none',))[0].strip().lower()
            if v in ('none', ''):
                return 'none'
            xs = [parse_len(x, fp) for x in re.split(r'[\s,]+', v) if x]
            if not xs or any(x is None for x in xs) or sum(xs) <= 0:
                return 'none'
            return tuple(round(x * sc, 1) for x in xs)
        if prop == 'font-size':
            return round(fp * sc, 1)
        return None

    def src(self, part, prop):
        st = self.R.state.get(part['key'], {})
        return st.get(prop, (None, DEFAULT_SRC))[1]

    def leaf_value(self, k, prop):
        """Value of leaf k for prop (None if not visible, 'MIXED' if parts differ)."""
        vals = {self.vis_value(p, prop) for p in self.R.parts.get(k, []) if self.eff(p, prop)}
        if not vals:
            return None
        return vals.pop() if len(vals) == 1 else 'MIXED'


# --- geometry helpers
_NUMS = re.compile(r'[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?')


def path_endpoints(d):
    """First and last point of a path in user units, or None."""
    toks = re.findall(r'[MmLlHhVvCcSsQqTtAaZz]|[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?', d or '')
    cur, start, first, cmd, i = (0.0, 0.0), (0.0, 0.0), None, None, 0
    npar = {'m': 2, 'l': 2, 'h': 1, 'v': 1, 'c': 6, 's': 4, 'q': 4, 't': 2, 'a': 7, 'z': 0}
    try:
        while i < len(toks):
            t = toks[i]
            if re.fullmatch(r'[A-Za-z]', t):
                cmd = t; i += 1
                if cmd in 'Zz':
                    cur = start
                    continue
            if cmd is None:
                return None
            k = npar[cmd.lower()]
            a = [float(x) for x in toks[i:i + k]]
            if len(a) < k:
                break
            i += k
            rel = cmd.islower()
            c = cmd.lower()
            if c == 'h':
                cur = (cur[0] * rel + a[0], cur[1])
            elif c == 'v':
                cur = (cur[0], cur[1] * rel + a[0])
            else:
                x, y = a[-2], a[-1]
                cur = (cur[0] + x, cur[1] + y) if rel else (x, y)
            if c == 'm':
                start = cur
                if first is None:
                    first = cur
                cmd = 'l' if rel else 'L'
    except (ValueError, KeyError):
        return None
    return (first, cur) if first is not None else None


def apply_pt(M, p):
    v = M @ np.array([p[0], p[1], 1.0])
    return (float(v[0]), float(v[1]))


def bbox(m):
    ys, xs = np.nonzero(m)
    return (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())) if len(xs) else None


def barea(bb):
    return (bb[2] - bb[0] + 1) * (bb[3] - bb[1] + 1)


# --- intents from the reference render
def gt_semantics(G):
    """Kinds, visual groups and connectors of the reference program G."""
    E, ids = G.an['elems'], G.an['ids']
    vis = sorted(k for k in G.vis if not E[k]['bg'])
    nvis = len(vis)
    role = {k: E[k]['cls'] for k in vis}
    bb = {k: bbox(G.masks[k]) for k in vis}
    val = {p: {k: G.leaf_value(k, p) for k in vis} for p in STYLE_PROPS}
    kinds = []
    for p in STYLE_PROPS:
        grp = {}
        for k in vis:
            v = val[p][k]
            if v is None or v == 'MIXED':
                continue
            if p == 'font-size' and role[k] != 'text':
                continue
            if p in ('stroke-width', 'stroke-dasharray') and role[k] == 'text':
                continue
            if p == 'stroke-dasharray' and v == 'none':
                continue
            grp.setdefault((role[k], v), []).append(k)
        for (rl, v), mem in sorted(grp.items(), key=lambda x: str(x[0])):
            if 2 <= len(mem) < KIND_MAX * nvis:
                kinds.append({'prop': p, 'role': rl, 'value': v, 'mem': sorted(mem)})
    tag = {k: E[k]['tag'] for k in vis}

    def has_fill(k):
        return val['fill'][k] not in (None,)

    def closed(k):
        if role[k] != 'graphic':
            return False
        if tag[k] in ('rect', 'circle', 'ellipse', 'polygon'):
            return True
        if tag[k] in ('path', 'polyline') and has_fill(k):
            return True
        if tag[k] == 'path':
            vn = G.doc.leaf_node[k]
            return bool(re.search(r'[zZ]\s*$', G.doc.aval(vn, 'd') or ''))
        return False
    shapes = [k for k in vis if closed(k) and bb[k] is not None]
    groups = []
    for c in shapes:
        if barea(bb[c]) < 400:
            continue
        x0, y0, x1, y1 = bb[c]
        inside = []
        for x in vis:
            if x == c or bb[x] is None:
                continue
            ys, xs = np.nonzero(G.masks[x])
            if np.mean((xs >= x0) & (xs <= x1) & (ys >= y0) & (ys <= y1)) >= CONTAIN and barea(bb[x]) < 0.6 * barea(bb[c]):
                inside.append(x)
        if inside:
            groups.append({'c': c, 'mem': sorted([c] + inside)})
    # connectors: marker, or an endpoint within CONN_PX of a closed shape
    dts = {}

    def near(c, pt):
        if c not in dts:
            dts[c] = distance_transform_edt(~G.masks[c])
        x, y = int(round(pt[0])), int(round(pt[1]))
        H_, W_ = ids.shape
        if not (0 <= x < W_ and 0 <= y < H_):
            return False
        return dts[c][y, x] <= CONN_PX
    conns = {}
    for k in vis:
        if role[k] != 'graphic' or closed(k) or tag[k] not in ('line', 'polyline', 'path'):
            continue
        vn = G.doc.leaf_node[k]
        M = G.own.get(vn, np.eye(3))
        ends = None
        if tag[k] == 'line':
            ends = ((parse_len(G.doc.aval(vn, 'x1')) or 0.0, parse_len(G.doc.aval(vn, 'y1')) or 0.0),
                    (parse_len(G.doc.aval(vn, 'x2')) or 0.0, parse_len(G.doc.aval(vn, 'y2')) or 0.0))
        elif tag[k] == 'polyline':
            xs = [float(x) for x in _NUMS.findall(G.doc.aval(vn, 'points') or '')]
            if len(xs) >= 4:
                ends = ((xs[0], xs[1]), (xs[-2], xs[-1]))
        else:
            ends = path_endpoints(G.doc.aval(vn, 'd'))
        mk = any(G.R.state.get(p['key'], {}).get(m, ('none',))[0] not in ('none', '') for p in G.R.parts.get(k, [])
                 for m in ('marker-start', 'marker-end', 'marker-mid'))
        att = set()
        if ends:
            ce = [apply_pt(M, e) for e in ends]
            att = {c for c in shapes if c != k and any(near(c, e) for e in ce)}
        if mk or att:
            conns[k] = att
    return {'vis': vis, 'role': role, 'kinds': kinds, 'groups': groups, 'conns': conns, 'shapes': shapes, 'val': val, 'bb': bb}


def _pick(rng, L, n):
    return [L[i] for i in sorted(rng.choice(len(L), min(n, len(L)), replace=False))] if L else []


def nonce_colour(G, sem):
    have = set()
    for p in ('fill', 'stroke'):
        for v in sem['val'][p].values():
            if isinstance(v, tuple):
                have.add(v)
    for c in NONCE_COLS:
        rc = rgb_of(c)
        if all(max(abs(a - b) for a, b in zip(rc, h_)) > 80 for h_ in have):
            return c
    return max(NONCE_COLS, key=lambda c: min([max(abs(a - b) for a, b in zip(rgb_of(c), h_)) for h_ in have] or [999]))


def make_intents(G, sem, sid):
    """Intent list seeded by sid. Members are reference leaf indices."""
    out = []
    w, h = G.w, G.h
    nvis = len(sem['vis'])
    col = nonce_colour(G, sem)
    seed = lambda fam: np.random.RandomState(zlib.crc32((sid + '|' + fam).encode()) & 0x7fffffff)
    vg = []
    seen = set()
    for g in sem['groups']:
        m = frozenset(g['mem'])
        if 2 <= len(m) < KIND_MAX * nvis and m not in seen:
            seen.add(m); vg.append(g)
    dx, dy = int(round(0.04 * w)), int(round(0.03 * h))
    for g in _pick(seed('T_move'), vg, CAP['T_move']):
        out.append({'fam': 'T_move', 'mem': g['mem'], 'change': ('move', dx, dy), 'anchor': g['c']})
    for g in _pick(seed('H3_scale'), vg, CAP['H3_scale']):
        x0, y0, x1, y1 = sem['bb'][g['c']]
        out.append({'fam': 'H3_scale', 'mem': g['mem'], 'change': ('scale', SCALE_K, (x0 + x1 + 1) / 2.0, (y0 + y1 + 1) / 2.0), 'anchor': g['c']})
    # H1: closed shape with its labels and attached connectors
    dl, seen = [], set()
    for c in sem['shapes']:
        if barea(sem['bb'][c]) < 400:
            continue
        g = next((x for x in sem['groups'] if x['c'] == c), None)
        inner = set(g['mem']) if g else {c}
        cn = {k for k, att in sem['conns'].items() if att & inner and k not in inner}
        S = frozenset(inner | cn)
        has_lab = any(sem['role'][x] == 'text' for x in inner)
        if (has_lab or cn) and 2 <= len(S) < KIND_MAX * nvis and S not in seen:
            seen.add(S); dl.append({'mem': sorted(S), 'c': c, 'n_conn': len(cn), 'label': has_lab})
    for g in _pick(seed('H1_del'), dl, CAP['H1_del']):
        out.append({'fam': 'H1_del', 'mem': g['mem'], 'change': ('delete',), 'anchor': g['c'], 'n_conn': g['n_conn']})
    rk = [k for k in sem['kinds'] if k['prop'] in ('fill', 'stroke')]
    for k in _pick(seed('T_recol'), rk, CAP['T_recol']):
        out.append({'fam': 'T_recol', 'mem': k['mem'], 'prop': k['prop'], 'change': ('set', col), 'kind': [k['prop'], k['role'], str(k['value'])]})
    sk = [k for k in sem['kinds'] if k['prop'] in ('stroke-width', 'stroke-dasharray', 'font-size')]
    for k in _pick(seed('H4_style'), sk, CAP['H4_style']):
        kk = {'stroke-width': WIDTH_K, 'stroke-dasharray': DASH_K, 'font-size': FONT_K}[k['prop']]
        out.append({'fam': 'H4_style', 'mem': k['mem'], 'prop': k['prop'], 'change': ('mul', kk), 'kind': [k['prop'], k['role'], str(k['value'])]})
    rng = seed('C_label')
    T = [k for k in sem['vis'] if sem['role'][k] == 'text' and G.doc.leaf_node[k] is not None and _norm_text(G, k)]
    for k in _pick(rng, T, CAP['C_label']):
        s = _norm_text(G, k)
        n_ns = len(re.sub(r'\s', '', s))
        dig = ''.join(str(d) for d in rng.randint(0, 10, max(n_ns, 2)))
        nonce = ('XQ' + dig)[:n_ns]
        if nonce.lower() == re.sub(r'\s', '', s):
            nonce = ('QX' + dig)[:n_ns]
        out.append({'fam': 'C_label', 'mem': [k], 'change': ('label', nonce), 'str': s})
    single = lambda v: v is not None and v != 'MIXED'
    one = [k for k in sem['vis'] if sem['role'][k] == 'graphic' and
           (single(sem['val']['fill'][k]) or (sem['val']['fill'][k] is None and single(sem['val']['stroke'][k])))]
    for k in _pick(seed('C_recol1'), one, CAP['C_recol1']):
        p = 'fill' if sem['val']['fill'][k] not in (None, 'MIXED') else 'stroke'
        out.append({'fam': 'C_recol1', 'mem': [k], 'prop': p, 'change': ('set', col)})
    for i, it in enumerate(out):
        it['id'] = '%s#%d' % (it['fam'], i)
    return out


def _norm_text(G, k):
    vn = G.doc.leaf_node[k]
    n = G.doc.nodes[vn]
    raw = G.doc.b[n['tag_end']:n['close'] or n['tag_end']]
    t = re.sub(rb'<[^>]*>', b' ', raw).decode('utf-8', 'replace')
    return re.sub(r'\s+', ' ', html.unescape(t)).strip().lower()


# --- mapping reference members to program elements
def _crop(m, T):
    ys, xs = np.nonzero(m)
    if not len(ys):
        return None
    H, W = m.shape
    y0, y1, x0, x1 = max(ys.min() - T, 0), min(ys.max() + T + 1, H), max(xs.min() - T, 0), min(xs.max() + T + 1, W)
    c = m[y0:y1, x0:x1]
    return (y0, x0, binary_dilation(c, iterations=T) if T else c)


def _ov(a, b):
    """(|A & B|, |A|, |B|) of two crops"""
    (ay, ax, am), (by, bx, bm) = a, b
    y0, x0 = max(ay, by), max(ax, bx)
    y1, x1 = min(ay + am.shape[0], by + bm.shape[0]), min(ax + am.shape[1], bx + bm.shape[1])
    if y1 <= y0 or x1 <= x0:
        return 0, int(am.sum()), int(bm.sum())
    i = int((am[y0 - ay:y1 - ay, x0 - ax:x1 - ax] & bm[y0 - by:y1 - by, x0 - bx:x1 - bx]).sum())
    return i, int(am.sum()), int(bm.sum())


def loc_tol(shape, rel=0.012):
    return max(6, int(round(rel * float(np.hypot(*shape)))))


def map_program(G, P, rel=0.012):
    """-> (assign {P leaf: GT leaf}, covered {GT leaf: bool}, T).

    Hungarian matching on dilated masks, then leftover P leaves go to the GT element containing them.
    A GT element is covered when its P leaves cover >= 80% of it."""
    T = loc_tol(G.an['ids'].shape, rel)
    GE, PE = G.an['elems'], P.an['elems']
    GF, PF = G.full_masks(), P.full_masks()
    # include GT leaves the id map misses, so their copies in P are not pushed onto neighbours
    gk = [k for k in sorted(GF) if not GE[k]['bg']]
    pk = [j for j in sorted(PF) if not PE[j]['bg']]
    gc = {k: _crop(GF[k], T) for k in gk}
    pc = {j: _crop(PF[j], T) for j in pk}
    gk = [k for k in gk if gc[k] is not None]; pk = [j for j in pk if pc[j] is not None]
    if not gk or not pk:
        return {}, {k: False for k in gk}, T
    IoU = np.zeros((len(pk), len(gk)))
    for a, j in enumerate(pk):
        for c, k in enumerate(gk):
            if PE[j]['cls'] != GE[k]['cls']:
                continue
            i, na, nb = _ov(pc[j], gc[k])
            if i:
                IoU[a, c] = i / (na + nb - i)
    vis_b = np.array([0.01 if j in P.vis else 0.0 for j in pk])      # prefer visible copies
    M = np.where(IoU >= 0.3, IoU + vis_b[:, None], 0.0)
    r, c = linear_sum_assignment(-M)
    assign = {pk[a]: gk[b] for a, b in zip(r, c) if M[a, b] >= 0.3}
    # leftover P leaves go to the GT element containing them (same class >= .6, other >= .8), ties by IoU
    for a, j in enumerate(pk):
        if j in assign:
            continue
        cand = []
        for c, k in enumerate(gk):
            i, na, nb = _ov(pc[j], gc[k])
            if not i:
                continue
            ct = i / max(na, 1)
            if ct >= (0.6 if PE[j]['cls'] == GE[k]['cls'] else 0.8):
                cand.append((ct, i / (na + nb - i), k))
        if cand:
            top = max(x[0] for x in cand)
            assign[j] = max((x for x in cand if x[0] >= top - 0.1), key=lambda x: (x[1], x[0]))[2]
    covered = {}
    for k in gk:
        js = [j for j, g in assign.items() if g == k]
        if not js:
            covered[k] = False; continue
        y0, x0, gm = gc[k]
        F = GF[k][y0:y0 + gm.shape[0], x0:x0 + gm.shape[1]]
        U = np.zeros_like(F)
        for j in js:
            U |= PF[j][y0:y0 + gm.shape[0], x0:x0 + gm.shape[1]]
        U = binary_dilation(U, iterations=T) if U.any() else U
        covered[k] = bool((U & F).sum() >= 0.8 * F.sum())
    return assign, covered, T


def merged_members(G, P, assign, covered, T, want=None):
    """{uncovered GT leaf: P leaf} for GT elements drawn inside a P element assigned to another GT element.

    Example: one <path> for several boxes. Fusion with a non-member makes the intent infeasible."""
    GF, PF = G.full_masks(), P.full_masks()
    GE, PE = G.an['elems'], P.an['elems']
    H, W = G.an['ids'].shape
    pbb = {j: bbox(m) for j, m in PF.items() if m is not None and not PE[j]['bg']}
    out = {}
    for k, cv in covered.items():
        if cv or (want is not None and k not in want):
            continue
        gm = GF.get(k)
        if gm is None or not gm.any():
            continue
        bb = bbox(gm)
        y0, y1, x0, x1 = max(bb[1] - T, 0), min(bb[3] + T + 1, H), max(bb[0] - T, 0), min(bb[2] + T + 1, W)
        g_c = gm[y0:y1, x0:x1]
        g_r = dil(g_c, 1)
        n = g_c.sum()
        for j, pb in pbb.items():
            if assign.get(j) in (None, k) or PE[j]['cls'] != GE[k]['cls'] or pb is None:
                continue
            if pb[0] > x1 or pb[2] < x0 or pb[1] > y1 or pb[3] < y0:
                continue
            pm = PF[j]
            ya, yb, xa, xb = max(y0 - T, 0), min(y1 + T, H), max(x0 - T, 0), min(x1 + T, W)
            p_big = dil(pm[ya:yb, xa:xb], T)[y0 - ya:y0 - ya + (y1 - y0), x0 - xa:x0 - xa + (x1 - x0)]
            if (p_big & g_c).sum() < 0.8 * n:
                continue
            p_r = dil(pm[y0:y1, x0:x1], 1)
            if (p_r & g_r).sum() >= 0.8 * max((p_r | g_r).sum(), 1):
                out[k] = j
                break
    return out


# --- style cost: candidates, reach, pins, ILP
def _site_span(P, src):
    """Editable literal span of a source, or None."""
    kind, ref = src[0], src[1]
    if ref is None:
        return None
    doc = P.doc
    if ref[0] == 'attr':
        return doc.nodes[ref[1]]['attr'].get(ref[2])
    if ref[0] == 'style':
        if ref[2] is None:
            return None
        d = doc.nodes[ref[1]]['style_decls'][ref[2]]
        return (d[2], d[3])
    if ref[0] == 'css':
        if ref[1] is None or ref[2] is None:
            return None
        d = doc.rules[ref[1]]['decls'][ref[2]]
        return (d[2], d[3])
    return None


def _site_key(src):
    return (src[0].rstrip('!'),) + tuple(src[1][1:]) if src[1] is not None else None


def _vn(key):
    return key[0] if isinstance(key, tuple) else key


def _pos(chain, key):
    try:
        return chain.index(key)
    except ValueError:
        return None


def _leaf_key(P, part):
    vn = P.doc.leaf_node[part['leaf']]
    return vn


def _is_text(P, j):
    """Leaf j draws real text (a <text>, or a <use> of text)."""
    if P.an['elems'][j]['cls'] == 'text':
        return True
    return P.R is not None and P.R.ok and any(q['text'] for q in P.R.parts.get(j, []))


def _single_use(P, key):
    """True if every <use> on the instance path has a target no other <use> references."""
    if not isinstance(key, tuple):
        return True
    R = P.R
    if not hasattr(R, 'use_refs'):
        cnt, tgt, undrawn = {}, {}, set()
        for vn, w in R.W.items():
            el = w.etree_element
            if el.tag == NS + 'use':
                h = el.get(XLINK) or el.get('href') or ''
                if h.startswith('#'):
                    cnt[h[1:]] = cnt.get(h[1:], 0) + 1
                    tgt[vn] = h[1:]
            i_ = el.get('id')
            n_ = P.doc.nodes[vn]
            if i_ and (n_['in_skip'] or n_['name'] in SKIP):
                undrawn.add(i_)                       # referenced but not drawn in place
        R.use_refs, R.use_tgt, R.use_undrawn = cnt, tgt, undrawn
    try:
        path = [int(u) for u in str(key[1]).split('/')]
    except ValueError:
        return False
    return all(R.use_tgt.get(u) is not None and R.use_refs.get(R.use_tgt[u], 0) == 1 and R.use_tgt[u] in R.use_undrawn
               for u in path)


def pin_node(P, part, prop):
    """Node where an inline override can restore this outsider part, or None (shared <use> content)."""
    s = P.src(part, prop)
    d = s[2]
    L = _leaf_key(P, part)
    ch = part['chain']
    if isinstance(part['key'], tuple):                  # inside a <use> instance
        if not isinstance(d, tuple):
            return L
        # content used by this <use> only can be pinned in place
        return _vn(part['key']) if _single_use(P, part['key']) else None
    if d is None:
        return L
    pd, pl = _pos(ch, d), _pos(ch, L)
    if pd is None or pl is None:
        return L
    return _vn(d) if pd >= pl else L


def reach_E2(P, X, part, prop):
    """Does an inline declaration added at node X reach part?"""
    ch = part['chain']
    xs = [i for i, k in enumerate(ch) if _vn(k) == X]
    if not xs:
        return False
    px = xs[-1]
    s = P.src(part, prop)
    if s[0] == 'default' or s[2] is None:
        return True
    pd = _pos(ch, s[2])
    if pd is None:
        return True
    if pd < px:
        return True
    if pd == px:
        return RANK[s[0]] <= 3
    return False


def reach_E3(P, rid, part, prop, rule_hits):
    """Does a declaration appended to css rule rid reach part?"""
    hits = rule_hits.get(rid, {})
    ch = part['chain']
    s = P.src(part, prop)
    pd = _pos(ch, s[2]) if s[2] is not None else -1
    if pd is None:
        pd = -1
    for i in range(len(ch) - 1, -1, -1):
        m = _vn(ch[i])
        if m not in hits:
            continue
        if pd < i:
            return True
        if pd == i:
            if s[0] == 'attr':
                return True
            if s[0] == 'css' and tuple(hits[m]) > tuple(s[3][1:]):
                return True
        return False
    return False


def rule_hits(P):
    """{rule id: {vn: (max specificity, order)}} for rules with a normal declaration."""
    out = {}
    R = P.R
    for rid, sels in R.rule_sel.items():
        if not sels:
            continue
        hits = {}
        for vn, wr in R.W.items():
            best = None
            for sel, spec, order in sels:
                try:
                    if sel.test(wr):
                        best = max(best, (spec, order)) if best else (spec, order)
                except Exception:
                    pass
            if best:
                hits[vn] = best
        out[rid] = hits
    return out


def rule_functional(P, rid):
    """A rule counts as an add-site only if blanking its body changes the render. Over the cap it does not count."""
    fc = P.__dict__.setdefault('func', {})
    if rid in fc:
        return fc[rid]
    if len(fc) >= FUNC_CAP:
        log('functional_cap')
        return False
    r = P.doc.rules[rid]
    a = P.render_edits(Edits(P.doc).replace(r['body'][0], r['body'][1], b''))
    ok = a is not None and bool(chg(P.an['render'], a['render']).any())
    if not ok:
        log('noop_rule')
    fc[rid] = ok
    return ok


def _lit_value(P, part, prop):
    return P.R.state.get(part['key'], {}).get(prop, (None,))[0]


def _abs_new(P, part, prop, change):
    """New absolute value of a member part under the reference edit."""
    if change[0] == 'set':
        return change[1]
    k = change[1]
    st = P.R.state.get(part['key'], {})
    fp = P.font_px(part['key'])
    if prop == 'font-size':
        return fmt_num(fp * k) + 'px'
    if prop == 'stroke-width':
        v = parse_len(st.get('stroke-width', ('1',))[0], fp)
        return fmt_num((v if v is not None else 1.0) * k)
    if prop == 'stroke-dasharray':
        v = st.get('stroke-dasharray', ('none',))[0]
        xs = [parse_len(x, fp) for x in re.split(r'[\s,]+', v.strip()) if x]
        if not xs or any(x is None for x in xs):
            return None
        return ','.join(fmt_num(x * k) for x in xs)
    return None


def _new_literal(lit, change):
    if change[0] == 'set':
        return change[1]
    return scale_literal(lit, change[1]) if lit else None


def style_candidates(P, prop, mem_parts, out_parts, change, hits):
    """Candidate edits and the member and outsider parts each reaches."""
    cands = []
    seen = set()
    vk = getattr(P.R, 'value_keyed', set())
    # E1: change the literal of a source of a member part
    for q in mem_parts:
        s = P.src(q, prop)
        sp = _site_span(P, s)
        if sp is None:
            continue
        if s[1] is not None and s[1][0] == 'css' and s[1][1] in vk:
            continue                            # value-keyed rules are not sources
        kk = ('E1',) + tuple(sp)
        if kk in seen:
            continue
        seen.add(kk)
        lit = P.doc.b[sp[0]:sp[1]].decode('utf-8', 'replace')
        nv = _new_literal(lit, change)
        if nv is None:
            continue
        sk = _site_key(s)
        reach = lambda qq, sk=sk: _site_key(P.src(qq, prop)) == sk
        cands.append({'kind': 'E1', 'span': sp, 'new': nv, 'src': s, 'reach': reach})
    # E2: inline declaration at a node of a member chain
    nodes = []
    for q in mem_parts:
        for kx in q['chain']:
            vn = _vn(kx)
            if vn not in nodes:
                nodes.append(vn)
    for X in nodes:
        n = P.doc.nodes[X]
        if n['name'] in ('style', 'defs') or X == P.doc.root and False:
            continue
        if change[0] == 'set':
            nv = change[1]
        else:
            lit = P.R.state.get(X, {}).get(prop, (None,))[0]
            if lit is None:
                lit = {'stroke-width': '1', 'font-size': '12pt'}.get(prop)
            nv = scale_literal(lit, change[1]) if lit else None
            if nv is not None and prop == 'font-size' and re.search(r'(em|ex|%)\s*$', lit.strip()):
                nv = None                      # relative size, scaling would compound
        if nv is None:
            continue
        cands.append({'kind': 'E2', 'vn': X, 'new': nv, 'reach': lambda qq, X=X: reach_E2(P, X, qq, prop)})
    # E3: declaration appended to an existing functional rule matching a member chain node
    chain_vns = set(nodes)
    for rid, hv in hits.items():
        if not (set(hv) & chain_vns):
            continue
        r = P.doc.rules[rid]
        if any(d[0] == prop for d in r['decls']):
            continue                            # already declares prop (an E1 site)
        if rid in vk:
            continue                            # value-keyed rule
        if not rule_functional(P, rid):
            continue                            # no-op rule
        reach = lambda qq, rid=rid: reach_E3(P, rid, qq, prop, hits)
        mlits = {(_lit_value(P, q, prop) or '').strip() for q in mem_parts if reach(q)}
        if not mlits:
            continue
        if change[0] == 'set':
            nv = change[1]
        else:
            if len(mlits) != 1:
                continue
            nv = scale_literal(mlits.pop() or {'stroke-width': '1', 'font-size': '12pt'}.get(prop, ''), change[1])
        if nv is None:
            continue
        cands.append({'kind': 'E3', 'rid': rid, 'new': nv, 'reach': reach})
    for c in cands:
        c['mem'] = [i for i, q in enumerate(mem_parts) if c['reach'](q)]
        c['out'] = [i for i, q in enumerate(out_parts) if c['reach'](q)]
    return [c for c in cands if c['mem']]


def solve_cover(cands, n_mem, out_pin):
    """ILP: fewest edits plus pins that reach every member part. -> (cost, chosen, pin nodes) or None."""
    from scipy.optimize import milp, LinearConstraint, Bounds
    from scipy.sparse import lil_matrix
    usable = [i for i, c in enumerate(cands) if all(out_pin[q] is not None for q in c['out'])]
    if not usable:
        return None
    covered = set()
    for i in usable:
        covered |= set(cands[i]['mem'])
    if len(covered) < n_mem:
        return None
    pins = sorted({out_pin[q] for i in usable for q in cands[i]['out']})
    pidx = {p: j for j, p in enumerate(pins)}
    nx, ny = len(usable), len(pins)
    rows = []
    A = lil_matrix((n_mem + sum(len({out_pin[q] for q in cands[i]['out']}) for i in usable), nx + ny))
    lo, r = [], 0
    for m in range(n_mem):
        for a, i in enumerate(usable):
            if m in cands[i]['mem']:
                A[r, a] = 1
        lo.append(1); r += 1
    for a, i in enumerate(usable):
        for p in sorted({out_pin[q] for q in cands[i]['out']}):
            A[r, nx + pidx[p]] = 1; A[r, a] = -1; lo.append(0); r += 1
    cost = np.ones(nx + ny)
    # tie-break: prefer literal changes and fewer pins
    for a, i in enumerate(usable):
        cost[a] += {'E1': 0.0, 'E3': 1e-4, 'E2': 2e-4}[cands[i]['kind']]
    res = milp(cost, constraints=LinearConstraint(A.tocsr(), lb=np.array(lo, float), ub=np.inf),
               integrality=np.ones(nx + ny), bounds=Bounds(0, 1))
    if res.x is None:
        return None
    x = np.round(res.x).astype(int)
    chosen = [usable[a] for a in range(nx) if x[a]]
    pin_nodes = [pins[j] for j in range(ny) if x[nx + j]]
    return len(chosen) + len(pin_nodes), chosen, pin_nodes


# --- move / scale: tree DP over added transforms
def _drawn_tree(P):
    doc = P.doc
    kids = {}
    for n in doc.nodes:
        if n['in_skip'] or n['name'] in SKIP and n['i'] != doc.root:
            continue
        kids[n['i']] = [c for c in n['kids'] if not doc.nodes[c]['in_skip'] and doc.nodes[c]['name'] not in SKIP]
    return kids


def toggle_dp(P, members, rendered):
    """Fewest added transforms that move every rendered member and no rendered outsider. -> (cost, [(vn, state)])."""
    doc = P.doc
    kids = _drawn_tree(P)
    want = {}
    for k in rendered:
        vn = doc.leaf_node[k]
        if vn is not None:
            want[vn] = 1 if k in members else 0
    bad = {n['i'] for n in doc.nodes if any(d[0] == 'transform' for d in n['style_decls'])}
    memo = {}
    order = []
    st = [doc.root]
    while st:
        x = st.pop(); order.append(x); st.extend(kids.get(x, []))
    INF = 10 ** 6
    # a wrapper holding every rendered leaf is treated like the root and cannot take a transform
    cnt = {}
    for x in reversed(order):
        cnt[x] = (1 if x in want else 0) + sum(cnt.get(c, 0) for c in kids.get(x, []) if not (x in want))
    rootlike = {x for x, c_ in cnt.items() if c_ == len(want) and len(want) > 1}
    for x in reversed(order):
        if x in want and not kids.get(x):
            d = want[x]
            memo[x] = ((0 if d == 0 else 1), (0 if d == 1 else 1)) if x not in bad else ((0 if d == 0 else INF), (0 if d == 1 else INF))
            continue
        if x in want:                                   # leaf with children (text / use)
            d = want[x]
            memo[x] = ((0 if d == 0 else 1), (0 if d == 1 else 1)) if x not in bad else ((0 if d == 0 else INF), (0 if d == 1 else INF))
            continue
        c0 = sum(memo[c][0] for c in kids.get(x, []) if c in memo)
        c1 = sum(memo[c][1] for c in kids.get(x, []) if c in memo)
        if x == doc.root or x in bad or x in rootlike:
            memo[x] = (c0, c1)
        else:
            memo[x] = (min(c0, 1 + c1), min(c1, 1 + c0))
    plan = []

    def rec(x, s):
        if x in want:
            d = want[x]
            if s != d:
                plan.append((x, s))
            return
        ch = [c for c in kids.get(x, []) if c in memo]
        c_keep = sum(memo[c][s] for c in ch)
        c_tog = 1 + sum(memo[c][1 - s] for c in ch)
        if x != doc.root and x not in bad and x not in rootlike and c_tog < c_keep:
            plan.append((x, s))
            for c in ch:
                rec(c, 1 - s)
        else:
            for c in ch:
                rec(c, s)
    rec(doc.root, 0)
    cost = memo[doc.root][0]
    return (cost if cost < INF else None), plan


def delete_cover(P, members, rendered, safe=True):
    """Maximal subtrees whose rendered leaves are all members. -> list of vns (cost = len)."""
    doc = P.doc
    kids = _drawn_tree(P)
    leaf_of = {doc.leaf_node[k]: k for k in range(len(doc.leaves)) if doc.leaf_node[k] is not None}
    refs = set(re.findall(rb'(?:href\s*=\s*["\']#|url\(\s*["\']?#)([^"\')\s]+)', doc.b))
    memo = {}

    def info(x):
        if x in memo:
            return memo[x]
        if x in leaf_of:
            k = leaf_of[x]
            r = (k in members, k in rendered and k not in members, doc.nodes[x]['name'] == 'style')
        else:
            m, o, s_ = False, False, doc.nodes[x]['name'] == 'style'
            for c in doc.nodes[x]['kids']:
                a, b_, c_ = info(c)
                m |= a; o |= b_; s_ |= c_
            r = (m, o, s_)
        memo[x] = r
        return r

    def ids_in(x):
        out = set()
        for y in doc.subtree(x):
            v = doc.aval(y, 'id')
            if v:
                out.add(v.encode())
        return out
    out = []

    def rec(x):
        m, o, s_ = info(x)
        if not m:
            return
        if x != doc.root and not o and not (safe and (s_ or (ids_in(x) & refs and x not in leaf_of))):
            out.append(x); return
        if x in leaf_of:
            out.append(x); return
        for c in doc.nodes[x]['kids']:
            rec(c)
    rec(doc.root)
    return out


# --- perturbation footprints
def _colour_literals(doc):
    out = set()
    for m in re.finditer(rb'#[0-9a-fA-F]{3,8}\b|rgba?\([^)]*\)', doc.b):
        c = rgb_of(m.group(0).decode('ascii', 'replace'))
        if isinstance(c, tuple):
            out.add(c)
    return out


CODE_LV = (25, 65, 105, 145, 185, 225)


def readable_masks(P):
    """{visible leaf: id-map pixels that are really its paint}. Cached."""
    rm = P.__dict__.get('_readable')
    if rm is None:
        later_hidden = sorted(j for j in P.iso if j not in P.vis)
        rm = {}
        for k in P.vis:
            m = P.masks[k]
            for j in later_hidden:
                if j > k:
                    m = m & ~P.iso[j]
            rm[k] = m
        P._readable = rm
    return rm


def coded_footprints(P, prop):
    """Color sources by one re-render with every color literal set to a unique code color.

    -> (measured {leaf: set(site keys)}, coded site keys, agreement with the static cascade)"""
    key = ('coded', prop)
    if key in P.cache:
        return P.cache[key]
    sites = {}
    for k, parts in P.R.parts.items():
        for q in parts:
            s = P.src(q, prop)
            sp = _site_span(P, s)
            if sp is not None and rgb_of(P.doc.b[sp[0]:sp[1]].decode('utf-8', 'replace')) is not None:
                sites[_site_key(s)] = sp
    have = _colour_literals(P.doc)
    codes = [(r, g, b) for r in CODE_LV for g in CODE_LV for b in CODE_LV
             if all(max(abs(r - h[0]), abs(g - h[1]), abs(b - h[2])) > 15 for h in have)]
    measured = {k: set() for k in P.vis}
    # drop id-map pixels that a later leaf without id pixels really covers
    readable = readable_masks(P)
    sk = sorted(sites, key=str)
    for b0 in range(0, len(sk), max(1, len(codes))):
        batch = sk[b0:b0 + len(codes)]
        if not batch:
            break
        ed = Edits(P.doc)
        for i, s in enumerate(batch):
            ed.replace(sites[s][0], sites[s][1], _hex(codes[i]))
        ed.add_style(P.doc.root, 'shape-rendering:crispEdges;text-rendering:crispEdges')
        for n in P.doc.nodes:                      # drop filters everywhere, as the id render does
            if n['name'] != 'style':
                ed.add_style(n['i'], 'filter:none')
        a = P.render_edits(ed)
        P.probes += 1
        if a is None:
            break
        img = a['render'].astype(np.int16)
        idx = np.clip(np.round((img - 25) / 40.0), 0, 5).astype(np.int16)
        ok = (np.abs(img - (25 + 40 * idx)).max(-1) <= 6)
        lut = {c: i for i, c in enumerate(codes[:len(batch)])}
        cid = np.full(img.shape[:2], -1, np.int32)
        flat = (idx[..., 0] * 36 + idx[..., 1] * 6 + idx[..., 2])
        code_of_flat = np.full(216, -1, np.int32)
        for c, i in lut.items():
            code_of_flat[CODE_LV.index(c[0]) * 36 + CODE_LV.index(c[1]) * 6 + CODE_LV.index(c[2])] = i
        cid[ok] = code_of_flat[flat[ok]]
        for k in P.vis:
            v = cid[readable[k]]
            v = v[v >= 0]
            if not len(v):
                continue
            cnt = np.bincount(v, minlength=len(batch))
            for i in np.nonzero(cnt >= 3)[0]:                    # >= 3 exact code pixels = a real source
                measured[k].add(batch[i])
    ag = {'agree': 0, 'no_readout': 0, 'missing': 0, 'extra': 0}
    for k in P.vis:
        st = {_site_key(P.src(q, prop)) for q in P.R.parts.get(k, []) if P.eff(q, prop)}
        st = {x for x in st if x in sites}
        if st == measured[k]:
            ag['agree'] += 1
        elif measured[k] - st:
            ag['extra'] += 1                       # source missed by the static cascade
        elif not measured[k]:
            ag['no_readout'] += 1                  # too little paint to read
        else:
            ag['missing'] += 1
    out = (measured, set(sites), ag)
    P.cache[key] = out
    return out


def _crispen(P, ed):
    """Render color probes with crisp edges and no filters, so edge blending is not read as a change."""
    ed = ed.copy()
    ed.add_style(P.doc.root, 'shape-rendering:crispEdges;text-rendering:crispEdges')
    for n in P.doc.nodes:
        if n['name'] != 'style':
            ed.add_style(n['i'], 'filter:none')
    return ed


def changed_leaves(P, a, prop, base=None):
    """Visible leaves of P restyled in probe render a. base is the crisp render of the unedited program.

    Geometry properties count new pixels outside the leaf's footprint. Colors count changed pixels of the leaf."""
    base = base if base is not None else P.an
    out = set()
    if prop in ('fill', 'stroke'):
        C = chg(base['render'], a['render'])
        other = (base['ids'] >= 0)
        rm = readable_masks(P)
        for k in P.vis:
            # only the leaf's readable pixels count
            m = rm[k]
            same = m & (a['ids'] == k)
            core = same & ~dil(other & ~m, 2)
            ref = core if core.sum() >= 4 else same
            if (C & ref).sum() >= max(2, (0.02 if ref is core else 0.2) * ref.sum()):
                out.add(k)
        return out
    for k in P.vis:
        m = P.masks[k]
        # growth beyond the leaf's own footprint. Pixels exposed by a changed neighbour do not count
        gain = (a['ids'] == k) & ~m
        if k in P.iso:
            gain &= ~P.iso[k]
        if gain.sum() >= max(3, 0.02 * m.sum()):
            out.add(k)
    return out


def cand_edits(P, c, prop):
    ed = Edits(P.doc)
    if c['kind'] == 'E1':
        ed.replace(c['span'][0], c['span'][1], c['new'])
    elif c['kind'] == 'E2':
        ed.add_style(c['vn'], '%s:%s' % (prop, c['new']))
    else:
        ed.add_css(c['rid'], '%s:%s' % (prop, c['new']))
    return ed


# --- verification on the program's own render
def _leak(P, Ro0, Ro1, outsiders):
    area = P.w * P.h
    lk = int(chg(Ro0['render'], Ro1['render']).sum())
    worst = 0.0
    bad = 0
    for k in outsiders:
        m0 = Ro0['ids'] == k
        n0 = m0.sum()
        if not n0:
            continue
        x = (m0 ^ (Ro1['ids'] == k)).sum()
        if x > max(3, 0.01 * n0):
            bad += 1
        worst = max(worst, x / n0)
    return {'leak_px': lk, 'leak_ok': lk <= max(6, 0.0002 * area) and bad == 0, 'mask_bad': bad, 'mask_worst': round(worst, 4)}


def _shift(a, dy, dx, fill):
    out = np.full_like(a, fill)
    H, W = a.shape[:2]
    ys, yd = (slice(0, H - dy), slice(dy, H)) if dy >= 0 else (slice(-dy, H), slice(0, H + dy))
    xs, xd = (slice(0, W - dx), slice(dx, W)) if dx >= 0 else (slice(-dx, W), slice(0, W + dx))
    out[yd, xd] = a[ys, xs]
    return out


def _best_shift(m0, m1, R):
    """Integer (dy, dx) within +-R that best moves m0 onto m1."""
    from scipy.signal import fftconvolve
    if not m0.any() or not m1.any():
        return None
    ys, xs = np.nonzero(m0)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    a = m0[y0:y1, x0:x1].astype(np.float32)
    bp = np.pad(m1, R).astype(np.float32)[y0:y1 + 2 * R, x0:x1 + 2 * R]
    ov = fftconvolve(bp, a[::-1, ::-1], mode='valid')
    i, j = np.unravel_index(np.argmax(np.round(ov, 3)), ov.shape)
    return int(i - R), int(j - R)


def verify(P, it, plan, ref, S_P, mem_vis):
    """Check a plan on members-only and outsiders-only renders. -> dict(ok, renders, members, outsiders, ...)."""
    nl = len(P.an['elems'])
    out_all = [k for k in range(nl) if k not in S_P]
    hide_out, hide_mem = P.hide(out_all), P.hide(sorted(S_P))
    fam = it['fam']
    res = {'ok': False}
    A1 = P.render_edits(plan, grey=True)
    res['renders'] = A1 is not None
    if A1 is None:
        return res
    rendered = P.rendered()
    outs_vis = [k for k in P.vis if k not in S_P]
    if fam == 'H1_del':
        Ro0 = P.render_edits(hide_mem, grey=True)
        if Ro0 is None:
            return res
        lk = int(chg(A1['render'], Ro0['render']).sum())
        res.update(leak_px=lk, mem_ok=True, leak_ok=lk <= max(6, 0.0002 * P.w * P.h))
        res['ok'] = res['leak_ok']
        return res
    Rm0 = P.render_edits(hide_out, grey=True)
    Rm1 = P.render_edits(plan.merge(hide_out), grey=True)
    Ro0 = P.render_edits(hide_mem, grey=True)
    Ro1 = P.render_edits(plan.merge(hide_mem), grey=True)
    if None in (Rm0, Rm1, Ro0, Ro1):
        return res
    res.update(_leak(P, Ro0, Ro1, outs_vis))
    mem_ok, detail = True, {}
    if fam in ('T_recol', 'H4_style', 'C_recol1'):
        Rmr = P.render_edits(ref.merge(hide_out), grey=True)
        if Rmr is None:
            return res
        n_eff, n_bad = 0, 0
        C_ref, C_pl = chg(Rm0['render'], Rmr['render']), chg(Rm1['render'], Rmr['render'])
        allm = np.zeros(Rm0['ids'].shape, bool)
        for k in mem_vis:
            # crisp id pixels plus the antialiased isolated footprint
            Mj = (Rm0['ids'] == k) | (Rmr['ids'] == k) | (Rm1['ids'] == k)
            if k in P.iso:
                Mj = Mj | P.iso[k]
            nj = Mj.sum()
            if not nj:
                continue
            allm |= Mj
            if (C_ref & Mj).sum() < max(2, 0.02 * nj):
                continue                                          # change not visible on this member
            n_eff += 1
            # compare members on the render only, the id render's simple CSS can disagree with cairosvg
            mis = (C_pl & Mj).sum()
            if mis > max(4, 0.05 * nj):
                n_bad += 1
        glob = int(C_pl.sum())
        mem_ok = n_eff > 0 and n_bad == 0 and glob <= max(8, 0.05 * allm.sum())
        detail = {'n_eff': n_eff, 'n_bad': n_bad, 'glob_mis': glob}
        if n_eff == 0:
            res['degenerate'] = True
    elif fam == 'T_move':
        dx, dy = it['change'][1], it['change'][2]
        E_ids = _shift(Rm0['ids'], dy, dx, -2)
        E_img = _shift(Rm0['render'], dy, dx, 0)
        H, W = Rm0['ids'].shape
        valid = np.zeros((H, W), bool)
        valid[max(dy, 0):H + min(dy, 0), max(dx, 0):W + min(dx, 0)] = True
        memb = np.isin(Rm0['ids'], list(S_P))
        # 1 px tolerance: a pixel mismatches only if no pixel of its 3x3 neighbourhood agrees
        bad_ids = (E_ids != Rm1['ids']) & ((E_ids >= 0) | (Rm1['ids'] >= 0)) & valid
        bad_img = chg(E_img, Rm1['render']) & valid
        for oy in (-1, 0, 1):
            for ox in (-1, 0, 1):
                if not (oy or ox):
                    continue
                Es = _shift(E_ids, oy, ox, -3); Ei = _shift(E_img, oy, ox, 0)
                bad_ids &= Es != Rm1['ids']
                bad_img &= chg(Ei, Rm1['render'])
        # glyph rasterization is not translation invariant, so text members are checked on the id map only
        tm = [k for k in mem_vis if _is_text(P, k)]
        if tm:
            tmask = np.isin(E_ids, tm) | np.isin(Rm1['ids'], tm)
            for k in tm:                                  # text with no id pixels (<use> of a <text>)
                if k not in P.vis and k in P.iso:
                    tmask |= P.iso[k] | _shift(P.iso[k], dy, dx, False)
            bad_img &= ~dil(tmask, 1)
        mis_ids, mis_img = bad_ids.sum(), bad_img.sum()
        # member area includes the unoccluded footprint
        for k in mem_vis:
            if k not in P.vis and k in P.iso:
                memb = memb | P.iso[k]
        worst = 0
        for k in mem_vis:
            m0, m1 = Rm0['ids'] == k, Rm1['ids'] == k
            if m0.sum() < 4:
                continue
            bs = _best_shift(m0, m1, abs(dx) + abs(dy) + 4)
            if bs is None:
                worst = 99; continue
            worst = max(worst, abs(bs[0] - dy), abs(bs[1] - dx))
        tol = max(10, 0.02 * memb.sum())
        mem_ok = worst <= 1 and mis_ids <= tol and mis_img <= tol
        detail = {'disp_err': worst, 'mis_ids': int(mis_ids), 'mis_img': int(mis_img)}
    elif fam == 'H3_scale':
        # members-only render must equal the reference where each member leaf gets its own scaling (same final CTM)
        k_, cx, cy = it['change'][1], it['change'][2], it['change'][3]
        Rmr = P.render_edits(ref.merge(hide_out), grey=True)
        if Rmr is None:
            return res
        mat = np.array([[1.0 / k_, 0], [0, 1.0 / k_]])
        off = np.array([(cy - 0.5) - (cy - 0.5) / k_, (cx - 0.5) - (cx - 0.5) / k_])
        H_, W_ = Rm0['ids'].shape
        C_pl = chg(Rm1['render'], Rmr['render'])
        n_bad = 0
        for k in mem_vis:
            m0, mr, m1 = Rm0['ids'] == k, Rmr['ids'] == k, Rm1['ids'] == k
            Mj = m0 | mr | m1
            if Mj.sum() < 6:
                continue
            mis = (C_pl & (mr | m1)).sum() + (mr ^ m1).sum()
            if mis > max(4, 0.05 * Mj.sum()):
                n_bad += 1
        # guard: the reference members must be the scaled original members
        a0 = P.render_alpha(hide_out.apply()); ar = P.render_alpha(ref.merge(hide_out).apply())
        worst_iou, worst_b = 0.0, 99.0
        if a0 is not None and ar is not None and (a0 >= 64).any() and (ar >= 64).any():
            u0, ur = a0 >= 64, ar >= 64
            ex = affine_transform(u0.astype(np.float32), mat, offset=off, order=0) > 0.5
            a2, b2 = dil(ex, 2), dil(ur, 2)
            worst_iou = (a2 & b2).sum() / max((a2 | b2).sum(), 1)
            be, br = bbox(ex), bbox(ur)
            if be is not None and br is not None:
                tolb = max(3.0, 0.04 * max(be[2] - be[0], be[3] - be[1]))
                worst_b = max(abs(e_ - a_) for e_, a_ in zip(be, br)) / tolb
        mem_ok = n_bad == 0 and worst_iou >= 0.7 and worst_b <= 1.0
        detail = {'n_bad': n_bad, 'ref_iou': round(float(worst_iou), 3), 'ref_bbox_err_rel': round(float(worst_b), 3)}
    elif fam == 'C_label':
        tm = np.isin(Rm0['ids'], list(mem_vis))
        for k in mem_vis:                                 # <use> of a <text> owns no id pixel
            if k not in P.vis and k in P.iso:
                tm = tm | P.iso[k]
        nch = (chg(Rm0['render'], Rm1['render']) & dil(tm, 1)).sum()
        mem_ok = tm.sum() > 0 and nch >= max(3, 0.1 * tm.sum())
        detail = {'changed_frac': round(float(nch / max(tm.sum(), 1)), 3)}
    res.update(detail)
    res['mem_ok'] = bool(mem_ok)
    res['ok'] = bool(mem_ok and res['leak_ok'])
    return res


# --- plans
DEFAULT_LIT = {'fill': 'black', 'stroke': 'none', 'stroke-width': '1', 'stroke-dasharray': 'none', 'font-size': '12pt'}


def _text_edit(b, s, e, nonce):
    """Replace the non-space characters in b[s:e] with nonce chars."""
    seg = b[s:e]
    out, pos, i = [], 0, 0
    ms = list(D.TAG.finditer(seg)) + [None]
    for m in ms:
        data = seg[pos:m.start() if m else len(seg)].decode('utf-8', 'replace')
        nd = []
        for t in re.findall(r'&[#\w]+;|.', data, re.S):
            if html.unescape(t).isspace() or not nonce:
                nd.append(t)
            else:
                nd.append(html.escape(nonce[i % len(nonce)])); i += 1
        out.append(''.join(nd).encode())
        if m:
            out.append(m.group(0)); pos = m.end()
    return b''.join(out)


def _reach_sets(P, c, mem_parts, out_parts, F):
    """Parts reached by candidate c: static reach plus what the perturbation F measured."""
    def adj(parts, idx):
        st = set(idx)
        hit = {q['leaf'] for i, q in enumerate(parts) if i in st}
        add = {i for i, q in enumerate(parts) if q['leaf'] in F and q['leaf'] not in hit}
        return sorted(st | add)
    return adj(mem_parts, c['mem']), adj(out_parts, c['out'])


def plan_style(P, it, S_P, mem_vis, ctx):
    prop, change = it['prop'], it['change']
    mem_parts = [q for j in mem_vis for q in P.R.parts.get(j, []) if P.eff(q, prop)]
    out_vis = [j for j in sorted(P.rendered() | P.unresolved()) if j not in S_P]     # includes occluded outsiders
    out_parts = [q for j in out_vis for q in P.R.parts.get(j, []) if P.eff(q, prop)]
    if not mem_parts:
        return None, {'why': 'no_effective_member'}
    if 'hits' not in P.cache:
        P.cache['hits'] = rule_hits(P)
    cands = style_candidates(P, prop, mem_parts, out_parts, change, P.cache['hits'])
    info = {'n_cand': len(cands), 'probes': 0, 'probe_fix': 0}
    if prop in ('fill', 'stroke'):
        measured, coded, ag = coded_footprints(P, prop)
        info['coded_agree'] = ag
        for c in cands:
            if c['kind'] == 'E1' and _site_key(c['src']) in coded:
                F = {k for k, ss in measured.items() if _site_key(c['src']) in ss}
                c['mem'], c['out'] = _reach_sets(P, c, mem_parts, out_parts, F)
                c['measured'] = True
        cands = [c for c in cands if c['mem']]
    out_pin = [pin_node(P, q, prop) for q in out_parts]
    leaf_nodes = {P.doc.leaf_node[j] for j in mem_vis}
    for _round in range(4):
        sol = solve_cover(cands, len(mem_parts), out_pin)
        if sol is None:
            return None, dict(info, why='no_cover')
        todo = [i for i in sol[1] if not cands[i].get('measured') and not (cands[i]['kind'] == 'E2' and cands[i]['vn'] in leaf_nodes)]
        if not todo or ctx['probes'] >= PROBE_CAP_FIG or info['probes'] >= PROBE_CAP_INTENT:
            break
        fixed = False
        for i in todo:
            if ctx['probes'] >= PROBE_CAP_FIG or info['probes'] >= PROBE_CAP_INTENT:
                break
            c = cands[i]
            base = P.render_edits(_crispen(P, Edits(P.doc))) if prop in ('fill', 'stroke') else None
            if base is not None:                               # crisp probe vs crisp base
                a = P.render_edits(_crispen(P, cand_edits(P, c, prop)))
            else:
                a = P.render_edits(cand_edits(P, c, prop))
            ctx['probes'] += 1; info['probes'] += 1; P.probes += 1
            c['measured'] = True
            if a is None:
                c['mem'], c['out'] = [], []; fixed = True; continue
            F = changed_leaves(P, a, prop, base)
            stat = {mem_parts[x]['leaf'] for x in c['mem']} | {out_parts[x]['leaf'] for x in c['out']}
            if F != stat:
                c['mem'], c['out'] = _reach_sets(P, c, mem_parts, out_parts, F)
                fixed = True; info['probe_fix'] += 1
        cands = [c for c in cands if c['mem']]
        if not fixed:
            break
    cost, chosen, pins = sol
    ed = Edits(P.doc)
    kinds = []
    for i in chosen:
        ed = ed.merge(cand_edits(P, cands[i], prop)); kinds.append(cands[i]['kind'])
    for vn in pins:
        lit = P.R.state.get(vn, {}).get(prop, (None,))[0] or DEFAULT_LIT[prop]
        ed.add_style(vn, '%s:%s' % (prop, lit))
    info.update(kinds=kinds, n_pins=len(pins), cands=cands, chosen=chosen, mem_parts=mem_parts, out_pin=out_pin)
    return (cost, ed), info


def ref_style(P, it, mem_vis):
    """Reference edit: every member part gets an inline override with its new value."""
    prop, change = it['prop'], it['change']
    ed = Edits(P.doc)
    done = {}
    for j in mem_vis:
        for q in P.R.parts.get(j, []):
            if not P.eff(q, prop):
                continue
            v = _abs_new(P, q, prop, change)
            if v is None:
                continue
            if isinstance(q['key'], tuple):
                s = P.src(q, prop)
                vn = _vn(s[2]) if isinstance(s[2], tuple) else P.doc.leaf_node[j]
            else:
                vn = q['vn']
            done[vn] = v
    for vn, v in done.items():
        ed.add_style(vn, '%s:%s' % (prop, v))
    return ed


def plan_geom(P, it, S_P, per_leaf=False):
    rendered = P.rendered() | P.unresolved()
    mem = S_P & rendered
    if per_leaf:                                     # fallback, one transform per member leaf
        toggles = [(P.doc.leaf_node[k], 0) for k in sorted(mem) if P.doc.leaf_node[k] is not None]
        cost = len(toggles)
    else:
        cost, toggles = toggle_dp(P, mem, rendered)
    if cost is None:
        return None, {'why': 'no_handle'}
    ed = Edits(P.doc)
    ch = it['change']
    for vn, s in toggles:
        Pp = P.par.get(vn)
        if Pp is None:
            return None, {'why': 'no_frame'}
        if ch[0] == 'move':
            d = np.array([ch[1], ch[2]], float) * (1 if s == 0 else -1)
            try:
                u = np.linalg.solve(Pp[:2, :2], d)
            except np.linalg.LinAlgError:
                return None, {'why': 'singular_frame'}
            ed.prefix_transform(vn, 'translate(%s,%s)' % (fmt_num(u[0]), fmt_num(u[1])))
        else:
            k_, cx, cy = ch[1], ch[2], ch[3]
            kk = k_ if s == 0 else 1.0 / k_
            S = np.array([[kk, 0, cx - kk * cx], [0, kk, cy - kk * cy], [0, 0, 1.0]])
            try:
                M = np.linalg.inv(Pp) @ S @ Pp
            except np.linalg.LinAlgError:
                return None, {'why': 'singular_frame'}
            ed.prefix_transform(vn, 'matrix(%s)' % ','.join('%.9g' % x for x in (M[0, 0], M[1, 0], M[0, 1], M[1, 1], M[0, 2], M[1, 2])))
    return (cost, ed), {'n_toggle': len(toggles), 'n_pin_toggle': sum(1 for _v, s in toggles if s == 1)}


def ref_scale(P, it, S_P):
    """Reference for H3: each rendered member leaf gets its own scaling."""
    ed = Edits(P.doc)
    k_, cx, cy = it['change'][1], it['change'][2], it['change'][3]
    S = np.array([[k_, 0, cx - k_ * cx], [0, k_, cy - k_ * cy], [0, 0, 1.0]])
    for j in sorted(S_P & P.rendered()):
        vn = P.doc.leaf_node[j]
        Pp = P.par.get(vn)
        if vn is None or Pp is None:
            continue
        try:
            M = np.linalg.inv(Pp) @ S @ Pp
        except np.linalg.LinAlgError:
            continue
        ed.prefix_transform(vn, 'matrix(%s)' % ','.join('%.9g' % x for x in (M[0, 0], M[1, 0], M[0, 1], M[1, 1], M[0, 2], M[1, 2])))
    return ed


def plan_delete(P, it, S_P, safe=True):
    rendered = P.rendered() | P.unresolved()
    mem = S_P & rendered
    vns = delete_cover(P, mem, rendered, safe) if safe else [P.doc.leaf_node[k] for k in sorted(mem)]
    if not vns:
        return None, {'why': 'nothing'}
    ed = Edits(P.doc)
    for vn in vns:
        ed.delete(vn)
    return (len(vns), ed), {'n_nodes': len(vns)}


def plan_label(P, it, S_P, mem_vis):
    E = P.an['elems']
    tnodes = []                                      # <text> nodes holding the label, one edit each
    for j in mem_vis:
        if E[j]['tag'] == 'text':
            tnodes.append(P.doc.leaf_node[j]); continue
        # a <use> of text can be relabelled in place only if no other <use> shares it
        tp = [q for q in (P.R.parts.get(j, []) if P.R is not None and P.R.ok else []) if q['text']]
        if not tp:
            return None, {'why': 'label_not_text'}
        for q in tp:
            if not _single_use(P, q['key']):
                return None, {'why': 'label_shared_def'}
            tv = next((_vn(k) for k in q['chain'] if P.doc.nodes[_vn(k)]['name'] == 'text'), None)
            if tv is None:
                return None, {'why': 'label_not_text'}
            if tv not in tnodes:
                tnodes.append(tv)
    if not tnodes:
        return None, {'why': 'label_not_text'}
    ed = Edits(P.doc)
    for vn in tnodes:
        n = P.doc.nodes[vn]
        if n['close'] is None:
            return None, {'why': 'label_empty'}
        s, e = n['tag_end'], n['close']
        ed.replace(s, e, _text_edit(P.doc.b, s, e, it['change'][1]))
    return (len(tnodes), ed), {}


# --- one intent on one program
def score_intent(P, it, assign, covered, ctx, merged=None):
    r = {'id': it['id'], 'fam': it['fam'], 'n_gt': len(it['mem']), 'status': None, 'cost': None, 'fallback': False}
    mem = set(it['mem'])
    S_P = {j for j, g in assign.items() if g in mem}
    merged = merged or {}
    unc = [k for k in it['mem'] if not covered.get(k)]
    if unc:
        if any(k not in merged for k in unc):
            r['status'] = 'unmapped'            # member missing or misdrawn
            r['why'] = 'merged' if any(k in merged for k in unc) else 'not_covered'
            return r
        # every uncovered member is drawn but fused into one P element
        if any(merged[k] not in S_P for k in unc):
            r['status'] = 'infeasible'; r['why'] = 'fused_with_outsider'; return r
        # fused only with other members, so that element is their handle
    # a member leaf that also draws a non-member cannot be edited purely
    if any(j in S_P and g not in mem for g, j in merged.items()):
        r['status'] = 'infeasible'; r['why'] = 'fused_with_outsider'; return r
    # all rendered members, occluded ones too (they show through edges and after moves)
    mem_vis = sorted(j for j in S_P if j in P.rendered())
    r['n_P'] = len(mem_vis); r['n_P_hidden'] = sum(1 for j in mem_vis if j not in P.vis)
    fam = it['fam']
    if P.R is None or not P.R.ok:
        r['status'] = 'infeasible'; r['why'] = 'unparsed'; return r
    if fam in ('T_recol', 'H4_style', 'C_recol1'):
        prop = it['prop']
        # P leaves drawing GT member g
        drawn_by = lambda g: [j for j in mem_vis if assign.get(j) == g] or ([merged[g]] if g in merged and merged[g] in mem_vis else [])
        if prop == 'font-size' and any(all(not _is_text(P, j) for j in drawn_by(g)) for g in it['mem']):
            r['status'] = 'infeasible'; r['why'] = 'text_not_text'; return r      # text drawn as paths
        for g in it['mem']:
            if not any(P.eff(q, prop) for j in drawn_by(g) for q in P.R.parts.get(j, [])):
                r['status'] = 'unmapped'; r['why'] = 'member_lacks_property'; return r
        ref = ref_style(P, it, mem_vis)
        tried = []
        excl = set()
        for attempt in range(3):
            pl, info = plan_style(P, it, S_P, mem_vis, ctx) if attempt == 0 else (pl2, info2)
            if pl is None:
                r['status'] = 'infeasible'; r['why'] = info.get('why'); break
            v = verify(P, it, pl[1], ref, S_P, mem_vis)
            tried.append({'cost': pl[0], 'kinds': info.get('kinds'), 'pins': info.get('n_pins'), 'ok': v['ok'],
                          'chk': {k: v.get(k) for k in ('mem_ok', 'leak_ok', 'leak_px', 'mask_bad', 'n_eff', 'n_bad', 'glob_mis')}})
            if v.get('degenerate'):
                r['status'] = 'unmapped'; r['why'] = 'degenerate'; break
            if v['ok']:
                r['status'] = 'ok'; r['cost'] = pl[0]; r['fallback'] = attempt > 0; break
            # fallback: forbid the failed plan's shared edits and re-solve
            cands, chosen = info['cands'], info['chosen']
            leaf_nodes = {P.doc.leaf_node[j] for j in mem_vis}
            bad = [i for i in chosen if not (cands[i]['kind'] == 'E2' and cands[i]['vn'] in leaf_nodes)]
            if not bad:
                bad = chosen
            keep = [c for i, c in enumerate(cands) if i not in bad]
            sol = solve_cover(keep, len(info['mem_parts']), info['out_pin'])
            if sol is None:
                r['status'] = 'infeasible'; r['why'] = 'verify_failed'; break
            cost, ch2, pins = sol
            ed = Edits(P.doc)
            for i in ch2:
                ed = ed.merge(cand_edits(P, keep[i], prop))
            for vn in pins:
                lit = P.R.state.get(vn, {}).get(prop, (None,))[0] or DEFAULT_LIT[prop]
                ed.add_style(vn, '%s:%s' % (prop, lit))
            pl2 = (cost, ed)
            info2 = dict(info, cands=keep, chosen=ch2, kinds=[keep[i]['kind'] for i in ch2], n_pins=len(pins))
        else:
            r['status'] = 'infeasible'; r['why'] = 'verify_failed'
        r['tried'] = tried
        r['probes'] = info.get('probes') if isinstance(info, dict) else None
        return r
    if fam in ('T_move', 'H3_scale'):
        pl, info = plan_geom(P, it, S_P)
    elif fam == 'H1_del':
        pl, info = plan_delete(P, it, S_P)
    else:
        pl, info = plan_label(P, it, S_P, mem_vis)
    if pl is None:
        r['status'] = 'infeasible'; r['why'] = info.get('why'); return r
    ref = ref_scale(P, it, S_P) if fam == 'H3_scale' else None
    v = verify(P, it, pl[1], ref, S_P, mem_vis)
    r['tried'] = [{'cost': pl[0], 'ok': v['ok'], 'chk': {k: v.get(k) for k in v if k not in ('ok',)}}]
    if not v['ok'] and fam in ('T_move', 'H3_scale'):
        pl2, info2 = plan_geom(P, it, S_P, per_leaf=True)
        if pl2 is not None and pl2[0] != pl[0] or (pl2 is not None and info.get('n_pin_toggle')):
            v2 = verify(P, it, pl2[1], ref, S_P, mem_vis)
            r['tried'].append({'cost': pl2[0], 'ok': v2['ok'], 'chk': {k: v2.get(k) for k in v2 if k not in ('ok',)}})
            if v2['ok']:
                pl, v = pl2, v2; r['fallback'] = True
    if not v['ok'] and fam == 'H1_del':
        pl2, info2 = plan_delete(P, it, S_P, safe=False)
        if pl2 is not None:
            v = verify(P, it, pl2[1], None, S_P, mem_vis)
            r['tried'].append({'cost': pl2[0], 'ok': v['ok'], 'chk': {k: v.get(k) for k in v if k not in ('ok',)}})
            if v['ok']:
                pl = pl2; r['fallback'] = True
    r['info'] = {k: v_ for k, v_ in info.items() if k not in ('cands',)}
    if v['ok']:
        r['status'] = 'ok'; r['cost'] = pl[0]
    else:
        r['status'] = 'infeasible'; r['why'] = 'verify_failed'
    return r


# --- one figure, many programs
def prep_gt(rec):
    """Reference analysis, reference Prog and intents."""
    f = _F.prep_figure(rec)
    if f is None:
        return None
    G = Prog(f['gt_text'], f['w'], f['h'], None, 'GT_ref')
    if G.an is None or not (G.an['render'] == f['gt']['render']).all():
        log('gt_analysis_mismatch')
    sem = gt_semantics(G)
    ints = make_intents(G, sem, rec['sid'])
    return f, G, sem, ints


def score_programs(rec, programs, rel=0.012, gt_pack=None):
    """Score programs {name: (raw text, vb_mode)} on one figure.

    vb_mode 'gt' keeps the program's own viewBox. 'out' forces the image size, as the reward does.
    -> {'sid', 'intents': [...], 'progs': {name: {'render_ok', 'rows': [per intent], ...}}, 'log': [...]}"""
    LOG.clear()
    pk = gt_pack or prep_gt(rec)
    if pk is None:
        return {'sid': rec['sid'], 'error': 'gt_prep'}
    f, G, sem, ints = pk
    out = {'sid': rec['sid'], 'intents': [{k: (v if not isinstance(v, (np.integer,)) else int(v)) for k, v in it.items()}
                                          for it in ints], 'progs': {}}
    for name, (raw, mode) in programs.items():
        ctx = {'probes': 0}
        if raw is None:
            out['progs'][name] = {'render_ok': False, 'rows': [{'id': it['id'], 'fam': it['fam'], 'status': 'unrendered'} for it in ints]}
            continue
        vb = None if mode == 'gt' else (f['W0'], f['H0'])
        P = Prog(raw, f['w'], f['h'], vb, name)
        if not P.ok:
            out['progs'][name] = {'render_ok': False, 'rows': [{'id': it['id'], 'fam': it['fam'], 'status': 'unrendered'} for it in ints]}
            continue
        assign, covered, T = map_program(G, P, rel)
        try:
            merged = merged_members(G, P, assign, covered, T)     # all uncovered GT leaves
        except Exception:
            merged = {}
            log('merged_diag_failed')
        rows = []
        for it in ints:
            try:
                rows.append(score_intent(P, it, assign, covered, ctx, merged))
            except Exception as ex:
                import traceback
                rows.append({'id': it['id'], 'fam': it['fam'], 'status': 'error', 'err': repr(ex)[:200],
                             'tb': traceback.format_exc()[-600:]})
        cf = {}
        for p_ in ('fill', 'stroke'):
            if ('coded', p_) in P.cache:
                cf[p_] = P.cache[('coded', p_)][2]
        out['progs'][name] = {'render_ok': True, 'rows': rows, 'T': T, 'n_render': P.n_render, 'probes': ctx['probes'],
                              'n_merged': len(merged),
                              'n_peeled': len(P.peeled), 'coded_agree': cf,
                              'resolver_ok': bool(P.R is not None and P.R.ok)}
    out['log'] = sorted(set(LOG))
    return out
