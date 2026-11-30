"""Edit cost E of the SVG code-aware reward (Sec. 3.5).
E = mean over GT intents (move a group, restyle a shared class) of min(1, c_GT / c_P).
Static analysis. Value sources are resolved as cairosvg 2.9.0 does.
"""
import hashlib
import itertools
import math
import os
import re
import signal
import sys
import time

os.environ.setdefault('OMP_NUM_THREADS', '1')
import cssselect2
import tinycss2
from cairosvg import bounding_box as _CBB
from cairosvg import css as _CCSS
from cairosvg.features import match_features as _cmatch
from cairosvg.helpers import paint as _cpaint, size as _csize
from cairosvg.url import parse_url as _cparse_url
from lxml import etree
from .trace import svg as D

VERSION = 'epure_svg/2'
SVGNS = 'http://www.w3.org/2000/svg'
XLINK_HREF = '{http://www.w3.org/1999/xlink}href'
RESTYLE_PROPS = ('fill', 'stroke')
PROPS = ('fill', 'stroke', 'color')          # color only feeds currentColor
SHAPES = frozenset(('rect', 'circle', 'ellipse', 'line', 'polyline', 'polygon', 'path'))
PAINTED = SHAPES | {'text', 'use'}
NO_HANDLE = frozenset(D.SKIP_TAGS) | {'svg', 'text'}
URL = re.compile(r'url\(\s*["\']?#([^)"\'\s]+)')
CLASS_SEL = re.compile(r'\.(-?[_a-zA-Z\u00a0-\uffff][\w\u00a0-\uffff-]*)')
MAX_USE_DEPTH = 6
MAX_USE_NODES = 20000                          # cloned nodes per document
INVISIBLE = frozenset(('clipPath', 'filter', 'linearGradient', 'marker', 'mask', 'pattern', 'radialGradient'))
MAX_EXACT_SITES = 10
TIME_CAP = 2.0                                # seconds per rollout
_SEL_CACHE = {}
_GT_CACHE = {}
FROM_USE = ('U', -1, '')                      # value reaches the clone through the <use>
BBOX_TAGS = ('rect', 'circle', 'ellipse', 'line', 'polyline', 'polygon', 'path')


def _tag(n):
    return n.tag.split('}')[-1] if isinstance(n.tag, str) else ''


def _ctag(n):
    """Tag name as cairosvg's Node names it."""
    if not isinstance(n.tag, str):
        return ''
    return n.tag.split('}')[-1] if _ns(n) in ('', SVGNS) else n.tag


def _href(n):
    v = n.get(XLINK_HREF)
    return v if v is not None else (n.get('href') or '')


class _Surf:
    """Surface fields read by cairosvg's size and bounding-box helpers."""
    dpi, font_size = 96, 16.0

    def __init__(self, w, h):
        self.context_width, self.context_height = w, h


def _ns(n):
    return n.tag[1:].split('}')[0] if isinstance(n.tag, str) and n.tag.startswith('{') else ''


def _off(v):
    return D._off((v or '').strip().lower())


_PATH_TOK = re.compile(r'[MmLlHhVvZzCcSsQqTtAa]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?')


def _collinear(pts):
    if len(pts) < 3:
        return True
    x0, y0 = pts[0]
    far = max(pts, key=lambda q: abs(q[0] - x0) + abs(q[1] - y0))
    dx, dy = far[0] - x0, far[1] - y0
    sc = abs(dx) + abs(dy)
    if sc == 0:
        return True
    return all(abs(dx * (y - y0) - dy * (x - x0)) <= 1e-9 * sc * sc + 1e-12 for x, y in pts)


def _zero_area(el):
    """True if a path / polyline / polygon encloses no area (cairo then fills nothing)."""
    tg = _tag(el)
    try:
        if tg in ('polyline', 'polygon'):
            v = [float(x) for x in re.findall(r'[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?', el.get('points') or '')]
            return _collinear(list(zip(v[0::2], v[1::2])))
        if tg != 'path':
            return False
        toks = _PATH_TOK.findall(el.get('d') or '')
        if not toks or any(t in 'CcSsQqTtAa' for t in toks if t.isalpha()):
            return False
        x = y = sx = sy = 0.0
        sub, cmd, i = [], None, 0
        subs = []
        while i < len(toks):
            t = toks[i]
            if t.isalpha():
                cmd = t
                i += 1
                if cmd in 'Zz':
                    x, y = sx, sy
                continue
            if cmd is None:
                return False
            if cmd in 'Mm':
                a, b = float(toks[i]), float(toks[i + 1]); i += 2
                x, y = (x + a, y + b) if cmd == 'm' else (a, b)
                if sub:
                    subs.append(sub)
                sub, sx, sy = [(x, y)], x, y
                cmd = 'l' if cmd == 'm' else 'L'
            elif cmd in 'Ll':
                a, b = float(toks[i]), float(toks[i + 1]); i += 2
                x, y = (x + a, y + b) if cmd == 'l' else (a, b)
                sub.append((x, y))
            elif cmd in 'Hh':
                a = float(toks[i]); i += 1
                x = x + a if cmd == 'h' else a
                sub.append((x, y))
            elif cmd in 'Vv':
                a = float(toks[i]); i += 1
                y = y + a if cmd == 'v' else a
                sub.append((x, y))
            else:
                return False
        if sub:
            subs.append(sub)
        return all(_collinear(q) for q in subs)
    except (ValueError, IndexError):
        return False


def _compile(prelude):
    key = tinycss2.serialize(prelude)
    hit = _SEL_CACHE.get(key)
    if hit is None:
        try:
            hit = [s for s in cssselect2.compile_selector_list(prelude)
                   if s.pseudo_element is None and not s.never_matches]
        except Exception:                     # cairosvg fails too
            hit = []
        if len(_SEL_CACHE) > 20000:
            _SEL_CACHE.clear()
        _SEL_CACHE[key] = hit
    return key, hit


def _et_text(el):
    """<style> text as cairosvg's parser sees it."""
    s = el.text or ''
    for c in el:
        if isinstance(c.tag, str):
            break
        s += c.tail or ''
    return s


class Doc:
    """Per-property value sources of one SVG program, as cairosvg resolves them."""

    def __init__(self, text):
        self.ok, self.why = False, ''
        self.leaf, self.F, self.unpin = {}, {}, set()
        self.chains, self.vals, self.locked = ({p: {} for p in RESTYLE_PROPS} for _ in range(3))
        root = D.tree_with_ids(text)
        if root is None or _tag(root) != 'svg':
            self.why = 'parse'
            return
        self.root = root
        els = [n for n in root.iter() if isinstance(n.tag, str)]
        self.els = els
        self.uid = {n: i for i, n in enumerate(els)}
        self.byid = {}
        for n in els:
            i = n.get('id')
            if i is not None and i not in self.byid:
                self.byid[i] = n
        for n in els:
            pid = n.get('data-pid')
            if pid is not None:
                self.leaf[int(pid)] = n
        try:
            vb = [float(x) for x in (root.get('viewBox') or '').replace(',', ' ').split()]
            self._surf = _Surf(vb[2], vb[3]) if len(vb) == 4 else _Surf(100.0, 100.0)
        except ValueError:
            self._surf = _Surf(100.0, 100.0)
        self._grad, self._pat = self._registry()
        self._srv, self._clos, self._drag, self._res = {}, {}, {}, {}
        self._budget = MAX_USE_NODES
        self._stylesheet()
        self._declarations()
        self._cascade_tree()
        self._units()
        self._under, self._anc, self._drawn, self._uses = {}, {}, {}, None
        if self._budget <= 0:          # clones cut off
            self.why = 'use_budget'
            return
        self.ok = True

    # ---- paint servers
    def _registry(self):
        """Gradients and patterns by id, as cairosvg's parse_all_defs registers them."""
        grad, pat = {}, {}
        stack = [(self.root, False)]
        while stack:
            n, intext = stack.pop()
            tg = _ctag(n)
            i = n.get('id')
            if i is not None:
                if 'gradient' in tg.lower():
                    grad[i] = n
                if 'pattern' in tg.lower():
                    pat[i] = n
            intext = intext or tg in ('text', 'textPath', 'a')
            kids = [c for c in n if isinstance(c.tag, str)]
            if not intext:
                kids = [c for c in kids if _cmatch(c)]
                if tg == 'switch':
                    kids = kids[:1]
            for c in reversed(kids):
                stack.append((c, intext))
        return grad, pat

    def _resolve(self, name, reg, chain=None):
        """Follow a def's href chain -> (id, attributes, children, rebuilt). Memoised."""
        if chain is None:
            key = (reg is self._pat, name)
            hit = self._res.get(key)
            if hit is None:
                hit = self._res[key] = self._resolve(name, reg, set())
            return hit
        node = reg[name]
        attrs = dict(node.attrib)
        kids = [c for c in node if isinstance(c.tag, str) and _cmatch(c)]
        holder, rebuilt = name, False
        try:
            href = _cparse_url(_href(node) or None).fragment
        except Exception:
            href = ''
        if href in reg and href not in chain and len(chain) < 200:
            chain.add(href)
            h_holder, h_attrs, h_kids, _r = self._resolve(href, reg, chain)
            merged = dict(h_attrs)
            merged.update(attrs)
            attrs, rebuilt = merged, True
            if not kids:
                holder, kids = h_holder, h_kids
        return holder, attrs, kids, rebuilt

    def _bbox_empty(self, el):
        """True if cairosvg gives el an empty bounding box."""
        if el is None:
            return False                                    # anonymous tspan
        tg = _ctag(el)
        if tg in ('text', 'tspan', 'textPath'):
            return False
        if tg not in BBOX_TAGS:
            return True
        try:
            return not _CBB.is_non_empty_bounding_box(_CBB.BOUNDING_BOX_METHODS[tg](self._surf, dict(el.attrib)))
        except Exception:
            return False

    def _server(self, v, el):
        """('u', id) of the paint server that colors v on el, or None if the declaration itself gives the color."""
        key = (v, el)
        if key in self._srv:
            return self._srv[key]
        r = None
        try:
            src = _cpaint(v)[0]
            if src and src in self._grad:
                holder, attrs, kids, rebuilt = self._resolve(src, self._grad)
                node = self.byid.get(src) if rebuilt else self._grad[src]
                if (_ctag(node if node is not None else self._grad[src]) in ('linearGradient', 'radialGradient')
                        and kids and not (attrs.get('gradientUnits') != 'userSpaceOnUse' and self._bbox_empty(el))):
                    r = ('u', holder)
            elif src and src in self._pat:
                holder, attrs, kids, _rb = self._resolve(src, self._pat)
                d = 1 if attrs.get('viewBox') else 0
                if (kids and _csize(self._surf, attrs.get('width', d), 1) and _csize(self._surf, attrs.get('height', d), 1)
                        and not (attrs.get('patternUnits') != 'userSpaceOnUse' and self._bbox_empty(el))):
                    r = ('u', holder)
        except Exception:
            r = None
        self._srv[key] = r
        return r

    def _ref(self, n):
        """Element a <use> or href points to, as cairosvg finds it (None for an external file)."""
        h = _href(n)
        if not h:
            return None
        try:
            pu = _cparse_url(h)
        except Exception:
            return None
        if any(pu[:-1]) or not pu.fragment:
            return None
        return self.byid.get(pu.fragment)

    # ---- CSS
    def _stylesheet(self):
        self.rule_classes, self.n_rules = [], 0
        mn, mi = cssselect2.Matcher(), cssselect2.Matcher()
        for st in self.els:
            if st.tag != '{%s}style' % SVGNS or st.get('type', 'text/css') != 'text/css':
                continue
            txt = _et_text(st)
            if not txt:
                continue
            for rule in tinycss2.parse_stylesheet(txt, skip_comments=True, skip_whitespace=True):
                if rule.type != 'qualified-rule':
                    continue
                nd, idl = _CCSS.parse_declarations(rule.content)
                ri = self.n_rules
                self.n_rules += 1
                key, sels = _compile(rule.prelude)
                self.rule_classes.append(set(CLASS_SEL.findall(key)))
                nd = [(nm, v) for nm, v in nd if nm in PROPS]
                idl = [(nm, v) for nm, v in idl if nm in PROPS]
                for sel in sels:
                    if nd:
                        mn.add_selector(sel, (ri, nd))
                    if idl:
                        mi.add_selector(sel, (ri, idl))
        self._mn, self._mi = mn, mi
        self._has_rules = bool(mn.order or mi.order)

    def _match(self, wrapper, uid_for_inline=None):
        """-> [(prop, value, site)] from CSS and style="", in cairosvg's cascade order."""
        seq = []
        el = wrapper.etree_element
        if self._has_rules:
            for _sp, _o, _ps, (ri, decls) in self._mn.match(wrapper):
                for nm, v in decls:
                    seq.append((nm, v.strip(), ('r', ri, nm)))
        sa = el.get('style') if uid_for_inline is not None else None
        ni = ii = ()
        if sa:
            ni, ii = _CCSS.parse_declarations(sa)
            for nm, v in ni:
                if nm in PROPS:
                    seq.append((nm, v.strip(), ('i', uid_for_inline, nm)))
        if self._has_rules:
            for _sp, _o, _ps, (ri, decls) in self._mi.match(wrapper):
                for nm, v in decls:
                    seq.append((nm, v.strip(), ('R', ri, nm)))
        for nm, v in ii:
            if nm in PROPS:
                seq.append((nm, v.strip(), ('I', uid_for_inline, nm)))
        return seq

    def _declarations(self):
        self.decl = {}
        for w in cssselect2.ElementWrapper.from_xml_root(self.root).iter_subtree():
            el = w.etree_element
            u = self.uid[el]
            attrs = [(p, el.attrib[p], ('a', u, p)) for p in PROPS if p in el.attrib]
            seq = self._match(w, u)
            if attrs or seq:
                self.decl[el] = (attrs, seq)
        anon = etree.Element('{%s}tspan' % SVGNS)
        self._anon_seq = self._match(cssselect2.ElementWrapper.from_xml_root(anon), None) if self._has_rules else []

    # ---- cascade
    @staticmethod
    def _apply(pst, attrs, seq):
        st = dict(pst) if pst else {}
        for p, v, site in attrs:
            st[p] = (v, (site,))
        for p, v, site in seq:
            st[p] = (v, (site,))
        for p in RESTYLE_PROPS:
            cur = st.get(p)
            if cur is not None and cur[0] == 'currentColor':
                c = st.get('color')
                st[p] = (c[0] if c[0] is not None else 'black', cur[1] + c[1]) if c is not None else ('black', cur[1])
        for p in [q for q, x in st.items() if x[0] == 'inherit']:
            if pst and p in pst:
                st[p] = pst[p]
            else:
                del st[p]
        return st

    def _cascade(self, el, pst):
        d = self.decl.get(el)
        if d is None:
            return pst if pst is not None else {}
        return self._apply(pst, d[0], d[1])

    def _cascade_tree(self):
        self.st = {}
        stack = [(self.root, None)]
        while stack:
            el, pst = stack.pop()
            s = self._cascade(el, pst)
            self.st[el] = s
            for c in reversed([c for c in el if isinstance(c.tag, str)]):
                stack.append((c, s))

    # ---- painted parts
    def _text_parts(self, el, st_of, owner=None):
        """-> [(state, tag, owner, element)], element None for an anonymous tspan."""
        parts = []
        if (el.text or '').strip():
            parts.append((st_of(el), 'text', owner, el))
        for d in el.iterdescendants():
            if not isinstance(d.tag, str):
                continue
            if (d.text or '').strip():
                parts.append((st_of(d), _tag(d), owner, d))
            if (d.tail or '').strip():
                par = d.getparent()
                parts.append((self._apply(st_of(par), (), self._anon_seq), 'tspan', owner, None))
        return parts

    @staticmethod
    def _from_use(st):
        """State of a <use> leaf with every property marked FROM_USE."""
        out = {q: (v, ch + (FROM_USE,)) for q, (v, ch) in st.items()}
        for q in PROPS:
            out.setdefault(q, (None, (FROM_USE,)))
        return out

    def _use_parts(self, el, st_use, depth, owner):
        """Painted parts of a <use> clone. A part whose value does not come through the <use> is locked."""
        ref = self._ref(el)
        if ref is None or depth > MAX_USE_DEPTH or self._budget <= 0:
            return []
        local = {}
        parts = []
        stack = [(ref, st_use)]
        while stack:
            n, pst = stack.pop()
            s = self._cascade(n, pst)
            local[n] = s
            self._budget -= 1
            if self._budget <= 0:
                break
            tg = _tag(n)
            if tg in SHAPES:
                parts.append((s, 'line' if tg != 'line' and _zero_area(n) else tg, owner, n))
            elif tg == 'text':
                parts += self._text_parts(n, lambda x, _l=local: _l.get(x) if x in _l else self._sub_state(x, _l), owner)
                continue
            elif tg == 'use':
                parts += self._use_parts(n, s, depth + 1, owner)
                continue
            if tg == 'defs' or tg in INVISIBLE or (tg == 'symbol' and n is not ref):
                continue                                    # cairosvg draws no children of these
            for c in reversed([c for c in n if isinstance(c.tag, str)]):
                stack.append((c, s))
        return parts

    def _sub_state(self, x, local):
        chain = []
        n = x
        while n is not None and n not in local:
            chain.append(n)
            n = n.getparent()
        s = local.get(n, {})
        for m in reversed(chain):
            s = self._cascade(m, s)
            local[m] = s
        return s

    def _parts(self, el, depth=0):
        tg = _tag(el)
        st = self.st[el]
        if tg in SHAPES:
            return [(st, 'line' if tg != 'line' and _zero_area(el) else tg, None, el)]
        if tg == 'text':
            return self._text_parts(el, lambda x: self.st[x])
        if tg == 'use':
            return self._use_parts(el, self._from_use(st), depth, True)
        return []

    def _units(self):
        units = {k: self._parts(n) for k, n in self.leaf.items()}
        refd = set()
        for n in self.els:
            for v in n.attrib.values():
                if '#' in v:
                    refd.update(URL.findall(v))
            if n.tag == '{%s}style' % SVGNS:
                refd.update(URL.findall(_et_text(n)))
        for i in list(refd):
            if i in self._pat:
                try:
                    refd.add(self._resolve(i, self._pat)[0])
                except Exception:
                    pass
        self.virtual = {}
        for i in refd:
            c = self.byid.get(i)
            if c is None or _tag(c) not in ('marker', 'pattern', 'mask'):
                continue
            for d in c.iterdescendants():
                if isinstance(d.tag, str) and _tag(d) in PAINTED and d.get('data-pid') is None:
                    key = ('v', self.uid[d])
                    if key not in units:
                        units[key] = self._parts(d)
        F, unpin = {}, set()
        for u, parts in units.items():
            for p in RESTYLE_PROPS:
                chs, vs, lk = [], [], []
                for st, tg, owner, el in parts:
                    if p == 'fill' and tg == 'line':
                        continue                            # a line or zero-area path fills nothing
                    v, ch = st.get(p, (None, ()))
                    locked = False
                    if owner is not None:
                        locked = FROM_USE not in ch
                        ch = tuple(s for s in ch if s != FROM_USE)
                    if v and 'url(' in v:
                        srv = self._server(v, el)           # only a server that really paints is a site
                        if srv is not None:
                            ch = ch + (srv,)
                    chs.append(ch)
                    vs.append(v)
                    lk.append(locked)
                    for s in ch:
                        F.setdefault(s, set()).add((u, p))
                        if locked:
                            unpin.add((u, p, s))
                if isinstance(u, int):
                    self.chains[p][u] = chs
                    self.vals[p][u] = vs
                    self.locked[p][u] = lk
        self.F, self.unpin = F, unpin

    # ---- queries
    def sources(self, p, pid):
        """Sites a leaf takes property p from ([] = nothing painted)."""
        return self.chains[p].get(pid, [])

    def site_text(self, site):
        kind = site[0]
        if kind in ('r', 'R'):
            return 'rule#%d %s%s' % (site[1], site[2], ' !important' if kind == 'R' else '')
        if kind == 'u':
            return 'paint server #%s' % site[1]
        el = self.els[site[1]]
        return '%s@<%s%s> %s' % ({'a': 'attr', 'i': 'style', 'I': 'style!'}[kind], _tag(el),
                                 (' id=' + el.get('id')) if el.get('id') else '', site[2])

    def carried_by(self, site, token):
        kind = site[0]
        if kind in ('r', 'R'):
            return token in self.rule_classes[site[1]]
        if kind in ('a', 'i', 'I'):
            return token in (self.els[site[1]].get('class') or '').split()
        return False

    def under(self, n):
        r = self._under.get(n)
        if r is None:
            r = frozenset(int(d.get('data-pid')) for d in n.iter()
                          if isinstance(d.tag, str) and d.get('data-pid') is not None)
            self._under[n] = r
        return r

    def ancestors(self, n):
        r = self._anc.get(n)
        if r is None:
            r = set(n.iterancestors())
            self._anc[n] = r
        return r

    def uses(self):
        if self._uses is None:
            self._uses = []
            for k, u in self.leaf.items():
                if _tag(u) == 'use':
                    ref = self._ref(u)
                    if ref is not None:
                        self._uses.append((k, ref))
        return self._uses

    def _closure(self, ref):
        """Elements whose transform moves part of a clone of ref (None = over budget)."""
        hit = self._clos.get(ref, False)
        if hit is not False:
            return hit
        out, stack, seen, n = set(), [(ref, 0)], set(), 0
        while stack:
            r, d = stack.pop()
            if r in seen:
                continue
            seen.add(r)
            for x in r.iter():
                if not isinstance(x.tag, str):
                    continue
                out.add(x)
                n += 1
                if n > MAX_USE_NODES:
                    self._clos[ref] = None
                    return None
                if _tag(x) == 'use' and d < MAX_USE_DEPTH:
                    t = self._ref(x)
                    if t is not None:
                        stack.append((t, d + 1))
        res = frozenset(out)
        self._clos[ref] = res
        return res

    def dragged(self, n):
        """<use> leaves whose clone a transform on n moves."""
        r = self._drag.get(n)
        if r is None:
            out = []
            for k, ref in self.uses():
                c = self._closure(ref)
                if c is None or n in c:
                    out.append(k)
            r = self._drag[n] = frozenset(out)
        return r

    def clone_roots(self, k):
        """Elements whose transform moves the whole clone of <use> leaf k."""
        out, r = [], self._ref(self.leaf[k])
        while r is not None and all(r is not x for x in out) and len(out) <= MAX_USE_DEPTH:
            out.append(r)
            r = self._ref(r) if _tag(r) == 'use' else None
        return out

    def drawn(self, n):
        """Drawable leaves moved by a transform on n, clones included."""
        r = self._drawn.get(n)
        if r is None:
            r = self._drawn[n] = frozenset(self.under(n) | self.dragged(n))
        return r


# ---- costs
def restyle_cost(doc, p, M):
    """Cost of recoloring property p of output leaves M (math.inf = infeasible).
    Per site, edit it and pin its outsiders (1 + |outsiders|) or override its members one by one.
    """
    T = {(m, p) for m in M}
    default, inc = 0, []
    for m in M:
        chs = doc.chains[p].get(m)
        if not chs:
            default += 1                                    # nothing painted, adding p costs 1
            continue
        lks = doc.locked[p].get(m) or [False] * len(chs)
        seen = {}
        for ch, lk in zip(chs, lks):
            seen[ch] = seen.get(ch, False) or lk
        dflt = False
        for ch, lk in seen.items():
            if not ch:
                if lk:
                    return math.inf
                if not dflt:
                    default += 1
                    dflt = True
            else:
                inc.append((m, ch, lk))
    if all(len(ch) == 1 for _m, ch, _l in inc):
        by = {}
        for m, ch, lk in inc:
            e = by.setdefault(ch[0], [set(), False])
            e[0].add(m)
            e[1] = e[1] or lk
        c = default
        for s, (ms, lk) in by.items():
            outs = [x for x in doc.F.get(s, ()) if x not in T]
            edit = math.inf if any((u, q, s) in doc.unpin for u, q in outs) else 1 + len(outs)
            over = math.inf if lk else len(ms)
            c += min(edit, over)
        return c
    sites = sorted({s for _m, ch, _l in inc for s in ch}, key=repr)
    outs = {s: {x for x in doc.F.get(s, ()) if x not in T} for s in sites}
    ok = [s for s in sites if not any((u, q, s) in doc.unpin for u, q in outs[s])]

    def cost(E):
        o, c = set(), default + len(E)
        for s in E:
            o |= outs[s]
        for _m, ch, lk in inc:
            if not any(s in E for s in ch):
                if lk:
                    return math.inf
                c += 1
        return c + len(o)
    if len(ok) <= MAX_EXACT_SITES:
        return min(cost(set(E)) for r in range(len(ok) + 1) for E in itertools.combinations(ok, r))
    E, best = set(), cost(set())
    while True:
        cand = [(cost(E | {s}), repr(s), s) for s in ok if s not in E]
        if not cand:
            return best
        c, _r, s = min(cand)
        if c >= best:
            return best
        E.add(s)
        best = c


def move_cost(doc, M):
    """Cost of moving output leaves M (math.inf = no plan).
    Min over handle sets covering M of sum(1 + pins). A handle is an ancestor with no outsider leaf under it.
    """
    M = frozenset(M)
    kids, tops, nodes = {}, set(), set()
    for m in M:
        h = doc.leaf[m]
        while True:
            nodes.add(h)
            par = h.getparent()
            if par is None or par is doc.root or _tag(par) in NO_HANDLE:
                tops.add(h)
                break
            s = kids.setdefault(par, set())
            if h in s:
                break
            s.add(h)
            h = par

    def own(n):
        if not doc.under(n) <= M:
            return math.inf
        pins = [k for k in doc.dragged(n) if k not in M]
        for k in pins:
            if all(n is not r for r in doc.clone_roots(k)):
                return math.inf
        return 1 + len(pins)
    depth = {n: sum(1 for _ in n.iterancestors()) for n in nodes}
    best = {}
    for n in sorted(nodes, key=lambda x: -depth[x]):
        c = own(n)
        ks = kids.get(n)
        pid = n.get('data-pid')
        if ks and not (pid is not None and int(pid) in M):  # a member is moved by itself or an ancestor
            c = min(c, sum(best[k] for k in ks))
        best[n] = c
    return sum(best[t] for t in tops)


# ---- GT intents
def gt_prepare(gt_an, gt_text):
    """GT intents (restyle covers fill and stroke only) and their GT costs. Compute once per figure."""
    info = {'epure_version': VERSION, 'intents': [], 'why': ''}
    gg, gs, _r, _n = D.groups_and_styles(gt_an, gt_text)
    doc = Doc(gt_text)
    if not doc.ok:
        info['why'] = 'gt_parse'
        return info
    elems = gt_an['elems']
    vis = {k for k, e in enumerate(elems) if not e['bg'] and e['n_vis'] > 0}
    ints = []
    for S in sorted({frozenset(x) for x in gg}, key=lambda s: sorted(s)):
        if all(k in doc.leaf for k in S):
            c = move_cost(doc, frozenset(S))
            ints.append({'family': 'move', 'prop': None, 'S': sorted(S), 'c_gt': min(c, len(S) + 1)})
    gs_set = {frozenset(x) for x in gs}
    by_cls = {}
    for k in sorted(vis):
        if k in doc.leaf:
            for t in D._classes(doc.leaf[k]):
                by_cls.setdefault(t, set()).add(k)
    seen = set()
    for t in sorted(by_cls):
        mem = frozenset(by_cls[t])
        if mem not in gs_set:
            continue
        for p in RESTYLE_PROPS:
            Sp = []
            for m in sorted(mem):
                chs, vs = doc.chains[p].get(m, []), doc.vals[p].get(m, [])
                if any(ch and any(doc.carried_by(s, t) for s in ch) and not _off(v) for ch, v in zip(chs, vs)):
                    Sp.append(m)
            key = (p, frozenset(Sp))
            if len(Sp) >= 2 and key not in seen:
                seen.add(key)
                c = restyle_cost(doc, p, frozenset(Sp))
                ints.append({'family': 'restyle', 'prop': p, 'S': Sp, 'token': t, 'c_gt': min(c, len(Sp) + 1)})
    info['intents'] = ints
    info['n_gt_leaves'] = len(doc.leaf)
    return info


def _gt_key(gt_an, gt_text):
    h = hashlib.md5((gt_text or '').encode('utf-8', 'replace')).hexdigest()
    flags = ''.join('%d%d' % (bool(e['bg']), e['n_vis'] > 0) for e in gt_an['elems'])
    return h + hashlib.md5(flags.encode()).hexdigest()[:8]


def gt_cached(gt_an, gt_text):
    k = _gt_key(gt_an, gt_text)
    hit = _GT_CACHE.get(k)
    if hit is None:
        if len(_GT_CACHE) > 512:
            _GT_CACHE.clear()
        hit = _GT_CACHE[k] = gt_prepare(gt_an, gt_text)
    return hit


# ---- score
def _row(it, c_p, matched):
    return {'family': it['family'], 'prop': it['prop'], 'n': len(it['S']), 'c_gt': it['c_gt'], 'c_p': c_p,
            'matched': matched, 'score': min(1.0, it['c_gt'] / c_p)}


def _flat(gt_info, why):
    """No usable structure, every intent costs |S|."""
    rows = [_row(it, len(it['S']), False) for it in gt_info['intents']]
    if not rows:
        return None, {'why': why, 'intents': []}
    return float(sum(r['score'] for r in rows) / len(rows)), {'why': why, 'intents': rows}


def epure(gt_info, out_text, pairs, doc=None):
    """-> (E or None, details). pairs = {GT elem idx: output elem idx} from the reward's matcher."""
    ints = gt_info.get('intents') or []
    if not ints:
        return None, {'why': gt_info.get('why') or 'no_intents', 'intents': []}
    if pairs is None:
        return _flat(gt_info, 'no_pairs')               # must be the reward's pairs
    doc = doc if doc is not None else Doc(out_text)
    if not doc.ok:
        return _flat(gt_info, 'out_' + (doc.why or 'parse'))
    pr = {}
    for k, v in (pairs or {}).items():
        try:
            pr[int(k)] = int(v)
        except (TypeError, ValueError):
            pass
    rows = []
    for it in ints:
        mp = [pr.get(k) for k in it['S']]
        if any(v is None or v not in doc.leaf for v in mp) or len(set(mp)) < len(mp):
            rows.append(_row(it, len(it['S']), False))
            continue
        M = frozenset(mp)
        c = move_cost(doc, M) if it['family'] == 'move' else restyle_cost(doc, it['prop'], M)
        # infeasible or dearer plans are capped at |S| + 1
        rows.append(_row(it, len(M) + 1 if math.isinf(c) else min(max(1, c), len(M) + 1), True))
    det = {'why': '', 'intents': rows, 'profile': purity_profile(None, doc)}
    for fam in ('move', 'restyle'):
        v = [r['score'] for r in rows if r['family'] == fam]
        det[fam] = float(sum(v) / len(v)) if v else None
    return float(sum(r['score'] for r in rows) / len(rows)), det


class _Cap(BaseException):
    """BaseException so that `except Exception` in the capped code cannot swallow the timeout."""


_ARMED = [False]


def _ring(_s, _f):
    if _ARMED[0]:
        raise _Cap()


def _arm():
    t0 = time.monotonic()
    try:
        old = signal.signal(signal.SIGALRM, _ring)
    except ValueError:                  # no cap off the main thread
        return None
    _ARMED[0] = True
    prev = signal.setitimer(signal.ITIMER_REAL, TIME_CAP)
    return [old, prev, t0]


def _disarm(a):
    _ARMED[0] = False
    if not a:
        return
    old, prev, t0 = a
    a.clear()
    signal.setitimer(signal.ITIMER_REAL, 0)
    signal.signal(signal.SIGALRM, old if old is not None else signal.SIG_DFL)
    if prev[0] > 0:
        signal.setitimer(signal.ITIMER_REAL, max(1e-6, prev[0] - (time.monotonic() - t0)), prev[1])


def _fallback(info, why):
    if info and info.get('intents'):
        return _flat(info, why)
    return None, {'why': 'gt_' + why, 'intents': []}


def svg_epure_detail_worker(args):
    """Pool entry (an, raw, gt, gt_text, pairs) -> (E or None, details).
    A timeout or error scores as unstructured output (c_P = |S|).
    """
    an, raw, gt, gt_text, pairs = (tuple(args) + (None,) * 5)[:5]
    box = [None]
    armed = _arm()
    try:
        try:
            info = box[0] = gt if isinstance(gt, dict) and gt.get('epure_version') else gt_cached(gt, gt_text)
            if not info.get('intents'):
                return None, {'why': info.get('why') or 'no_intents', 'intents': []}
            if an is not None and not an.get('ok', True):
                return _flat(info, 'out_not_ok')
            return epure(info, bytes(raw) if isinstance(raw, bytearray) else raw, pairs)
        except _Cap:
            return _fallback(box[0], 'timeout')
        except Exception as ex:
            return _fallback(box[0], 'error:' + type(ex).__name__)
        finally:
            _disarm(armed)
    except _Cap:                                         # cap fired after the work
        _disarm(armed)
        return _fallback(box[0], 'timeout')


def svg_epure_worker(args):
    return svg_epure_detail_worker(args)[0]


def purity_profile(text, doc=None):
    """Diagnostic. Per color property, number of sources and the top source's share of leaves."""
    doc = doc if doc is not None else Doc(text)
    if not doc.ok:
        return None
    n = max(1, len(doc.leaf))
    out = {}
    for p in RESTYLE_PROPS:
        cnt = {}
        for s, fp in doc.F.items():
            k = sum(1 for u, q in fp if q == p and isinstance(u, int))
            if k:
                cnt[s] = k
        out[p] = {'n_sources': len(cnt), 'top_share': (max(cnt.values()) / n) if cnt else 0.0}
    return out


# ---- self-test
def _selftest():
    H = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">'

    def doc(body):
        return Doc(H + body + '</svg>')
    ok = True

    def check(name, got, want):
        nonlocal ok
        flag = 'ok ' if got == want else 'BAD'
        ok &= got == want
        print('%s %-46s got %s want %s' % (flag, name, got, want))
    # restyle
    d = doc('<style>.a{fill:red}.b{fill:red}</style><rect class="a"/><rect class="a"/><rect class="b"/>')
    check('pure class', restyle_cost(d, 'fill', {0, 1}), 1)
    d = doc('<style>.s{fill:red}</style><rect class="s"/><rect class="s"/><rect class="s"/><rect class="s"/><rect class="s"/>')
    check('overshared class (S=2 of 5)', restyle_cost(d, 'fill', {0, 1}), 2)
    check('overshared class (S=4 of 5)', restyle_cost(d, 'fill', {0, 1, 2, 3}), 2)
    d = doc('<style>.k{}</style><rect class="k" fill="red"/><rect class="k" fill="red"/>')
    check('empty rule + dummy class is no source', restyle_cost(d, 'fill', {0, 1}), 2)
    d = doc('<style>.k{stroke-width:2}</style><rect class="k" fill="red"/><rect class="k" fill="red"/>')
    check('rule without the property is no source', restyle_cost(d, 'fill', {0, 1}), 2)
    d = doc('<style>.k{fill:red}</style><rect class="k" style="fill:blue"/><rect class="k" style="fill:blue"/>')
    check('inline beats class rule', restyle_cost(d, 'fill', {0, 1}), 2)
    d = doc('<style>.k{fill:red}</style><rect class="k" fill="blue"/><rect class="k" fill="blue"/>')
    check('class rule beats presentation attribute', restyle_cost(d, 'fill', {0, 1}), 1)
    d = doc('<style>rect{fill:red} .k{fill:blue}</style><rect class="k"/><rect class="k"/><rect/>')
    check('specificity: .k beats rect', restyle_cost(d, 'fill', {0, 1}), 1)
    d = doc('<style>.k{fill:blue} .j{fill:red}</style><rect class="k j"/><rect class="k j"/><rect class="k"/>')
    check('order: later rule wins', restyle_cost(d, 'fill', {0, 1}), 1)
    d = doc('<g fill="red"><rect/><rect/></g><rect fill="red"/>')
    check('group attribute inherited, pure', restyle_cost(d, 'fill', {0, 1}), 1)
    d = doc('<g fill="red"><rect/><rect/><rect/></g>')
    check('group attribute, one outsider', restyle_cost(d, 'fill', {0, 1}), 2)
    d = doc('<rect/><rect/>')
    check('no explicit source costs 1 each', restyle_cost(d, 'fill', {0, 1}), 2)
    d = Doc('<svg viewBox="0 0 100 100"><style>.k{fill:red}</style><rect class="k"/><rect class="k"/></svg>')
    check('no xmlns: CSS ignored by cairosvg', restyle_cost(d, 'fill', {0, 1}), 2)
    d = doc('<g color="red"><rect fill="currentColor"/><rect fill="currentColor"/></g>')
    check('currentColor: nested source', restyle_cost(d, 'fill', {0, 1}), 1)
    d = doc('<defs><rect id="r" width="5" height="5"/></defs><use href="#r" class="k"/><use href="#r" class="k"/>'
            '<style>.k{fill:red}</style>')
    check('<use> content inherits the use', restyle_cost(d, 'fill', {0, 1}), 1)
    d = doc('<defs><rect id="r" width="5" height="5" fill="red"/></defs><use href="#r"/><use href="#r"/><use href="#r"/>')
    check('<use> content own fill, 2 of 3 uses: infeasible', restyle_cost(d, 'fill', {0, 1}), math.inf)
    check('<use> content own fill, all 3 uses: one edit', restyle_cost(d, 'fill', {0, 1, 2}), 1)
    d = doc('<style>.k{fill:red}</style><defs><rect id="r" class="k"/></defs><use href="#r"/><use href="#r"/>'
            '<rect class="k"/><rect class="k"/>')
    check('locked <use> outsiders cannot be pinned', restyle_cost(d, 'fill', {2, 3}), 2)
    d = doc('<defs><rect id="r" width="5" height="5"/></defs><use href="#r" fill="red"/><use href="#r" fill="red"/>'
            '<g fill="blue"><use href="#r"/><use href="#r"/></g>')
    check('<use> content inheriting from the use is not locked', restyle_cost(d, 'fill', {2, 3}), 1)
    d = doc('<style>.k{fill:red}</style><defs><marker id="m"><path class="k" d="M0 0L5 5"/></marker></defs>'
            '<path class="k" d="M0 0L9 9" marker-end="url(#m)"/><path class="k" d="M0 9L9 0"/>')
    check('marker content is collateral', restyle_cost(d, 'fill', {0, 1}), 2)
    d = doc('<style>.k{fill:red}</style><line class="k"/><rect class="k"/><rect class="k"/>')
    check('fill of a <line> paints nothing', restyle_cost(d, 'fill', {1, 2}), 1)
    d = doc('<style>.k{fill:red}</style><path class="k" d="M0 0 L5 5 l5 5 M1 0 H9"/><rect class="k"/><rect class="k"/>'
            '<rect class="k"/>')
    check('zero-area path fills nothing', restyle_cost(d, 'fill', {1, 2, 3}), 1)
    d = doc('<style>.k{fill:red}</style><path class="k" d="M0 0 C5 0 5 5 0 5"/><rect class="k"/><rect class="k"/>'
            '<rect class="k"/>')
    check('a curved open path does fill', restyle_cost(d, 'fill', {1, 2, 3}), 2)
    # paint servers
    R4 = lambda a: ''.join('<rect x="%d" width="9" height="9" %s/>' % (10 * i, a) for i in range(4))
    d = doc(R4('fill="url(#zz) red"'))
    check('url(#missing) red: the fallback is per element', restyle_cost(d, 'fill', {0, 1, 2, 3}), 4)
    d = doc('<rect id="q" width="1" height="1"/>' + R4('fill="url(#q) red"'))
    check('url(#a rect) red: no paint server', restyle_cost(d, 'fill', {1, 2, 3, 4}), 4)
    G = '<linearGradient id="g"><stop stop-color="red"/></linearGradient>'
    d = doc(G + R4('fill="url(#g) red"'))
    check('a real gradient shared by the members', restyle_cost(d, 'fill', {0, 1, 2, 3}), 1)
    d = doc(G + R4('fill="url( #g ) red"'))
    check('url( #g ): cairosvg misses the id', restyle_cost(d, 'fill', {0, 1, 2, 3}), 4)
    d = doc(G + ''.join('<line x1="0" y1="%d" x2="50" y2="%d" stroke="url(#g) red"/>' % (5 * i, 5 * i) for i in range(4)))
    check('objectBoundingBox gradient on a flat line', restyle_cost(d, 'stroke', {0, 1, 2, 3}), 4)
    d = doc(G.replace('id="g"', 'id="g" gradientUnits="userSpaceOnUse"') +
            ''.join('<line x1="0" y1="%d" x2="50" y2="%d" stroke="url(#g)"/>' % (5 * i, 5 * i) for i in range(4)))
    check('userSpaceOnUse gradient on a flat line', restyle_cost(d, 'stroke', {0, 1, 2, 3}), 1)
    d = doc(G.replace('id="g"', 'id="B"') + '<linearGradient id="A" href="#B"/>' + R4('fill="url(#A)"') +
            ''.join('<rect y="50" x="%d" width="9" height="9" fill="url(#B)"/>' % (10 * i) for i in range(3)))
    check('gradient href chain: stops shared with outsiders', restyle_cost(d, 'fill', {0, 1, 2, 3}), 4)
    d = doc('<pattern id="p"><rect width="9" height="9" fill="red"/></pattern>' + R4('fill="url(#p) red"'))
    check('pattern without width/height: fallback', restyle_cost(d, 'fill', {0, 1, 2, 3}), 4)
    # <use>
    d = doc('<style>.k{fill:red}</style><defs><rect id="r" class="k" width="5" height="5"/></defs><use href="#r" '
            'class="k"/><use href="#r" class="k"/>' + '<rect class="k"/>' * 5)
    check('<use> + content in one class: override impossible', restyle_cost(d, 'fill', {0, 1}), 6)
    d = Doc(H.replace('<svg ', '<svg xmlns:xlink="http://www.w3.org/1999/xlink" ') +
            '<defs><rect id="a" width="5" height="5"/><rect id="b" width="5" height="5" fill="red"/></defs>'
            '<use href="#a" xlink:href="#b"/><use href="#a" xlink:href="#b"/><use href="#b"/></svg>')
    check('xlink:href wins over href (locked, shared)', restyle_cost(d, 'fill', {0, 1}), math.inf)
    # move
    d = doc('<g><rect/><text>a</text></g><rect/>')
    check('pure group handle', move_cost(d, {0, 1}), 1)
    d = doc('<g><rect/><text>a</text><rect/></g>')
    check('group with an outsider: per element', move_cost(d, {0, 1}), 2)
    d = doc('<g><g><rect/><text>a</text></g><rect/></g>')
    check('nested pure subgroup', move_cost(d, {0, 1}), 1)
    d = doc('<g><rect width="100" height="100"/><rect/><rect/></g>')
    check('background leaf counts as outsider', move_cost(d, {1, 2}), 2)
    d = doc('<g id="x"><rect/><rect/></g><use href="#x"/>')
    check('a <use> clone dragged by the group', move_cost(d, {0, 1}), 2)
    d = doc('<g id="x"><rect/><rect/></g><defs><use id="u" href="#x"/></defs><use href="#u"/>')
    check('a clone through a <use> in defs (pin)', move_cost(d, {0, 1}), 2)
    d = doc('<rect id="r"/><rect/><rect/><use href="#r"/>')
    check('a member leaf cloned by an outsider (pin)', move_cost(d, {0, 1}), 3)
    d = doc('<g><g id="x"><rect/><rect/></g></g><use href="#x"/>')
    check('outer group: the clone does not follow', move_cost(d, {0, 1}), 1)
    d = doc('<g id="x"><rect/><rect/><rect/></g><use href="#x"/>')
    check('handle inside an outsider clone: infeasible', move_cost(d, {0, 1}), math.inf)
    # score
    gi = {'epure_version': VERSION, 'intents': [{'family': 'restyle', 'prop': 'fill', 'S': [0, 1], 'c_gt': 1},
                                                {'family': 'move', 'prop': None, 'S': [0, 1], 'c_gt': 1}]}
    s, det = epure(gi, H + '<g><rect fill="red"/><rect fill="red"/></g></svg>', {0: 0, 1: 1})
    check('epure flat colours, pure group', round(s, 3), 0.75)
    s, det = epure(gi, H + '<g><rect fill="red"/><rect fill="red"/></g></svg>', {0: 0})
    check('unmatched -> |S|', round(s, 3), 0.5)
    print('SELFTEST', 'PASS' if ok else 'FAIL')
    return ok


if __name__ == '__main__':
    sys.exit(0 if _selftest() else 1)
