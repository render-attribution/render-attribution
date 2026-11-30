"""Keep connector attachments intact when the verifier patches code.

A connector is a stroked line, polyline or open path. An end point touches element j when j's pixels lie within
tol px of it but j does not cover the whole disc. follow_edits() moves attached end points along with their shape."""
import re
import numpy as np
from . import svgdoc as SDoc

NUMRE = re.compile(r'-?\d*\.?\d+(?:[eE][-+]?\d+)?')
CMDRE = re.compile(r'[MmLlHhVvCcSsQqTtAaZz]|-?\d*\.?\d+(?:[eE][-+]?\d+)?')


def _num(at, nm, d=0.0):
    if nm not in at:
        return d
    m = SDoc.NUM.match(at[nm][0])
    return float(m.group(1)) if m else None


def path_ends(d):
    """Returns (first point, last point, closed) of a path in local units, or None."""
    toks = [(m.group(0), m.start(), m.end()) for m in CMDRE.finditer(d)]
    cur = np.zeros(2); start = None; sub = np.zeros(2); cmd = None; buf = []; closed = False; last = None
    ar = SDoc.ARITY

    def flush():
        nonlocal cur, start, sub, closed, last
        if cmd is None:
            return True
        u = cmd.upper(); n = ar[u]; rel = cmd.islower()
        if u == 'Z':
            cur = sub.copy(); closed = True; last = None
            return True
        if n == 0 or len(buf) % n:
            return False
        for j in range(0, len(buf), n):
            g = [float(t[0]) for t in buf[j:j + n]]
            if u == 'H':
                cur = np.array([g[0] + (cur[0] if rel else 0), cur[1]])
            elif u == 'V':
                cur = np.array([cur[0], g[0] + (cur[1] if rel else 0)])
            else:
                p = np.array(g[-2:]) + (cur if rel else 0)
                cur = p
            if u == 'M' and j == 0:
                sub = cur.copy()
                if start is None:
                    start = cur.copy()
            closed = False
        return True
    for t, a, b in toks:
        if t.isalpha():
            if not flush():
                return None
            cmd = t; buf = []
        else:
            if cmd is None:
                return None
            buf.append((t, a, b))
    if not flush() or start is None:
        return None
    return tuple(start), tuple(cur), closed


def connectors(st):
    """Returns ({k: [end 0, end 1] in px}, {k: tol px})."""
    doc = st.doc
    sc = st.tool.sc
    out, tol = {}, {}
    for k in st.vis:
        i = doc.leaf_node[k]
        if i is None:
            continue
        tag = st.an['elems'][k]['tag']
        if tag not in ('line', 'polyline', 'path'):
            continue
        sk = doc.value(k, 'stroke')
        if sk is None or sk.strip().lower() in ('none', 'transparent'):
            continue
        at = doc.nodes[i]['at']
        if tag == 'line':
            v = [_num(at, n) for n in ('x1', 'y1', 'x2', 'y2')]
            if None in v:
                continue
            ends = [(v[0], v[1]), (v[2], v[3])]
        elif tag == 'polyline':
            v = [float(x) for x in NUMRE.findall(at.get('points', ('',))[0])]
            if len(v) < 4:
                continue
            ends = [(v[0], v[1]), (v[-2], v[-1])]
        else:
            fl = doc.value(k, 'fill')
            if fl is None or fl.strip().lower() not in ('none', 'transparent'):
                continue
            pe = path_ends(at.get('d', ('',))[0])
            if pe is None or pe[2]:
                continue
            ends = [pe[0], pe[1]]
        M = doc.ctm(k)
        pts = []
        for x, y in ends:
            q = M @ np.array([x, y, 1.0])
            pts.append((q[0] * sc, q[1] * sc))
        if np.hypot(pts[0][0] - pts[1][0], pts[0][1] - pts[1][1]) < 3:
            continue
        sw = SDoc.NUM.match(doc.value(k, 'stroke-width', '1') or '1')
        swp = (float(sw.group(1)) if sw else 1.0) * sc * float(np.sqrt(abs(np.linalg.det(M[:2, :2]))))
        out[k] = pts
        tol[k] = max(4.0, swp / 2 + 3)
    return out, tol


def _touch(ids, p, j, tol, deep=0.9):
    h, w = ids.shape
    r = int(np.ceil(tol))
    x, y = p
    xi, yi = int(np.floor(x)), int(np.floor(y))
    x0, x1, y0, y1 = max(0, xi - r), min(w, xi + r + 1), max(0, yi - r), min(h, yi + r + 1)
    if x0 >= x1 or y0 >= y1:
        return None
    yy, xx = np.mgrid[y0:y1, x0:x1]
    disc = (xx + 0.5 - x) ** 2 + (yy + 0.5 - y) ** 2 <= tol * tol
    m = (ids[y0:y1, x0:x1] == j) & disc
    if not m.any():
        return None
    return 'inside' if m.sum() >= deep * disc.sum() else 'touch'


def _near_ids(ids, p, tol, skip):
    h, w = ids.shape
    r = int(np.ceil(tol))
    xi, yi = int(np.floor(p[0])), int(np.floor(p[1]))
    x0, x1, y0, y1 = max(0, xi - r), min(w, xi + r + 1), max(0, yi - r), min(h, yi + r + 1)
    if x0 >= x1 or y0 >= y1:
        return set()
    s = set(int(v) for v in np.unique(ids[y0:y1, x0:x1]) if v >= 0)
    return s - {skip}


def pairs(st):
    if getattr(st, '_att', None) is not None:
        return st._att
    con, tol = connectors(st)
    vis = set(st.vis)
    P = {}
    for k, ends in con.items():
        for e, p in enumerate(ends):
            js = set()
            for j in _near_ids(st.ids, p, tol[k], k):
                if j in vis and _touch(st.ids, p, j, tol[k]) == 'touch':
                    js.add(j)
            if js:
                P[(k, e)] = js
    st._att = (P, con, tol)
    return st._att


def check(st, st1, mp, removed=()):
    """Returns [(k, end, j)] pairs that touched in st but no longer do in st1."""
    P0, _c0, tol0 = pairs(st)
    if not P0:
        return []
    _P1, con1, _t1 = pairs(st1)
    broken = []
    for (k, e), js in P0.items():
        if k in removed:
            broken += [(k, e, j) for j in js]
            continue
        if any(j in removed for j in js):
            broken += [(k, e, j) for j in js if j in removed]
        if k not in mp:
            continue
        k1 = mp[k]
        if k1 not in con1:
            broken += [(k, e, j) for j in js if j not in removed]
            continue
        p1 = con1[k1][e]
        for j in js:
            if j in removed or j not in mp:
                continue
            # must still touch, not sit deep inside
            if _touch(st1.ids, p1, mp[j], tol0[k] + 1.5) != 'touch':
                broken.append((k, e, j)); continue
            # the anchor relative to the box must also be kept
            b0, b1 = st.bbox.get(j), st1.bbox.get(mp[j])
            if b0 is None or b1 is None:
                continue
            p0 = _c0[k][e]
            w0, h0 = max(1, b0[2] - b0[0] + 1), max(1, b0[3] - b0[1] + 1)
            w1, h1 = max(1, b1[2] - b1[0] + 1), max(1, b1[3] - b1[1] + 1)
            u0, v0 = (p0[0] - b0[0]) / w0, (p0[1] - b0[1]) / h0
            u1, v1 = (p1[0] - b1[0]) / w1, (p1[1] - b1[1]) / h1
            if abs(u1 - u0) * w1 > tol0[k] + 2 or abs(v1 - v0) * h1 > tol0[k] + 2:
                broken.append((k, e, j))
    return broken


def _fmt(old, v):
    return SDoc.fnum(round(v) if re.fullmatch(r'-?\d+', old.strip()) else v)


def end_edit(doc, k, e, newp_user):
    """Byte edits moving end point e of connector k to newp_user (root user units)."""
    i = doc.leaf_node[k]
    at = doc.nodes[i]['at']
    tag = doc.nodes[i]['tagname'].split(':')[-1]
    try:
        Mi = np.linalg.inv(doc.ctm(k))
    except np.linalg.LinAlgError:
        return None
    q = Mi @ np.array([newp_user[0], newp_user[1], 1.0])
    x, y = float(q[0]), float(q[1])
    if tag == 'line':
        nx, ny = ('x1', 'y1') if e == 0 else ('x2', 'y2')
        return [doc.attr_edit(i, nx, _fmt(at.get(nx, ('0',))[0], x)), doc.attr_edit(i, ny, _fmt(at.get(ny, ('0',))[0], y))]
    if tag == 'polyline':
        s, lo = at['points'][0], at['points'][1]
        ms = list(NUMRE.finditer(s))
        if len(ms) < 4 or len(ms) % 2:
            return None
        a, b = (ms[0], ms[1]) if e == 0 else (ms[-2], ms[-1])
        return [(lo + a.start(), lo + a.end(), _fmt(a.group(0), x).encode()), (lo + b.start(), lo + b.end(), _fmt(b.group(0), y).encode())]
    if tag == 'path':
        s, lo = at['d'][0], at['d'][1]
        if not s.isascii():
            return None
        toks = [(m.group(0), m.start(), m.end()) for m in CMDRE.finditer(s)]
        cmds = [j for j, t in enumerate(toks) if t[0].isalpha()]
        if not cmds:
            return None
        pe = path_ends(s)
        if pe is None:
            return None
        if e == 0:
            # only safe when every later command is absolute
            if toks[0][0] != 'M' or any(t[0].isalpha() and t[0].islower() for t in toks[1:]) or len(toks) < 3:
                return None
            a, b = toks[1], toks[2]
            return [(lo + a[1], lo + a[2], _fmt(a[0], x).encode()), (lo + b[1], lo + b[2], _fmt(b[0], y).encode())]
        c = toks[cmds[-1]][0]
        nums = toks[cmds[-1] + 1:]
        if c.upper() in ('Z', 'H', 'V') or len(nums) < 2:
            return None
        a, b = nums[-2], nums[-1]
        if c.isupper():
            return [(lo + a[1], lo + a[2], _fmt(a[0], x).encode()), (lo + b[1], lo + b[2], _fmt(b[0], y).encode())]
        dx, dy = x - pe[1][0], y - pe[1][1]
        return [(lo + a[1], lo + a[2], _fmt(a[0], float(a[0]) + dx).encode()), (lo + b[1], lo + b[2], _fmt(b[0], float(b[0]) + dy).encode())]
    return None


def follow_edits(st, k, args):
    """Move end points attached to shape k by p -> c + s (p - c) + d. Returns (edits, followers) or (None, None)."""
    P0, con, _t = pairs(st)
    doc = st.doc
    sx, sy, dx, dy, cx, cy = args
    sc = st.tool.sc
    edits, fol = [], set()
    for (m, e), js in P0.items():
        if k not in js or m == k:
            continue
        x, y = con[m][e][0] / sc, con[m][e][1] / sc
        nxy = (cx + sx * (x - cx) + dx, cy + sy * (y - cy) + dy)
        ed = end_edit(doc, m, e, nxy)
        if not ed:
            return None, None
        edits += ed; fol.add(m)
    if not fol:
        return None, None
    return edits, fol
