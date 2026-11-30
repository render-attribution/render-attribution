"""SVG "structure kept" metrics for the code table: Rel-SR of groups and containment, and the shared-fill share.

Elements are matched with the reward's matcher (tau = 3% of the diagonal). A group or containment instance is kept
when its matched elements share a proper <g> with no elements owned from outside. Instances with near-identical
twins outside them are not scored. Shared fill is the share of filled elements whose fill comes from a shared site.
"""
import importlib.util
import os
import re
import signal
from collections import defaultdict

import numpy as np
from scipy.ndimage import distance_transform_edt

import svg_figure as F                  # noqa: F401  (repo root on sys.path, fonts)
import ragrpo
from ragrpo.match import match_svg, svg_points
from ragrpo.trace import svg as S

TAU = 0.03                    # matching tolerance, fraction of the image diagonal
OWN_T = 0.01                  # ownership tolerance for unmatched outputs, fraction of the diagonal
CAP = 0.8                     # relations cover < 80% of the visible elements
AMB = 0.5                     # twins lie within AMB * TAU (Chamfer)
SVG_PROPS = ('fill', 'stroke', 'stroke-width', 'font-size')
SVG_COLOUR = ('fill', 'stroke')
CLOSED = {'rect', 'circle', 'ellipse', 'polygon', 'path'}
SKIP = {'defs', 'marker', 'clipPath', 'mask', 'pattern', 'symbol'}
TYPES = ['group', 'contain']
JOB_CAP = 120                 # seconds, for the reference and again for the program


class _TO(BaseException):
    pass


def _alarm(_s, _f):
    raise _TO()


def _tg(n):
    return n.tag.split('}')[-1] if isinstance(n.tag, str) else ''


# --- ownership
def _elem_crops(ids, ks, t):
    """element -> (y0, x0, mask crop, yd, xd, crop dilated by t px)."""
    from scipy.ndimage import find_objects
    lab = np.where(ids >= 0, ids + 1, 0)
    sl = find_objects(lab)
    H, W = ids.shape
    ti = int(np.ceil(t))
    out = {}
    for k in ks:
        if k >= len(sl) or sl[k] is None:
            continue
        ys, xs = sl[k]
        m = ids[ys, xs] == k
        if not m.any():
            continue
        y0, x0 = ys.start, xs.start
        yd, xd = max(0, y0 - ti), max(0, x0 - ti)
        y1, x1 = min(H, ys.stop + ti), min(W, xs.stop + ti)
        big = np.zeros((y1 - yd, x1 - xd), bool)
        big[y0 - yd:y0 - yd + m.shape[0], x0 - xd:x0 - xd + m.shape[1]] = m
        dil = distance_transform_edt(~big) <= t
        out[k] = (y0, x0, m, yd, xd, dil)
    return out


def _ov(ya, xa, a, yb, xb, b):
    y0, x0 = max(ya, yb), max(xa, xb)
    y1, x1 = min(ya + a.shape[0], yb + b.shape[0]), min(xa + a.shape[1], xb + b.shape[1])
    if y1 <= y0 or x1 <= x0:
        return 0
    return int((a[y0 - ya:y1 - ya, x0 - xa:x1 - xa] & b[y0 - yb:y1 - yb, x0 - xb:x1 - xb]).sum())


def cov_tables(out_ids, ovis, ocls, gt_ids, gvis, gcls):
    """cov[j, k] = share of output j's pixels near reference k, rc[j, k] the reverse. Same class only."""
    H, W = gt_ids.shape
    t = max(2.0, round(OWN_T * float(np.hypot(H, W))))
    O, G = _elem_crops(out_ids, ovis, t), _elem_crops(gt_ids, gvis, t)
    n_out = {j: int(O[j][2].sum()) if j in O else 0 for j in ovis}
    n_gt = {k: int(G[k][2].sum()) if k in G else 0 for k in gvis}
    cov, rc = {}, {}
    for j in sorted(O):
        ya, xa, a, yad, xad, ad = O[j]
        for k in sorted(G):
            if ocls.get(j) != gcls.get(k):
                continue
            yb, xb, b, ybd, xbd, bd = G[k]
            if ya >= ybd + bd.shape[0] or ybd >= ya + a.shape[0] or xa >= xbd + bd.shape[1] or xbd >= xa + a.shape[1]:
                continue
            c = _ov(ya, xa, a, ybd, xbd, bd)
            if c:
                ex = _ov(ya, xa, a, yb, xb, b)                 # exact overlap, tie-break only
                cov[j, k] = (c / n_out[j], ex / max(1, n_out[j]))
                rc[j, k] = (_ov(yb, xb, b, yad, xad, ad) / max(1, n_gt[k]), ex / max(1, n_gt[k]))
    return cov, rc


def pixel_owner(cov, rc, ovis):
    """output element -> reference owner (>= 50% of its pixels near it, covers >= 10% of it), or None."""
    best = defaultdict(list)
    for (j, k), c in cov.items():
        if c[0] >= 0.5 and rc[j, k][0] >= 0.1:
            best[j].append((c[0], rc[j, k][0], c[1], k))
    res = {}
    for j in sorted(ovis):
        cs = best.get(j)
        if not cs:
            res[j] = None
            continue
        top = max(x[0] for x in cs)
        res[j] = max((x for x in cs if x[0] >= top - 0.1), key=lambda x: (x[1], x[0], x[2], -x[3]))[3]
    return res


def owners(cov, rc, out_vis, out2gt):
    """Matched partner first, else the pixel owner."""
    prim = pixel_owner(cov, rc, out_vis)
    return {j: (out2gt[j] if j in out2gt else prim[j]) for j in sorted(out_vis)}


def twins(els, same):
    """{k: same-class reference elements the matcher could confuse with k}"""
    out = defaultdict(set)
    r = AMB * TAU
    for x, a in enumerate(els):
        for b in els[x + 1:]:
            if not same(a, b):
                continue
            if np.linalg.norm(np.asarray(a['c']) - np.asarray(b['c'])) > r + 0.5 * max(a['ext'], b['ext']):
                continue
            d = np.linalg.norm(a['pts'][:, None] - b['pts'][None], axis=-1)
            if 0.5 * (d.min(1).mean() + d.min(0).mean()) < r:
                out[a['k']].add(b['k'])
                out[b['k']].add(a['k'])
    return out


def identifiable(parts, allowed, tw):
    return all(tw.get(k, set()) <= allowed for k in parts)


def set_cover(sets):
    """Minimum number of sites covering every element (exact up to 12 candidates, then greedy)."""
    need = [s for s in sets if s]
    base = len(sets) - len(need)
    if not need:
        return base
    cands = sorted(set().union(*need), key=repr)
    if len(cands) <= 12:
        from itertools import combinations
        for r in range(1, len(cands) + 1):
            for E in combinations(cands, r):
                Es = set(E)
                if all(s & Es for s in need):
                    return base + r
    left, n = list(need), 0
    while left:
        best = max(cands, key=lambda c: (sum(1 for s in left if c in s), repr(c)))
        left = [s for s in left if best not in s]
        n += 1
    return base + n


def purity_one(S_all, vis, kind_of, owner, val_kind):
    """'shared' is the table's shared fill. The other fields are diagnostics."""
    R = sorted(S_all)
    out = {'n': len(R), 'shared': None, 'top': None, 'sc_num': 0, 'sc_den': 0, 'mix_num': 0, 'mix_den': 0}
    if not R:
        return out
    users = defaultdict(set)
    for j in R:
        for s in S_all[j]:
            users[s].add(j)
    shared = {s for s, u in users.items() if len(u) >= 2}
    out['shared'] = sum(1 for j in R if S_all[j] & shared) / len(R)
    out['top'] = max([len(u) for u in users.values()] + [1]) / len(R)
    vset = set(vis)
    kinds = defaultdict(list)
    for j in R:
        k = owner.get(j) if j in vset else None
        if k is not None and k in kind_of:
            kinds[kind_of[k]].append(j)
    for _key, js in sorted(kinds.items(), key=lambda x: repr(x[0])):
        if len(js) >= 2:
            out['sc_num'] += set_cover([S_all[j] for j in js]) - 1
            out['sc_den'] += len(js) - 1
    for s in sorted(shared, key=repr):
        A = [j for j in sorted(users[s]) if j in vset and owner.get(j) is not None]
        if len(A) >= 2:
            ks = defaultdict(int)
            for j in A:
                vk = val_kind.get(owner[j])
                ks[vk if vk is not None else ('absent',)] += 1
            out['mix_num'] += len(A) - max(ks.values())
            out['mix_den'] += len(A)
    return out


# --- property sources
_EPX = None


def epx():
    """Private copy of ragrpo.editcost_svg that also resolves stroke-width and font-size."""
    global _EPX
    if _EPX is None:
        path = os.path.join(os.path.dirname(ragrpo.__file__), 'editcost_svg.py')
        spec = importlib.util.spec_from_file_location('ragrpo.editcost_svg_relsr', path)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        m.PROPS = ('fill', 'stroke', 'color') + SVG_PROPS[2:]
        m.RESTYLE_PROPS = SVG_PROPS

        class DocX(m.Doc):
            def __init__(self, text):
                self._pm = {}
                super().__init__(text)

            def _parts(self, el, depth=0):
                r = super()._parts(el, depth)
                if depth == 0:
                    self._pm[el] = r
                return r
        m.DocX = DocX
        _EPX = m
    return _EPX


def _num(v):
    m = re.match(r'\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*(px)?\s*$', v or '')
    return round(float(m.group(1)), 3) if m else (v or '').strip().lower()


def _col(v):
    if v is None:
        return (0.0, 0.0, 0.0, 1.0)
    try:
        from cairosvg.colors import color
        return tuple(round(float(x), 3) for x in color(v.strip()))
    except Exception:
        return v.strip().lower()


def svg_norm(p, v):
    if p in SVG_COLOUR:
        return _col(v)
    if v is None:
        return 'default'
    return _num(v)


def svg_leaf(doc, u, p):
    """-> (paints p, frozenset of sites, values) of leaf u."""
    E = epx()
    n = doc.leaf.get(u)
    parts = doc._pm.get(n) if n is not None else None
    if not parts:
        return False, frozenset(), ()
    chs, vs = doc.chains[p].get(u, []), doc.vals[p].get(u, [])
    i, rel, sites, vals = 0, False, set(), set()
    for st, tg, _owner, _el in parts:
        if p == 'fill' and tg == 'line':
            continue
        ch = chs[i] if i < len(chs) else ()
        v = vs[i] if i < len(vs) else None
        i += 1
        if p == 'fill':
            ok = not E._off(v)
        elif p == 'stroke':
            ok = v is not None and not E._off(v)
        elif p == 'stroke-width':
            sv = (st.get('stroke') or (None,))[0]
            ok = sv is not None and not E._off(sv)
        else:                                            # font-size, text only
            ok = tg not in E.SHAPES and tg != 'line'
        if not ok:
            continue
        rel = True
        if ch:
            sites.update(ch)
        else:
            sites.add(('dflt', u))
        vals.add(svg_norm(p, v))
    return rel, frozenset(sites), tuple(sorted(vals, key=repr))


def prop_table(doc, vis, p):
    St, V = {}, {}
    if doc is None or not doc.ok:
        return St, V
    for u in sorted(vis):
        r, s, v = svg_leaf(doc, u, p)
        if r:
            St[u], V[u] = s, v
    return St, V


# --- relations
def _lca(nodes):
    anc = None
    for n in nodes:
        chain = [n] + list(n.iterancestors())
        anc = chain if anc is None else [x for x in anc if x in set(chain)]
    return anc[0] if anc else None


def _under(n):
    return frozenset(int(d.get('data-pid')) for d in n.iter() if isinstance(d.tag, str) and d.get('data-pid') is not None)


def _pid_nodes(root):
    return {int(n.get('data-pid')): n for n in root.iter() if isinstance(n.tag, str) and n.get('data-pid') is not None}


def gt_relations(g, root):
    """Reference group and containment instances."""
    vis = sorted(k for k, e in enumerate(g['elems']) if not e['bg'] and e['n_vis'] > 0)
    vset = set(vis)
    rel = {t: [] for t in TYPES}
    if root is None:
        return rel
    nodes = _pid_nodes(root)
    seen = set()
    for gn in root.iter():
        if _tg(gn) != 'g' or any(_tg(a) in SKIP for a in gn.iterancestors()):
            continue
        mem = frozenset(k for k in _under(gn) if k in vset)
        if 2 <= len(mem) < CAP * len(vis) and mem not in seen:
            seen.add(mem)
            rel['group'].append(sorted(mem))
    rel['group'].sort()
    ids = g['ids']
    box = {}
    for k in vis:
        ys, xs = np.nonzero(ids == k)
        box[k] = (xs.min(), ys.min(), xs.max(), ys.max()) if len(xs) else None
    for c in vis:
        if g['elems'][c]['tag'] not in CLOSED or box[c] is None or c not in nodes:
            continue
        x0, y0, x1, y1 = box[c]
        if (x1 - x0) * (y1 - y0) < 400:
            continue
        inside = []
        for x in vis:
            if x == c or box[x] is None:
                continue
            ys, xs = np.nonzero(ids == x)
            if np.mean((xs >= x0) & (xs <= x1) & (ys >= y0) & (ys <= y1)) >= 0.9 and \
                    (xs.max() - xs.min()) * (ys.max() - ys.min()) < 0.6 * (x1 - x0) * (y1 - y0):
                inside.append(x)
        for x in inside:
            if x not in nodes:
                continue
            L = _lca([nodes[c], nodes[x]])
            if L is not None and L is not root and _tg(L) == 'g' and (_under(L) & vset) <= set(inside) | {c}:
                rel['contain'].append([c, x, sorted(inside)])
    return rel


def filter_identifiable(rel, tw):
    out = {}
    for t in TYPES:
        keep = []
        for inst in rel[t]:
            if t == 'group':
                parts, allowed = inst, set(inst)
            else:
                parts, allowed = [inst[0], inst[1]], set(inst[2]) | {inst[0]}
            if identifiable(parts, allowed, tw):
                keep.append(inst)
        out[t] = keep
    return out


def rel_check(rel, pairs, root, own, ovis):
    """-> {type: [(matched, kept)]} aligned with rel"""
    out = {t: [] for t in TYPES}
    nodes = _pid_nodes(root) if root is not None else {}
    ov = set(ovis)

    def pure_node(L, M):
        if L is None or L is root or _tg(L) != 'g':
            return 0
        return int(all(own.get(j) is None or own[j] in M for j in _under(L) if j in ov))
    for mem in rel['group']:
        ok = all(k in pairs for k in mem)
        s = 0
        if ok and nodes and all(pairs[k] in nodes for k in mem):
            s = pure_node(_lca([nodes[pairs[k]] for k in mem]), set(mem))
        out['group'].append((int(ok), s))
    for c, x, inside in rel['contain']:
        ok = c in pairs and x in pairs
        s = 0
        if ok and nodes and pairs[c] in nodes and pairs[x] in nodes:
            s = pure_node(_lca([nodes[pairs[c]], nodes[pairs[x]]]), set(inside) | {c})
        out['contain'].append((int(ok), s))
    return out


# --- one figure, one program
def program(f, g, rel, kinds, val_kind, raw):
    """-> {'ok', 'rel', 'pur': {'fill': ...}} for one model output."""
    E = epx()
    res = {'ok': 0}
    if not raw:
        res['why'] = 'empty'
        return res
    b = raw.encode('utf-8', 'replace') if isinstance(raw, str) else raw
    an = S.analyse(b, f['w'], f['h'], (f['W0'], f['H0']))
    if not an.get('ok'):
        res['why'] = an.get('why') or 'fail'
        return res
    res['ok'] = 1
    _f1, pairs, _s = match_svg(an, g, TAU)
    pairs = {int(k): int(v) for k, v in pairs.items()}
    ovis = sorted(j for j, e in enumerate(an['elems']) if not e['bg'] and e['n_vis'] > 0)
    gvis = sorted(k for k, e in enumerate(g['elems']) if not e['bg'] and e['n_vis'] > 0)
    cov, rc = cov_tables(an['ids'], ovis, {j: an['elems'][j]['cls'] for j in ovis},
                         g['ids'], gvis, {k: g['elems'][k]['cls'] for k in gvis})
    own = owners(cov, rc, ovis, {v: k for k, v in pairs.items()})
    try:
        doc = E.DocX(b)
    except Exception:
        doc = None
    root = doc.root if (doc is not None and getattr(doc, 'root', None) is not None) else S.tree_with_ids(b)
    doc_ok = int(doc is not None and doc.ok)
    res['rel'] = rel_check(rel, pairs, root, own, ovis)
    if doc_ok:
        S_fill, _V = prop_table(doc, sorted(doc.leaf), 'fill')
        res['pur'] = {'fill': purity_one(S_fill, ovis, kinds, own, val_kind)}
    else:
        res['pur'] = None
    return res


def job(args):
    """(record, name, reply) -> {'sid', 'n_rel', 'progs': {name: row}} or {'sid', 'error'}."""
    rec, name, raw = args
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(JOB_CAP)
    try:
        f = F.prep_figure(rec)
        if f is None:
            return {'sid': rec['sid'], 'error': 'gt_prep'}
        g = f['gt']
        E = epx()
        gdoc = E.DocX(f['gt_text'].encode('utf-8'))
        gvis = sorted(k for k, e in enumerate(g['elems']) if not e['bg'] and e['n_vis'] > 0)
        _gS, gV = prop_table(gdoc, gvis, 'fill')
        root = gdoc.root if gdoc.ok else S.tree_with_ids(f['gt_text'])
        rel = gt_relations(g, root)
        tw = twins(svg_points(g), lambda a, b: a['cls'] == b['cls'])
        rel = filter_identifiable(rel, tw)
        by = defaultdict(list)
        for u in gvis:
            if u in gV:
                by[(g['elems'][u]['cls'], gV[u])].append(u)
        kinds = {u: key for key, us in by.items() if len(us) >= 2 for u in us}
        val_kind = {u: (g['elems'][u]['cls'], gV[u]) for u in gV}
        out = {'sid': rec['sid'], 'n_rel': {t: len(rel[t]) for t in TYPES}, 'progs': {}}
        signal.alarm(JOB_CAP)
        try:
            out['progs'][name] = program(f, g, rel, kinds, val_kind, raw)
        except _TO:
            out['progs'][name] = {'ok': 0, 'why': 'timeout'}
        except Exception as ex:
            out['progs'][name] = {'ok': 0, 'why': 'error:' + type(ex).__name__, 'err': repr(ex)[:200]}
        return out
    except _TO:
        return {'sid': rec['sid'], 'error': 'timeout'}
    except Exception as ex:
        return {'sid': rec['sid'], 'error': 'error:' + type(ex).__name__, 'err': repr(ex)[:300]}
    finally:
        signal.alarm(0)
