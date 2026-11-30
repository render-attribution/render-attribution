"""SVG tracing (Sec. 3.3): normal render, id render and element byte spans of one SVG program.

The id render paints every leaf in its own flat color (paint order kept, no antialiasing), so each
visible pixel maps to the element, and the bytes, that drew it. Also the hard IoU matcher of the
reported element F1 and the grouping / style relations of Rel.

"""
import io, re
from copy import deepcopy
import numpy as np
from lxml import etree
from PIL import Image
import cairosvg
from scipy.ndimage import binary_dilation, distance_transform_edt
from scipy.optimize import linear_sum_assignment

LEAF = {b'rect', b'circle', b'ellipse', b'line', b'polyline', b'polygon', b'path', b'text', b'use', b'image'}
SKIP_TAGS = {'defs', 'marker', 'clipPath', 'mask', 'pattern', 'symbol', 'style', 'title', 'desc',
             'metadata', 'linearGradient', 'radialGradient', 'filter', 'foreignObject', 'script'}
SKIP = {b'defs', b'marker', b'clipPath', b'mask', b'pattern', b'symbol', b'style', b'title', b'desc',
        b'metadata', b'linearGradient', b'radialGradient', b'filter', b'foreignObject', b'script'}
TAG = re.compile(rb'<(/?)([A-Za-z][\w:.-]*)((?:[^<>"\']|"[^"]*"|\'[^\']*\')*?)(/?)>')
COMMENT = re.compile(rb'<!--.*?-->', re.S)
LEVELS = np.array([0, 42, 85, 127, 170, 212, 255])
FLOOR = -0.2
IOU_THR = 0.5
DIL = 2


def svg_segment(b):
    s = b.find(b'<svg')
    if s < 0:
        return None
    e = b.rfind(b'</svg>')
    return (s, e + 6) if e > s else (s, len(b))


def find_elements(b, lo, hi):
    """Leaf drawables in paint order -> [(start, end, tag)], byte offsets into b."""
    masked = bytearray(b[:hi])
    for m in COMMENT.finditer(b, lo, hi):
        masked[m.start():m.end()] = b' ' * (m.end() - m.start())
    masked = bytes(masked)
    out, stack = [], []
    for m in TAG.finditer(masked, lo, hi):
        closing, name, selfc = m.group(1), m.group(2).split(b':')[-1], m.group(4)
        if closing:
            while stack:
                t = stack.pop()
                if t[0] == name:
                    if t[1] is not None:
                        out[t[1]] = (out[t[1]][0], m.end(), out[t[1]][2])
                    break
            continue
        in_skip = any(t[0] in SKIP for t in stack)
        in_text = any(t[0] == b'text' for t in stack)
        idx = None
        if name in LEAF and not in_skip and not in_text:
            out.append((m.start(), m.end() if selfc else hi, name))
            idx = len(out) - 1
        if not selfc:
            stack.append((name, idx))
    return out


def _decl(s):
    d = {}
    for part in (s or '').split(';'):
        if ':' in part:
            k, v = part.split(':', 1)
            d[k.strip().lower()] = v.strip().lower()
    return d


def _css(root):
    rules = {}
    for st in root.iter():
        if isinstance(st.tag, str) and st.tag.split('}')[-1] == 'style':
            for sel, decl in re.findall(r'([^{}]+)\{([^{}]*)\}', st.text or ''):
                for tokn in sel.replace(',', ' ').split():
                    rules.setdefault(tokn.strip(), {}).update(_decl(decl))
    return rules


def _node_props(n, css):
    tag = n.tag.split('}')[-1] if isinstance(n.tag, str) else ''
    d = dict(css.get(tag, {}))
    for c in (n.get('class') or '').split():
        d.update(css.get('.' + c, {}))
    if n.get('id'):
        d.update(css.get('#' + n.get('id'), {}))
    return d, _decl(n.get('style'))


def _get(n, prop, css, default, inherit=True):
    node = n
    while node is not None and isinstance(node.tag, str):
        cssd, inl = _node_props(node, css)
        v = inl.get(prop) or cssd.get(prop) or (node.get(prop) or '').strip().lower() or None
        if v and v != 'inherit':
            return v
        if not inherit:
            return default
        node = node.getparent()
    return default


def _off(v):
    return v in ('none', 'transparent') or bool(re.match(r'rgba\(.*,\s*0(\.0*)?\s*\)$', v or ''))


def _hidden(n, css):
    node = n
    while node is not None and isinstance(node.tag, str):
        cssd, inl = _node_props(node, css)
        for k in ('display',):
            if (inl.get(k) or cssd.get(k) or node.get(k)) == 'none':
                return True
        op = inl.get('opacity') or cssd.get('opacity') or node.get('opacity')
        try:
            if op is not None and float(str(op).rstrip('%')) == 0:
                return True
        except ValueError:
            pass
        node = node.getparent()
    return _get(n, 'visibility', css, 'visible') in ('hidden', 'collapse')


def _paint_flags(e, css):
    fill = _get(e, 'fill', css, 'black')
    stroke = _get(e, 'stroke', css, 'none')
    f_on = not _off(fill)
    s_on = not _off(stroke)
    try:
        if float(_get(e, 'fill-opacity', css, '1').rstrip('%')) == 0:
            f_on = False
        if float(_get(e, 'stroke-opacity', css, '1').rstrip('%')) == 0:
            s_on = False
        sw = _get(e, 'stroke-width', css, '1')
        if float(re.sub(r'[a-z%]+', '', sw) or 1) == 0:
            s_on = False
    except ValueError:
        pass
    if _hidden(e, css):
        f_on = s_on = False
    return f_on, s_on


def id_colour(k):
    """k -> '#rrggbb'. White (background) and black (overflow) are reserved."""
    k = k + 1
    if k >= 7 ** 3 - 1:
        return '#000000'
    r, g, b = k // 49, (k // 7) % 7, k % 7
    return '#%02x%02x%02x' % (LEVELS[r], LEVELS[g], LEVELS[b])


def decode_ids(rgba):
    """RGBA id render -> int32 map of element index, -1 = unowned, -2 = background."""
    a = rgba[..., 3]
    q = np.abs(rgba[..., :3, None].astype(int) - LEVELS[None, None, None, :]).argmin(-1)
    dev = np.abs(rgba[..., :3].astype(int) - LEVELS[q]).max(-1)
    k = q[..., 0] * 49 + q[..., 1] * 7 + q[..., 2] - 1
    out = np.where((a == 255) & (dev <= 10) & (k >= 0) & (k < 7 ** 3 - 2), k, -1).astype(np.int32)
    out[a == 0] = -2
    return out


def _render_rgba(svg_bytes, w, h):
    png = cairosvg.svg2png(bytestring=svg_bytes, output_width=w, output_height=h)
    return np.array(Image.open(io.BytesIO(png)).convert('RGBA'))


def _on_white(rgba):
    al = rgba[..., 3:4] / 255.0
    return (rgba[..., :3].astype(float) * al + 255.0 * (1 - al)).astype(np.uint8)


VOID = {'rect', 'circle', 'ellipse', 'line', 'polyline', 'polygon', 'path', 'image', 'use', 'stop', 'br'}


def salvage(svg):
    """Cut the half-written last tag of a truncated output and close open tags (None if no <svg)."""
    if not svg or '<svg' not in svg:
        return None
    if svg.rstrip().endswith('</svg>'):
        return svg
    cut = svg.rfind('<')
    if cut > 0 and '>' not in svg[cut:]:
        svg = svg[:cut]
    stack = []
    for m in re.finditer(r'<(/?)([a-zA-Z][\w:-]*)([^<>]*?)(/?)>', svg):
        closing, tag, _, self_close = m.group(1), m.group(2), m.group(3), m.group(4)
        if closing:
            while stack and stack.pop() != tag:
                pass
        elif not self_close and tag not in VOID:
            stack.append(tag)
    return svg + ''.join(f'</{t}>' for t in reversed(stack))


def _salvage(s):
    return salvage(s)


def analyse(raw, w, h, vb_wh=None):
    """Parse, render and attribute one SVG.

    vb_wh  (W, H) from the prompt. The root viewBox is forced to "0 0 W H". None for the GT.
    -> dict(ok, why, render, ids, elems=[{start,end,tag,cls,n_vis,bg}], vb_mismatch, nchar)
    """
    b = raw.encode('utf-8') if isinstance(raw, str) else raw
    out = {'ok': False, 'why': '', 'elems': [], 'vb_mismatch': False, 'nchar': len(b)}
    seg = svg_segment(b)
    if seg is None:
        out['why'] = 'no_svg'; return out
    lo, hi = seg
    body = b[lo:hi]
    if b'<image' in body or b'data:image' in body:
        out['why'] = 'raster'; return out
    els = find_elements(b, lo, hi)
    # inject ids back to front so earlier offsets stay valid
    mb = bytearray(b[lo:hi])
    for k in range(len(els) - 1, -1, -1):
        s, _e, name = els[k]
        p = s - lo + 1 + len(name)
        mb[p:p] = b' data-eid="%d"' % k
    txt = _salvage(bytes(mb).decode('utf-8', errors='replace'))
    try:
        root = etree.fromstring(txt.encode('utf-8'), etree.XMLParser(huge_tree=True, recover=False))
    except Exception as ex:
        out['why'] = 'parse'
        try:                 # byte offset of the line with the XML error
            ln = int(ex.position[0])
            out['err_byte'] = lo + len(b'\n'.join(body.split(b'\n')[:ln - 1])) + (1 if ln > 1 else 0)
        except Exception:
            pass
        return out
    if not isinstance(root.tag, str) or root.tag.split('}')[-1] != 'svg':
        out['why'] = 'parse'; return out
    if vb_wh is not None:
        want = '0 0 %d %d' % vb_wh
        have = ' '.join((root.get('viewBox') or '').replace(',', ' ').split())
        try:
            out['vb_mismatch'] = [float(x) for x in have.split()] != [float(x) for x in want.split()]
        except ValueError:
            out['vb_mismatch'] = True
        root.set('viewBox', want)
        for k in ('width', 'height'):
            if k in root.attrib:
                del root.attrib[k]
    try:
        rgba = _render_rgba(etree.tostring(root), w, h)
    except Exception:
        out['why'] = 'render'; return out
    render = _on_white(rgba)
    if not (render.mean(-1) < 250).any():
        out['why'] = 'blank'; out['render'] = render; return out

    # ---- id render
    r2 = deepcopy(root)
    byid = {}
    for n in r2.iter():
        if isinstance(n.tag, str) and n.get('data-eid') is not None:
            byid[int(n.get('data-eid'))] = n
    # the id render replaces each <use> by a <g> holding a copy of its target,
    # so explicit fills inside it cannot beat the id color
    idx_by_id = {n.get('id'): n for n in r2.iter() if isinstance(n.tag, str) and n.get('id')}
    for k, n in list(byid.items()):
        if n.tag.split('}')[-1] != 'use':
            continue
        href = n.get('href') or n.get('{http://www.w3.org/1999/xlink}href') or ''
        ref = idx_by_id.get(href.lstrip('#'))
        if ref is None or not href.startswith('#'):
            continue
        g = etree.Element('{http://www.w3.org/2000/svg}g')
        for att, v in n.attrib.items():
            if att not in ('x', 'y', 'width', 'height', 'href', '{http://www.w3.org/1999/xlink}href', 'transform'):
                g.set(att, v)
        g.set('transform', '%s translate(%s,%s)' % (n.get('transform') or '', n.get('x') or 0, n.get('y') or 0))
        cp = deepcopy(ref)
        cp.tag = '{http://www.w3.org/2000/svg}g'
        for d in cp.iter():
            if isinstance(d.tag, str) and 'id' in d.attrib:
                del d.attrib['id']
        g.append(cp)
        n.getparent().replace(n, g)
        byid[k] = g
    css2 = _css(r2)
    flags = {k: _paint_flags(n, css2) for k, n in byid.items()}
    subflags = {}
    for k, n in byid.items():
        for d in n.iter():
            if d is not n and isinstance(d.tag, str):
                subflags[d] = _paint_flags(d, css2)
    for n in r2.iter():
        if not isinstance(n.tag, str):
            continue
        if n.get('data-eid') is None and n not in subflags:
            n.set('style', (n.get('style') or '') + ';opacity:1;filter:none')
    kill = ('marker-start', 'marker-mid', 'marker-end', 'filter', 'mask')
    tail = ';opacity:1;fill-opacity:1;stroke-opacity:1;filter:none;marker-start:none;marker-mid:none;marker-end:none'
    for k, n in byid.items():
        c = id_colour(k)
        for d in n.iter():
            if not isinstance(d.tag, str):
                continue
            f_on, s_on = flags[k] if d is n else subflags[d]
            for att in kill:
                if att in d.attrib:
                    del d.attrib[att]
            d.set('style', (d.get('style') or '') + ';fill:%s;stroke:%s' % (
                c if f_on else 'none', c if s_on else 'none') + tail)
    r2.set('shape-rendering', 'crispEdges')
    r2.set('text-rendering', 'crispEdges')
    try:
        ids = decode_ids(_render_rgba(etree.tostring(r2), w, h))
    except Exception:
        out['why'] = 'id_render'; return out
    cnt = np.bincount(ids[ids >= 0].ravel(), minlength=len(els))
    # no antialiasing makes strokes thinner, so give unowned pixels within 2px to the nearest element
    if (ids >= 0).any():
        dist, (iy, ix) = distance_transform_edt(ids < 0, return_indices=True)
        grow = (ids < 0) & (dist <= 2)
        ids = ids.copy()
        ids[grow] = ids[iy[grow], ix[grow]]
    elems = []
    for k, (s, e, name) in enumerate(els):
        n_vis = int(cnt[k]) if k < len(cnt) else 0
        bg = False
        if n_vis and name in (b'rect', b'path', b'polygon'):
            ys, xs = np.nonzero(ids == k)
            bg = (xs.max() - xs.min() + 1) >= 0.95 * w and (ys.max() - ys.min() + 1) >= 0.95 * h
        elems.append({'start': s, 'end': e, 'tag': name.decode(), 'cls': 'text' if name == b'text' else 'graphic',
                      'n_vis': n_vis, 'bg': bool(bg)})
    out.update(ok=True, render=render, ids=ids, elems=elems)
    return out


def _crops(ids, elems):
    H, W = ids.shape
    res = []
    for k, el in enumerate(elems):
        if el['n_vis'] == 0 or el['bg']:
            res.append(None); continue
        ys, xs = np.nonzero(ids == k)
        y0, y1 = max(ys.min() - DIL, 0), min(ys.max() + DIL + 1, H)
        x0, x1 = max(xs.min() - DIL, 0), min(xs.max() + DIL + 1, W)
        c = np.zeros((y1 - y0, x1 - x0), bool)
        c[ys - y0, xs - x0] = True
        res.append((y0, x0, binary_dilation(c, iterations=DIL)))
    return res


def _iou(a, b):
    (ay, ax, am), (by, bx, bm) = a, b
    y0, x0 = min(ay, by), min(ax, bx)
    y1, x1 = max(ay + am.shape[0], by + bm.shape[0]), max(ax + am.shape[1], bx + bm.shape[1])
    if (min(ay + am.shape[0], by + bm.shape[0]) <= max(ay, by)) or (min(ax + am.shape[1], bx + bm.shape[1]) <= max(ax, bx)):
        return 0.0
    A = np.zeros((y1 - y0, x1 - x0), bool); B = np.zeros_like(A)
    A[ay - y0:ay - y0 + am.shape[0], ax - x0:ax - x0 + am.shape[1]] = am
    B[by - y0:by - y0 + bm.shape[0], bx - x0:bx - x0 + bm.shape[1]] = bm
    u = (A | B).sum()
    return float((A & B).sum() / u) if u else 0.0


def _centroid(c):
    y0, x0, m = c
    ys, xs = np.nonzero(m)
    return (x0 + xs.mean(), y0 + ys.mean())


def match(pred, gt):
    """One-to-one IoU matching of pred to GT elements on dilated masks, same class required.
    -> (n_matched, n_pred, n_gt, f1) for the hard match (IoU >= IOU_THR).
    Also sets pred['soft_f1'] with credit min(1, IoU / IOU_THR), pred['gt_soft'] and pred['unmatched_iou'].
    """
    pc, gc = _crops(pred['ids'], pred['elems']), _crops(gt['ids'], gt['elems'])
    P = [i for i, e in enumerate(pred['elems']) if not e['bg']]
    G = [j for j, e in enumerate(gt['elems']) if not e['bg'] and e['n_vis'] > 0]
    for e in pred['elems']:
        e['matched'] = 0
    pred['gt2pred'], pred['gt_soft'], pred['soft_f1'], pred['unmatched_iou'] = {}, {}, 0.0, []
    if not P or not G:
        return 0, len(P), len(G), 0.0
    MR = np.zeros((len(P), len(G)))
    for a, i in enumerate(P):
        if pc[i] is None:
            continue
        for bb, j in enumerate(G):
            if pred['elems'][i]['cls'] != gt['elems'][j]['cls']:
                continue
            MR[a, bb] = _iou(pc[i], gc[j])
    M = np.where(MR >= IOU_THR, MR, 0.0)
    r, c = linear_sum_assignment(-M)
    n, g2p = 0, {}
    for a, bb in zip(r, c):
        if M[a, bb] >= IOU_THR:
            pred['elems'][P[a]]['matched'] = 1
            g2p[G[bb]] = P[a]
            n += 1
    pred['gt2pred'] = g2p
    diag = float(np.hypot(*pred['ids'].shape))
    MC = np.clip(MR / IOU_THR, 0.0, 1.0)
    rs, cs = linear_sum_assignment(-(MC + 1e-3 * MR))
    ssum = 0.0
    for a, bb in zip(rs, cs):
        v = float(MR[a, bb])
        if v <= 0:
            continue
        i, j = P[a], G[bb]
        px, py = _centroid(pc[i]); gx, gy = _centroid(gc[j])
        d = float(np.hypot(px - gx, py - gy)) / max(diag, 1.0)
        pred['gt_soft'][j] = (i, v, max(0.0, 1.0 - min(1.0, d / 0.25)))
        ssum += float(MC[a, bb])
    pred['soft_f1'] = 2 * ssum / (len(P) + len(G))
    pred['unmatched_iou'] = [float(MR[:, bb].max()) for bb, j in enumerate(G) if j not in g2p]
    return n, len(P), len(G), 2 * n / (len(P) + len(G))



# ---- relations
def tree_with_ids(svg):
    """lxml tree where every leaf drawable carries data-pid = its index in analyse()'s elems."""
    b = svg.encode() if isinstance(svg, str) else svg
    seg = svg_segment(b)
    if seg is None:
        return None
    els = find_elements(b, *seg)
    mb = bytearray(b[seg[0]:seg[1]])
    for k in range(len(els) - 1, -1, -1):
        st, _e, name = els[k]; p = st - seg[0] + 1 + len(name); mb[p:p] = b' data-pid="%d"' % k
    try:
        return etree.fromstring(_salvage(bytes(mb).decode('utf-8', 'replace')).encode(),
                                etree.XMLParser(huge_tree=True))
    except Exception:
        return None


def _tag(n):
    return n.tag.split('}')[-1] if isinstance(n.tag, str) else ''


def _leaves_under(node):
    return [int(d.get('data-pid')) for d in node.iter() if isinstance(d.tag, str) and d.get('data-pid') is not None]


def _classes(n):
    out = set()
    for x in [n] + [a for a in n.iterancestors() if _tag(a) == 'g']:
        out |= set((x.get('class') or '').split())
    return out


def groups_and_styles(an, text):
    """<g> and shared-class member sets (>= 2 visible non-bg elements).
    -> (groups, styles, root, nodes), member sets as frozensets of element indices.
    """
    root = tree_with_ids(text)
    if root is None:
        return [], [], None, {}
    nodes = {int(n.get('data-pid')): n for n in root.iter()
             if isinstance(n.tag, str) and n.get('data-pid') is not None}
    vis = {k for k, e in enumerate(an['elems']) if not e['bg'] and e['n_vis'] > 0}
    groups = set()
    for gn in root.iter():
        if _tag(gn) != 'g' or any(_tag(a) in SKIP_TAGS for a in gn.iterancestors()):
            continue
        mem = frozenset(k for k in _leaves_under(gn) if k in vis)
        if 2 <= len(mem) < 0.8 * max(len(vis), 1):
            groups.add(mem)
    by_cls = {}
    for k in vis:
        if k in nodes:
            for t in _classes(nodes[k]):
                by_cls.setdefault(t, set()).add(k)
    styles = {frozenset(v) for v in by_cls.values() if 2 <= len(v) < 0.8 * max(len(vis), 1)}
    return list(groups), list(styles), root, nodes


def relation_f1(pred_an, pred_text, gt_groups, gt_styles, gt2pred):
    """F1 over grouping and style sharing. A GT set is recovered when its matched outputs form
    exactly that set in the output's own structure.
    """
    pg, ps, _root, _n = groups_and_styles(pred_an, pred_text)
    out = {}
    for name, gt_sets, pred_sets in (('group', gt_groups, pg), ('style', gt_styles, ps)):
        if not gt_sets and not pred_sets:
            out[name] = None
            continue
        want = set()
        for m in gt_sets:
            if all(k in gt2pred for k in m):
                want.add(frozenset(gt2pred[k] for k in m))
        have = set(pred_sets)
        n = len(want & have)
        out[name] = 2 * n / (len(gt_sets) + len(pred_sets)) if (len(gt_sets) + len(pred_sets)) else None
    vals = [v for v in out.values() if v is not None]
    out['mean'] = float(np.mean(vals)) if vals else None
    return out


def edge_f1(a, b):
    from skimage.feature import canny
    ea = canny(a.mean(-1) / 255.0, sigma=1.2); eb = canny(b.mean(-1) / 255.0, sigma=1.2)
    if not ea.any() or not eb.any():
        return 0.0
    da, db = binary_dilation(ea, iterations=2), binary_dilation(eb, iterations=2)
    p = (ea & db).sum() / max(ea.sum(), 1); r = (eb & da).sum() / max(eb.sum(), 1)
    return float(2 * p * r / (p + r)) if (p + r) else 0.0


class _Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise _Timeout()


def score_worker(args):
    """Pool entry with a 30 s timeout."""
    import signal
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(30)
    try:
        return _score_worker(args)
    except _Timeout:
        raw = args[0]
        return {'ok': False, 'why': 'timeout', 'elems': [], 'vb_mismatch': False, 'nchar': len(raw)}
    finally:
        signal.alarm(0)


def _score_worker(args):
    """(raw_bytes, gt_analysis, target_rgb, w, h, vb_wh) -> analysis dict, id map included."""
    raw, gt, tgt, w, h, vb_wh = args[:6]
    gt_rel = args[6] if len(args) > 6 else None
    a = analyse(raw, w, h, vb_wh)
    if not a['ok']:
        return a
    n, npred, ngt, f1 = match(a, gt)
    if gt_rel is not None:
        a['rel'] = relation_f1(a, raw.decode('utf-8', 'replace') if isinstance(raw, bytes) else raw,
                               gt_rel[0], gt_rel[1], a.get('gt2pred', {}))
    ink = (a['render'].mean(-1) < 250) | (tgt.mean(-1) < 250)
    a.update(n_match=n, n_pred=npred, n_gt=ngt, f1=f1,
             pix=float(np.abs(a['render'].astype(float) - tgt).mean(-1)[ink].mean() / 255.0) if ink.any() else 0.0,
             edge=edge_f1(a['render'], tgt))
    return a


# ---- scoring size
RS = 512


def parse_viewbox(root):
    """Root viewBox (x, y, w, h), falling back to width / height, else None."""
    vb = root.get('viewBox') or root.get('viewbox')
    if vb:
        try:
            vals = [float(x) for x in vb.replace(',', ' ').split()]
            if len(vals) == 4:
                return tuple(vals)
        except Exception:
            pass
    w, h = root.get('width'), root.get('height')
    if w and h:
        try:
            return (0.0, 0.0, float(re.sub(r'[a-z%]+', '', w)), float(re.sub(r'[a-z%]+', '', h)))
        except Exception:
            pass
    return None


def load_figure(svg_text):
    try:
        root = etree.fromstring(svg_text.encode('utf-8'), etree.XMLParser(huge_tree=True))
    except Exception:
        return None, None
    if not isinstance(root.tag, str) or root.tag.split('}')[-1] != 'svg':
        return None, None
    return root, parse_viewbox(root)


def target_size(vb):
    """Scoring raster (w, h): long side RS, short side >= 64."""
    w = RS if vb[2] >= vb[3] else max(64, round(RS * vb[2] / vb[3]))
    h = RS if vb[2] < vb[3] else max(64, round(RS * vb[3] / vb[2]))
    return w, h
