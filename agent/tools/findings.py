"""The findings report: verified per-element edits and remaining problems of the current program.

tier2() builds the items and format_tier2() writes the text the agent reads. A candidate edit counts as verified
only if Tool.verify accepts it (see attrib.py)."""
import re
import json
import time
import difflib
import collections
import numpy as np
from . import common as C
from . import attrib as A
from . import svgdoc as SDoc


def _mass(tool, st, bb_px, pad=2):
    x0, y0, x1, y1 = tool.window(bb_px, pad)
    return float(st.E[y0:y1 + 1, x0:x1 + 1].sum())


def _iou_bb(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]) + 1); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]) + 1)
    inter = ix * iy
    ar = (a[2] - a[0] + 1) * (a[3] - a[1] + 1) + (b[2] - b[0] + 1) * (b[3] - b[1] + 1) - inter
    return inter / max(ar, 1)


def edit_pairs(old, new):
    """Exact {old, new} replacements turning old into new, each old unique in the text."""
    a, b = old.splitlines(keepends=True), new.splitlines(keepends=True)
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    out = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == 'equal':
            continue
        lo = i1
        while True:
            o = ''.join(a[lo:i2]); n_ = ''.join(a[lo:i1]) + ''.join(b[j1:j2])
            if o and old.count(o) == 1:
                break
            if lo == 0:
                return None
            lo -= 1
        out.append({'old': o.rstrip('\n'), 'new': n_.rstrip('\n')})
    return out


def tier2(tool, st, timeout_s=150):
    """Per-element findings on state st. Each item has 'impact', the pixel-error mass in its box."""
    t0 = time.time()
    doc = st.doc
    u = 1.0 / tool.sc
    U = lambda bb: [round(bb[0] * u), round(bb[1] * u), round((bb[2] + 1) * u), round((bb[3] + 1) * u)]
    corr = tool.correspond(st)
    cands = tool.shared_variants(st, tool.candidates(st, corr))
    items = []
    seen_k = set()
    adds = []
    for c in cands:
        if time.time() - t0 > timeout_s:
            break
        a = tool.attempt(st, c)
        if a is None:
            continue
        ok, rec, st1, new, tset, info, c = a
        why = rec.get('why')
        if not ok and why in ('no improvement', 'index', 'empty footprint', 'element count changed', 'render failed', None):
            continue
        k = c.get('k')
        summ = tool.summary_line(st, c, new, info)
        pairs = edit_pairs(st.text, new)
        diff = SDoc.unified_diff(st.text, new, ctx=0)
        diff = '\n'.join(l for l in diff.splitlines() if l.startswith(('+', '-')) and not l.startswith(('+++', '---')))[:600]
        if c['op'] == 'add':
            bb = c['bbox']
            el = c['el']
            it = {'type': 'missing graphic', 'op': 'add', 'bbox': U(bb), 'impact': _mass(tool, st, bb), 'fitted': el, 'pairs': pairs,
                  'kind': c.get('kind'), 'status': 'verified' if ok else 'needs agent'}
            col = re.search(r'(?:fill|stroke)="(#[0-9a-fA-F]{6})"', el)
            it['colour'] = col.group(1) if col else None
            small = (bb[2] - bb[0] + 1) * (bb[3] - bb[1] + 1) < 600
            x0, y0, x1, y1 = it['bbox']
            if ok:
                it['d_lpips'] = rec.get('d_lpips'); it['diff'] = diff
                it['instruction'] = ('the input has a %s shape at x %d-%d, y %d-%d that no code draws; this fitted element reproduces it '
                                     '(verified): %s%s' % (it['colour'], x0, x1, y0, y1, el,
                                                          ' -- if it is an arrow head, rather give the connector that ends there a marker-end' if small else ''))
            else:
                it['instruction'] = ('the input has a %s shape at x %d-%d, y %d-%d that no code draws; a fitted %s for it would be %s '
                                     '(not verified: %s)%s' % (it['colour'], x0, x1, y0, y1, c.get('kind', 'element'), el[:160],
                                                              'it overlaps a connector end' if why == 'attachment' else why,
                                                              ' -- if it is an arrow head, rather give the connector a marker-end' if small else ''))
            adds.append(it); items.append(it)
            continue
        it = {'type': {'geom': 'position/size', 'prop': c.get('issue', 'colour'), 'delete': 'spurious'}[c['op']], 'op': c['op']}
        if k is not None:
            it.update(element='e%d' % k, line=doc.line(k), tag=st.an['elems'][k]['tag'], snippet=doc.snippet(k, 120))
            seen_k.add(k)
            if st.bbox.get(k):
                it['impact'] = _mass(tool, st, st.bbox[k]); it['bbox'] = U(st.bbox[k])
        it['edit'] = summ; it['diff'] = diff; it['pairs'] = pairs
        if ok:
            it['status'] = 'verified'
            it['d_lpips'] = rec.get('d_lpips'); it['d_l1'] = rec.get('d_l1')
            it['instruction'] = 'set %s' % summ if c['op'] != 'delete' else summ
        elif why == 'attachment':
            dlp = (st1.lp - st.lp) if st1 is not None else None
            if dlp is None or dlp > -2e-4:
                continue
            it['status'] = 'pixel-verified, check attachment'
            it['d_lpips'] = round(dlp, 4)
            br = rec.get('broken_attachments', [])
            it['side_effects'] = ['connector line %d (%s end) may detach from line %d' % (b['connector_line'], 'start' if b['end'] == 0 else 'end', b['element_line']) for b in br]
            others = sorted({b['connector_line'] for b in br if b['connector'] != k})
            own = sorted({b['element_line'] for b in br if b['connector'] == k})
            caut = []
            if own:
                caut.append('its end(s) may no longer touch line(s) %s' % ','.join(map(str, own)))
            if others:
                caut.append('connector line(s) %s touching it may need their end points moved by the same amount' % ','.join(map(str, others)))
            if c['op'] == 'delete':
                it['instruction'] = ('%s draws where the input shows background: delete it or move it to where the input has it (caution: %s)' % (
                    self_desc(st, k), '; '.join(caut)))
            else:
                it['instruction'] = 'set %s (caution: %s)' % (summ, '; '.join(caut))
        elif why == 'side effects':
            it['status'] = 'rejected: side effects'
            it['pairs'] = None
            se = rec.get('side_effects', [])
            it['side_effects'] = ['changes line %d (%d px)' % (s_['line'], s_['changed_px']) for s_ in se[:5]]
            it['instruction'] = ('the input suggests %s, but at that site it also changes lines %s -- '
                                 'make the change on this element only (e.g. an inline style)' % (summ, ','.join(str(s_['line']) for s_ in se[:5])))
        else:
            it['status'] = 'rejected: %s' % why
            it['instruction'] = 'the input suggests %s, but the verifier rejected it (%s)' % (summ, why)
        items.append(it)
    # missing ink that no code explains
    for f in tool.final_findings(st, corr):
        x0, y0, x1, y1 = f['bbox_units']
        bbu = [round(x0), round(y0), round(x1), round(y1)]
        bbp = [int(v * tool.sc) for v in (x0, y0, x1 - 1, y1 - 1)]
        it = {'type': f['issue'], 'bbox': bbu, 'colour': f['colour'], 'status': 'needs agent', 'impact': _mass(tool, st, bbp)}
        if f['issue'] == 'missing text':
            fs = f['font_size_est_units']
            it['font_size_est'] = fs
            it['instruction'] = ('add a <text> covering x %d-%d, y %d-%d (fill %s, font-size ~%.0f, baseline y ~%d); '
                                 'read the words from input.png at that box' % (x0, x1, y0, y1, f['colour'], fs, round(y1 - 0.2 * (y1 - y0))))
        else:
            if any(_iou_bb(bbu, a_['bbox']) > 0.5 for a_ in adds):
                continue
            hint = _near_same_colour(tool, st, corr, f)
            it['area_px'] = f['area_px']
            it['instruction'] = ('the input has a %s shape at x %d-%d, y %d-%d (%d px) that no code draws; %s' % (
                f['colour'], x0, x1, y0, y1, f['area_px'], hint or 'look at input.png there and draw it with a native element (<rect>/<line>/<polyline>/<polygon>/<ellipse>; marker-end for arrow heads)'))
            if hint:
                it['maybe_misplaced'] = hint
        items.append(it)
    for k in corr['spurious']:
        if k in seen_k:
            continue
        bb = st.bbox.get(k)
        if not bb:
            continue
        items.append({'type': 'spurious', 'element': 'e%d' % k, 'line': doc.line(k), 'tag': st.an['elems'][k]['tag'], 'status': 'needs agent',
                      'snippet': doc.snippet(k, 120), 'bbox': U(bb), 'impact': _mass(tool, st, bb),
                      'instruction': 'line %d <%s> draws at x %d-%d, y %d-%d where the input shows almost nothing matching; check input.png there: '
                                     'delete it, or move it to where the input has this shape' % ((doc.line(k), st.an['elems'][k]['tag']) + tuple(U(bb)[i] for i in (0, 2, 1, 3)))})
    for ks in corr['fragments']:
        lines = [doc.line(k) for k in ks]
        items.append({'type': 'fragments', 'elements': ['e%d' % k for k in ks], 'lines': lines, 'status': 'needs agent', 'impact': 0.0,
                      'instruction': 'lines %s all draw inside ONE shape of the input; consider replacing them by one element' % ','.join(map(str, lines))})
    # matched elements whose shape fits poorly
    regs = tool.seg['regions']
    for k, r in corr['pairs'].items():
        if k in seen_k or k not in st.vis:
            continue
        g = corr['geo'].get(k, 1.0)
        bb = st.bbox.get(k)
        if bb is None or g >= 0.55:
            continue
        x0, y0, x1, y1 = tool.window(bb, 2)
        le = float(st.E[y0:y1 + 1, x0:x1 + 1].mean())
        if le < 0.04:
            continue
        rb = regs[r]['bbox']
        if rb[2] < bb[0] or rb[0] > bb[2] or rb[3] < bb[1] or rb[1] > bb[3]:
            continue
        a_, b_ = U(bb), U(rb)
        items.append({'type': 'shape', 'element': 'e%d' % k, 'line': doc.line(k), 'tag': st.an['elems'][k]['tag'], 'status': 'needs agent',
                      'snippet': doc.snippet(k, 120), 'overlap': round(g, 2), 'bbox': a_, 'impact': _mass(tool, st, bb),
                      'instruction': 'line %d <%s> covers x %d-%d, y %d-%d but the input shape it corresponds to covers x %d-%d, y %d-%d '
                                     '(overlap %.2f); its outline differs, not just its position -- redraw its geometry from input.png' % (
                                         doc.line(k), st.an['elems'][k]['tag'], a_[0], a_[2], a_[1], a_[3], b_[0], b_[2], b_[1], b_[3], g)})
    mc = merge_candidates(tool, st)
    cov = {'e%d' % j for m in mc for j in m['covers']}
    items = [it for it in items if it.get('element') not in cov] + mc + text_size_findings(tool, st)

    def keep(it):
        k = int(it['element'][1:]) if isinstance(it.get('element'), str) and it['element'][1:].isdigit() else None
        if it['type'] == 'shape' and it.get('tag') == 'text':
            return False
        if it.get('status') == 'verified' and it.get('d_lpips') is not None and it['d_lpips'] > -1e-4:
            return False
        if it['type'] == 'spurious' and k is not None and k < len(st.an['elems']) and outline_only(st, k):
            return False
        return True
    items = [it for it in items if keep(it)]
    items = missing_to_move(tool, st, items)
    for it in items:                     # ready edits only for verified items
        if it.get('status') != 'verified':
            it['pairs'] = None
    for it in items:
        it['impact'] = round(float(it.get('impact') or 0.0), 1)
    return items


def order_items(items):
    """Verified findings with a ready edit first, then by pixel-error mass."""
    return sorted(items, key=lambda it: (0 if (it.get('status') == 'verified' and it.get('pairs')) else 1, -it.get('impact', 0)))


def merge_candidates(tool, st):
    """A rect plus adjacent same-color pieces that form one solid rectangle in the input."""
    doc = st.doc; u = 1.0 / tool.sc
    out = []
    els = st.an['elems']
    col = {}
    for k in st.vis:
        c = C.parse_colour(doc.value(k, 'fill')) if els[k]['tag'] in ('rect', 'polygon', 'path', 'ellipse', 'circle') else None
        if els[k]['tag'] in ('line', 'polyline'):
            c = C.parse_colour(doc.value(k, 'stroke'))
        col[k] = c
    for k in st.vis:
        if els[k]['tag'] != 'rect' or col.get(k) is None or k not in st.bbox:
            continue
        b0 = st.bbox[k]
        grp = []
        for j in st.vis:
            if j == k or col.get(j) is None or j not in st.bbox:
                continue
            if float(C.delta_e(np.array(col[j], float)[None], np.array(col[k], float)[None])[0]) > 6:
                continue
            b = st.bbox[j]
            gx = max(0, max(b[0], b0[0]) - min(b[2], b0[2])); gy = max(0, max(b[1], b0[1]) - min(b[3], b0[3]))
            if gx <= 2 and gy <= 2 and not (b[0] >= b0[0] and b[2] <= b0[2] and b[1] >= b0[1] and b[3] <= b0[3]):
                grp.append(j)
        if not grp:
            continue
        ub = [min([b0[0]] + [st.bbox[j][0] for j in grp]), min([b0[1]] + [st.bbox[j][1] for j in grp]),
              max([b0[2]] + [st.bbox[j][2] for j in grp]), max([b0[3]] + [st.bbox[j][3] for j in grp])]
        x0, y0, x1, y1 = ub
        sl = (slice(y0, y1 + 1), slice(x0, x1 + 1))
        top = st.ids[sl]
        mine = np.isin(top, [k] + grp) | (top < 0) | np.array([[els[t]['bg'] if t >= 0 else True for t in row] for row in top])
        if mine.sum() < 50:
            continue
        de = C.delta_e(tool.T[sl].reshape(-1, 3).astype(float), np.array(col[k], float)[None]).reshape(top.shape)
        frac = float((de[mine] < 10).mean())
        if frac < 0.93:
            continue
        # box from the input pixels of this color
        wx0, wy0, wx1, wy1 = tool.window(ub, 4)
        dw = C.delta_e(tool.T[wy0:wy1 + 1, wx0:wx1 + 1].reshape(-1, 3).astype(float), np.array(col[k], float)[None]).reshape(wy1 - wy0 + 1, wx1 - wx0 + 1) < 10
        rows_ = np.nonzero(dw.mean(1) > 0.5)[0]; cols_ = np.nonzero(dw.mean(0) > 0.5)[0]
        if len(rows_) and len(cols_):
            x0, x1, y0, y1 = wx0 + cols_.min(), wx0 + cols_.max(), wy0 + rows_.min(), wy0 + rows_.max()
        i = doc.leaf_node[k]
        at = doc.nodes[i]['at']
        if any(a_ in at for a_ in ('transform',)):
            continue
        ed = [doc.attr_edit(i, 'x', SDoc.fnum(x0 * u)), doc.attr_edit(i, 'y', SDoc.fnum(y0 * u)),
              doc.attr_edit(i, 'width', SDoc.fnum((x1 + 1 - x0) * u)), doc.attr_edit(i, 'height', SDoc.fnum((y1 + 1 - y0) * u))]
        ed += [doc.remove_leaf(j) for j in grp]
        try:
            new = doc.apply(ed)
        except Exception:
            continue
        st1 = A.State(tool, new)
        if not st1.ok:
            continue
        dl = st1.lp - st.lp
        out.append({'type': 'merge pieces', 'element': 'e%d' % k, 'line': doc.line(k), 'tag': 'rect', 'status': 'verified' if dl <= 1e-5 and st1.l1 <= st.l1 else 'needs agent',
                    'impact': float(st.E[sl].sum()), 'd_lpips': round(dl, 4), 'pairs': edit_pairs(st.text, new), 'bbox': [round(v) for v in (x0 * u, y0 * u, (x1 + 1) * u, (y1 + 1) * u)],
                    'instruction': 'line %d <rect> and the same-colour piece(s) at line(s) %s together form ONE solid %s rectangle in the input '
                                   '(x %d-%d, y %d-%d): resize the rect to x=%s y=%s width=%s height=%s and delete line(s) %s' % (
                                       doc.line(k), ','.join(str(doc.line(j)) for j in grp), C.hexc(col[k]), x0 * u, (x1 + 1) * u, y0 * u, (y1 + 1) * u,
                                       SDoc.fnum(x0 * u), SDoc.fnum(y0 * u), SDoc.fnum((x1 + 1 - x0) * u), SDoc.fnum((y1 + 1 - y0) * u),
                                       ','.join(str(doc.line(j)) for j in grp)), 'covers': grp})
    return out


def text_extent(tool, st, k):
    """Returns (input ink box, rendered box) in px for text element k, or None."""
    bb = st.bbox.get(k)
    if bb is None:
        return None
    regs = tool.seg['regions']; lab = tool.seg['lab']
    x0, y0, x1, y1 = tool.window(bb, 4)
    ids = [int(v) for v in np.unique(lab[y0:y1 + 1, x0:x1 + 1]) if v >= 0 and regs[int(v)]['cls'] == 'text']
    if not ids:
        return None
    bs = [regs[r]['bbox'] for r in ids]
    ib = (min(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), max(b[3] for b in bs))
    return ib, bb


def text_size_findings(tool, st):
    """Font-size findings, grouped by the code site that sets font-size."""
    doc = st.doc
    els = st.an['elems']
    per = {}
    for k in st.vis:
        if els[k]['tag'] != 'text':
            continue
        te = text_extent(tool, st, k)
        if not te:
            continue
        ib, rb = te
        wi, wr = ib[2] - ib[0] + 1, rb[2] - rb[0] + 1
        hi, hr = ib[3] - ib[1] + 1, rb[3] - rb[1] + 1
        if wr < 12 or hi > 1.6 * hr or hr > 1.6 * hi:
            continue
        r = wi / wr
        i = doc.leaf_node[k]
        site = doc.resolve(i, 'font-size')
        if site['kind'] == 'default':
            continue
        per.setdefault((site['kind'], site['span']), (site, []))[1].append((k, r))
    out = []
    for key, (site, ks) in per.items():
        rs = [r for _k, r in ks]
        if len(ks) < 2 or max(rs) - min(rs) > 0.08 or abs(np.median(rs) - 1) < 0.05:
            for k, r in ks:
                if abs(r - 1) < 0.08 or not (0.6 <= r <= 1.6):
                    continue
                m = SDoc.NUM.match(site['value'] or '')
                if not m:
                    continue
                old = float(m.group(1)); newv = round(old * r * 2) / 2
                unit = 'px' if 'px' in site['value'] else ''
                e, _s = doc.set_prop_winning(k, 'font-size', SDoc.fnum(newv) + unit)
                new = doc.apply([e])
                st1 = A.State(tool, new)
                if not st1.ok:
                    continue
                dl = st1.lp - st.lp
                if dl > -2e-4:
                    continue
                i = doc.leaf_node[k]
                trap = ('font-size' in doc.nodes[i]['at'] and site['kind'] == 'rule')
                out.append({'type': 'text size', 'element': 'e%d' % k, 'line': doc.line(k), 'status': 'verified' if dl <= 1e-5 and st1.l1 <= st.l1 else 'needs agent',
                            'd_lpips': round(dl, 4), 'impact': _mass(tool, st, st.bbox[k]), 'pairs': edit_pairs(st.text, new),
                            'instruction': 'line %d <text> is %.2fx %s in the input than in the render; its font-size %s comes from %s%s -- set font-size ~%s%s on this element%s' % (
                                doc.line(k), r, 'wider' if r > 1 else 'narrower', site['value'],
                                'CSS rule "%s" (line %d)' % (site['rule']['sel'], doc.line_of(site['span'][0])) if site['kind'] == 'rule' else site['kind'],
                                ' (its own font-size attribute %s is overridden by that rule)' % doc.nodes[i]['at']['font-size'][0] if trap else '',
                                SDoc.fnum(newv), unit, ' (inline style, so it wins over the rule)' if site['kind'] == 'rule' else '')})
            continue
        m = SDoc.NUM.match(site['value'] or '')
        if not m:
            continue
        if not (0.6 <= float(np.median(rs)) <= 1.6):
            continue
        old = float(m.group(1)); newv = round(old * float(np.median(rs)) * 2) / 2
        unit = 'px' if 'px' in site['value'] else ''
        new = doc.apply([(site['span'][0], site['span'][1], (SDoc.fnum(newv) + unit).encode())])
        st1 = A.State(tool, new)
        if not st1.ok:
            continue
        dl = st1.lp - st.lp
        if dl > -2e-4:
            continue
        where = 'CSS rule "%s"' % site['rule']['sel'] if site['kind'] == 'rule' else site['kind']
        ln = doc.line_of(site['span'][0])
        out.append({'type': 'text size', 'line': ln, 'status': 'verified' if dl <= 1e-5 and st1.l1 <= st.l1 else 'needs agent', 'd_lpips': round(dl, 4),
                    'impact': float(sum(_mass(tool, st, st.bbox[k]) for k, _r in ks)), 'pairs': edit_pairs(st.text, new),
                    'instruction': '%d texts (lines %s) are all ~%.2fx wider in the input than in the render, and their font-size comes from ONE site: '
                                   '%s at line %d -- set font-size %s -> %s there (one edit fixes all of them)' % (
                                       len(ks), ','.join(str(doc.line(k)) for k, _r in ks), float(np.median(rs)), where, ln, site['value'], SDoc.fnum(newv) + unit)})
    return out


def outline_only(st, k):
    """Unfilled or dashed outlines are never reported as spurious."""
    doc = st.doc
    f = (doc.value(k, 'fill') or '').strip().lower()
    da = (doc.value(k, 'stroke-dasharray') or 'none').strip().lower()
    return f in ('none', 'transparent') or da not in ('none', '', '0')


def missing_to_move(tool, st, items):
    """Turn missing ink next to a same-color element into a move / resize finding for that element."""
    doc = st.doc; u = 1.0 / tool.sc
    have_geom = {it.get('element') for it in items if it.get('op') == 'geom' and it.get('status') == 'verified'}
    out, done_k = [], set()
    for it in items:
        if it['type'] != 'missing graphic':
            out.append(it); continue
        bb = it.get('bbox') or [0, 0, 0, 0]
        col = C.parse_colour(it.get('colour') or '')
        x0, y0, x1, y1 = bb
        best = None
        if col is not None:
            for k in st.vis:
                b = st.bbox.get(k)
                if b is None or st.an['elems'][k]['bg']:
                    continue
                cs = [C.parse_colour(doc.value(k, p_)) for p_ in ('stroke', 'fill')]
                cs = [c for c in cs if c is not None]
                if not cs or min(float(C.delta_e(np.array(c, float)[None], np.array(col, float)[None])[0]) for c in cs) > 12:
                    continue
                bx = [v * u for v in b]
                gx = max(0, max(bx[0], x0) - min(bx[2], x1)); gy = max(0, max(bx[1], y0) - min(bx[3], y1))
                if gx > 3 * tool.R * u or gy > 3 * tool.R * u:
                    continue
                d = gx + gy
                if best is None or d < best[0]:
                    best = (d, k)
        base = 'the input has a %s shape at x %d-%d, y %d-%d that no code draws' % (it.get('colour'), x0, x1, y0, y1)
        if best is None:
            out.append(dict(it, pairs=None, status='needs agent', op='note', fitted=None, d_lpips=None,
                            instruction=base + '; look at input.png there and draw it with a native element (<rect>/<line>/<polyline>/<polygon>/<ellipse>; marker-end for arrow heads)'))
            continue
        k = best[1]
        ek = 'e%d' % k
        if ek in have_geom or k in done_k:
            continue
        done_k.add(k)
        new_it = {'type': 'position/size (missing ink)', 'element': ek, 'line': doc.line(k), 'tag': st.an['elems'][k]['tag'], 'op': 'geom',
                  'status': 'needs agent', 'impact': it.get('impact', 0), 'bbox': bb, 'from_missing': True, 'pairs': None}
        fit = tool.fit_geometry(st, k)
        ok = False
        if fit is not None and fit['err1'] < fit['err0'] - 2e-4:
            dx, dy, sx, sy = fit['dx'], fit['dy'], fit['sx'], fit['sy']
            c = {'k': k, 'op': 'geom', 'args': (sx if abs(sx - 1) >= .01 else 1.0, sy if abs(sy - 1) >= .01 else 1.0, round(dx * u), round(dy * u), fit['cx'] * u, fit['cy'] * u),
                 'issue': 'position/size'}
            a = tool.attempt(st, c)
            if a is not None:
                ok, rec, st1, new, tset, info, c = a
                summ = tool.summary_line(st, c, new, info)
                if ok:
                    new_it.update(status='verified', d_lpips=rec.get('d_lpips'), pairs=edit_pairs(st.text, new),
                                  instruction=base + '; line %d <%s> of the same colour lies next to it -- it is this shape drawn in the wrong place/size: set %s' % (
                                      doc.line(k), st.an['elems'][k]['tag'], summ))
                else:
                    new_it['instruction'] = base + '; line %d <%s> of the same colour lies next to it -- probably this shape in the wrong place/size; the best fit (%s) did not verify (%s): fix its coordinates from input.png rather than adding an element' % (
                        doc.line(k), st.an['elems'][k]['tag'], summ, rec.get('why'))
        if 'instruction' not in new_it:
            new_it['instruction'] = base + '; line %d <%s> of the same colour lies next to it -- if it is this shape drawn in the wrong place, fix its coordinates from input.png rather than adding an element' % (
                doc.line(k), st.an['elems'][k]['tag'])
        out.append(new_it)
    return out


def self_desc(st, k):
    return 'line %d <%s>' % (st.doc.line(k), st.an['elems'][k]['tag'])


def _near_same_colour(tool, st, corr, f):
    x0, y0, x1, y1 = f['bbox_units']
    col = C.parse_colour(f['colour'])
    if col is None:
        return None
    best = None
    R = 3 * tool.R
    for k in st.vis:
        bb = st.bbox.get(k)
        if bb is None:
            continue
        cs = [C.parse_colour(st.doc.value(k, p)) for p in ('stroke', 'fill')]
        cs = [c for c in cs if c is not None]
        if not cs or min(float(C.delta_e(np.array(c)[None], np.array(col)[None])[0]) for c in cs) > 12:
            continue
        bx = [v / tool.sc for v in bb]
        gapx = max(0, max(bx[0], x0) - min(bx[2], x1)); gapy = max(0, max(bx[1], y0) - min(bx[3], y1))
        if gapx > R or gapy > R:
            continue
        loose = k in corr['spurious'] or corr['geo'].get(k, 1.0) < 0.6 or k not in corr['pairs']
        if not loose:
            continue
        d = gapx + gapy
        if best is None or d < best[0]:
            best = (d, k)
    if best is None:
        return None
    k = best[1]
    return ('line %d <%s> has the same colour, lies next to it and is itself poorly matched -- it is probably this shape drawn in '
            'the wrong place: fix its coordinates rather than adding a new element' % (st.doc.line(k), st.an['elems'][k]['tag']))


def format_tier2(items, st, max_items=12):
    if not items:
        return 'no findings: the tool sees no element-level problem it can localise in the current program'
    items = order_items(items)
    max_items = min(max_items, 8)
    L = ['%d findings on the current program, %s (numbers are measured from input.png: estimates, check the image):' % (
        len(items), 'verified ready edits first, then largest pixel error')]
    for i, it in enumerate(items[:max_items]):
        tag = '[%s%s]' % (it['type'], '' if it.get('status') in (None, 'needs agent') else ', ' + it['status'])
        s = '%d. %s %s' % (i + 1, tag, it['instruction'])
        if it.get('d_lpips') is not None and it.get('op') != 'add':
            st_ = it.get('status')
            s += ' (%s dLPIPS %+.4f)' % ('verified' if st_ == 'verified' else ('pixel-verified' if 'pixel-verified' in (st_ or '') else 'measured, NOT verified:'), it['d_lpips'])
        if it.get('pairs'):
            s += '\n   ready edit (exact old -> new replacements; apply them with Edit if you agree): %s' % json.dumps(it['pairs'])[:500]
        elif it.get('diff') and it.get('op') != 'add' and (it.get('status') == 'verified' or '...' in it.get('edit', '')):
            s += '\n   diff:\n   ' + it['diff'].replace('\n', '\n   ')
        L.append(s)
    if len(items) > max_items:
        rest = collections.Counter(it['type'] for it in items[max_items:])
        L.append('(+%d smaller: %s; call findings again after fixing these)' % (len(items) - max_items, ', '.join('%d %s' % (v, k) for k, v in rest.most_common())))
    return '\n'.join(L)
