"""SVG dependency graph (Sec. 3.3).

Matching CSS rules, url(#id) / href references and enclosing <g>, <a>, <switch> tags receive the credit
of the elements they affect. dependency_spans(b, elems) -> [(start_byte, end_byte, [element indices])].
"""
import re
from .svg import TAG, COMMENT, svg_segment

ID = re.compile(rb'\bid\s*=\s*["\']([^"\']+)["\']')
CLASS = re.compile(rb'\bclass\s*=\s*["\']([^"\']*)["\']')
URL = re.compile(rb'url\(\s*["\']?#([^)\s"\']+)')
HREF = re.compile(rb'href\s*=\s*["\']#([^"\']+)["\']')
RULE = re.compile(rb'([^{}]+)\{([^{}]*)\}')
CONTAINERS = {b'g', b'a', b'switch'}


def _nodes(b, lo, hi):
    masked = bytearray(b[:hi])
    for m in COMMENT.finditer(b, lo, hi):
        masked[m.start():m.end()] = b' ' * (m.end() - m.start())
    masked = bytes(masked)
    nodes, stack = [], []
    for m in TAG.finditer(masked, lo, hi):
        closing, name, attrs, selfc = m.group(1), m.group(2).split(b':')[-1], m.group(3), m.group(4)
        if closing:
            while stack:
                i = stack.pop()
                if nodes[i]['name'] == name:
                    nodes[i]['end'] = m.end()
                    break
            continue
        nodes.append({'start': m.start(), 'tag_end': m.end(), 'end': m.end() if selfc else hi, 'name': name,
                      'attrs': attrs, 'parent': stack[-1] if stack else None})
        if not selfc:
            stack.append(len(nodes) - 1)
    return nodes


def _compound(sel):
    """Last compound selector -> (tag or None, classes, id or None)."""
    last = re.split(rb'[\s>+~]+', sel.strip())[-1] if sel.strip() else b''
    last = re.sub(rb':[\w-]+(\([^)]*\))?', b'', last)          # drop pseudo-classes
    tag = re.match(rb'^([A-Za-z*][\w-]*)', last)
    return (tag.group(1) if tag and tag.group(1) != b'*' else None,
            set(re.findall(rb'\.([\w-]+)', last)), (re.findall(rb'#([\w-]+)', last) or [None])[0])


def dependency_spans(b, elems):
    if isinstance(b, str):
        b = b.encode('utf-8')
    seg = svg_segment(b)
    if seg is None or not elems:
        return []
    lo, hi = seg
    nodes = _nodes(b, lo, hi)
    by_start = {n['start']: i for i, n in enumerate(nodes)}
    ids = {}
    for i, n in enumerate(nodes):
        m = ID.search(n['attrs'])
        if m:
            ids.setdefault(m.group(1), i)
    rules = []                                                    # (start, end, compounds, declarations)
    for n in nodes:
        if n['name'] != b'style' or n['end'] <= n['tag_end']:
            continue
        body_lo, body_hi = n['tag_end'], n['end']
        body = b[body_lo:body_hi]
        for m in RULE.finditer(body):
            sel = m.group(1)
            if sel.strip().startswith(b'@') or b'<' in sel:
                continue
            a = body_lo + m.start(1) + (len(sel) - len(sel.lstrip()))
            rules.append((a, body_lo + m.end(), [_compound(s) for s in sel.split(b',') if s.strip()], m.group(2)))
    deps = {}

    def add(span, k):
        deps.setdefault(span, set()).add(k)

    for k, e in enumerate(elems):
        i = by_start.get(e['start'])
        if i is None:
            continue
        n = nodes[i]
        tag = n['name']
        cls = set((CLASS.search(n['attrs']).group(1).split()) if CLASS.search(n['attrs']) else [])
        mid = ID.search(n['attrs'])
        eid = mid.group(1) if mid else None
        ref_text = [b[e['start']:e['end']]]
        for (ra, rb_, comps, decl) in rules:
            if any((t is None or t == tag) and c <= cls and (j is None or j == eid) and (t or c or j) for t, c, j in comps):
                add((ra, rb_), k)
                ref_text.append(decl)
        p = n['parent']
        while p is not None:
            pn = nodes[p]
            if pn['name'] in CONTAINERS:
                add((pn['start'], pn['tag_end']), k)
                ref_text.append(pn['attrs'])
                pc = set((CLASS.search(pn['attrs']).group(1).split()) if CLASS.search(pn['attrs']) else [])
                for (ra, rb_, comps, decl) in rules:      # rules styling the group itself
                    if pc and any(t in (None, b'g', pn['name']) and c and c <= pc for t, c, _j in comps):
                        add((ra, rb_), k)
            p = pn['parent']
        refs = set()
        for t in ref_text:
            refs |= set(URL.findall(t)) | set(HREF.findall(t))
        for r in refs:
            j = ids.get(r)
            if j is not None and nodes[j]['name'] not in (b'svg',):
                add((nodes[j]['start'], nodes[j]['end']), k)
    return sorted((a, z, sorted(ks)) for (a, z), ks in deps.items())
