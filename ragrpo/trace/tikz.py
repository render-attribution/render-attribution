"""TikZ tracing (Sec. 3.3): render, id map and element spans of one LaTeX/TikZ program.

Rendering is tectonic -> PDF -> PyMuPDF raster of page 1, cropped to the ink box. A code unit is one
statement. A color marker is inserted before each statement, and PDF stream order assigns every
drawing and text span to the last marker before it.
"""
import os, re, shutil, subprocess, tempfile
import numpy as np

TECTONIC = os.environ.get('TECTONIC', 'tectonic')
RS = 512
# instruction of the start model (SciTikZer-4B), used for training and evaluation
PROMPT = 'Generate precise, well-structured TikZ/LaTeX code to faithfully recreate the image. The code must be complete and compilable.'
FENCE = re.compile(r'```(?:latex|tex|tikz)?[ \t]*\n?(.*?)(?:```|$)', re.S)
STMT_START = re.compile(r'\\(draw|fill|filldraw|node|path|shade|shadedraw|foreach|coordinate|pic|clip|matrix|graph)\b')


def extract_code(text):
    ms = list(FENCE.finditer(text or ''))
    if ms:
        return ms[-1].group(1), ms[-1].start(1)
    if '\\begin{tikzpicture}' in (text or ''):
        return text, 0
    return None, -1


def no_page_numbers(code):
    """Suppress page numbers, which would stretch the ink crop. Rendering only."""
    if '\\begin{document}' in code:
        return code.replace('\\begin{document}', '\\begin{document}\\pagestyle{empty}\\thispagestyle{empty}', 1)
    return code


LAST_ERR = {'line': None}     # last TeX error line (for failure localisation)


def compile_pdf(code, timeout=40):
    d = tempfile.mkdtemp(prefix='ragrpo_tikz_')
    try:
        open(f'{d}/f.tex', 'w').write(no_page_numbers(code))
        r = subprocess.run([TECTONIC, '-X', 'compile', '--untrusted', '--outdir', d, f'{d}/f.tex'],
                           capture_output=True, timeout=timeout, cwd=d)
        if r.returncode != 0 or not os.path.exists(f'{d}/f.pdf'):
            m = re.search(rb'^l\.(\d+) ', r.stdout + b'\n' + r.stderr, re.M)
            LAST_ERR['line'] = int(m.group(1)) if m else None
            return None, 'compile'
        return open(f'{d}/f.pdf', 'rb').read(), ''
    except subprocess.TimeoutExpired:
        return None, 'timeout'
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _page(pdf):
    import pymupdf
    doc = pymupdf.open(stream=pdf, filetype='pdf')
    return doc, doc[0]


def raster(pdf, dpi=150, crop=None):
    """-> (RGB uint8 cropped to ink, crop box in page points, px per point)"""
    import pymupdf
    doc, pg = _page(pdf)
    s = dpi / 72.0
    pix = pg.get_pixmap(matrix=pymupdf.Matrix(s, s), alpha=False)
    img = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)[..., :3].copy()
    if crop is None:
        ink = (img < 245).any(-1)
        if not ink.any():
            return img, None, s
        ys, xs = np.nonzero(ink)
        m = 4
        x0, y0 = max(xs.min() - m, 0), max(ys.min() - m, 0)
        x1, y1 = min(xs.max() + m + 1, img.shape[1]), min(ys.max() + m + 1, img.shape[0])
        crop = (x0 / s, y0 / s, x1 / s, y1 / s)
    x0, y0, x1, y1 = [int(round(v * s)) for v in crop]
    return img[y0:y1, x0:x1], crop, s


def target_size(h, w):
    return (RS, max(64, round(RS * h / w))) if w >= h else (max(64, round(RS * w / h)), RS)


def _resize(img, size, nearest=False):
    from PIL import Image
    return np.asarray(Image.fromarray(img).resize(size, Image.NEAREST if nearest else Image.BICUBIC))


# ---- statements and markers
def statements(code):
    """-> [(start, end)] char spans of top-level statements inside tikzpicture environments"""
    out = []
    for env in re.finditer(r'\\begin\{tikzpicture\}(\[[^\]]*\])?(.*?)\\end\{tikzpicture\}', code, re.S):
        body_start = env.start(2)
        body = env.group(2)
        i, n = 0, len(body)
        while i < n:
            m = STMT_START.search(body, i)
            if not m:
                break
            j, depth_b, depth_s = m.start(), 0, 0
            is_foreach = m.group(1) == 'foreach'
            k = m.end()
            end = None
            while k < n:
                c = body[k]
                if c == '%':
                    nl = body.find('\n', k); k = n if nl < 0 else nl; continue
                if c == '\\':
                    k += 2; continue
                if c == '{':
                    depth_b += 1
                elif c == '}':
                    depth_b -= 1
                    if is_foreach and depth_b == 0:
                        end = k + 1; break
                elif c == '[':
                    depth_s += 1
                elif c == ']':
                    depth_s = max(0, depth_s - 1)
                elif c == ';' and depth_b == 0 and depth_s == 0:
                    end = k + 1; break
                k += 1
            if end is None:
                break
            out.append((body_start + j, body_start + end))
            i = end
    return out


def marker(k):
    return (f'\\pgfinterruptboundingbox\\fill[fill={{rgb,255:red,1;green,{k // 256};blue,{k % 256}}}] (0,0) circle (0.01pt);'
            f'\\endpgfinterruptboundingbox ')


def with_markers(code, sts):
    out, last = [], 0
    for k, (a, _b) in enumerate(sts):
        out.append(code[last:a]); out.append(marker(k)); last = a
    out.append(code[last:])
    return ''.join(out)


def _bezier(p0, p1, p2, p3, n=12):
    t = np.linspace(0, 1, n)[:, None]
    P = [np.array([p.x, p.y]) for p in (p0, p1, p2, p3)]
    return ((1 - t) ** 3) * P[0] + 3 * ((1 - t) ** 2) * t * P[1] + 3 * (1 - t) * t ** 2 * P[2] + t ** 3 * P[3]


def ownership(pdf_marked, crop, s, shape, n_stmt):
    """-> int32 ids (statement index, -1 none) at the crop's raster size"""
    from PIL import Image, ImageDraw
    doc, pg = _page(pdf_marked)
    H, W = shape
    x0, y0 = crop[0], crop[1]
    events = []
    for dr in pg.get_drawings():
        f = dr.get('fill')
        r = dr.get('rect')
        if f is not None and abs(f[0] - 1 / 255) < 1e-3 and r is not None and r.width < 0.5 and r.height < 0.5:
            k = int(round(f[1] * 255)) * 256 + int(round(f[2] * 255))
            events.append((dr['seqno'], 'm', k)); continue
        events.append((dr['seqno'], 'd', dr))
    try:
        for sp in pg.get_texttrace():
            events.append((sp['seqno'], 't', sp['bbox']))
    except Exception:
        pass
    events.sort(key=lambda e: e[0])
    layer = Image.new('I', (W, H), -1)
    dw = ImageDraw.Draw(layer)
    P = lambda x, y: ((x - x0) * s, (y - y0) * s)
    cur = None
    for _sq, kind, obj in events:
        if kind == 'm':
            cur = obj if obj < n_stmt else None; continue
        if cur is None:
            continue
        if kind == 't':
            a, b, c, d = obj
            dw.rectangle([P(a, b), P(c, d)], fill=cur); continue
        wid = max(1, int(round((obj.get('width') or 1.0) * s)))
        polys = []
        pts = []
        for it in obj['items']:
            if it[0] == 'l':
                seg = [P(it[1].x, it[1].y), P(it[2].x, it[2].y)]
            elif it[0] == 'c':
                seg = [P(x, y) for x, y in _bezier(it[1], it[2], it[3], it[4])]
            elif it[0] == 're':
                rr = it[1]; seg = [P(rr.x0, rr.y0), P(rr.x1, rr.y0), P(rr.x1, rr.y1), P(rr.x0, rr.y1), P(rr.x0, rr.y0)]
            elif it[0] == 'qu':
                q = it[1]; seg = [P(q.ul.x, q.ul.y), P(q.ur.x, q.ur.y), P(q.lr.x, q.lr.y), P(q.ll.x, q.ll.y), P(q.ul.x, q.ul.y)]
            else:
                continue
            if pts and seg and abs(pts[-1][0] - seg[0][0]) + abs(pts[-1][1] - seg[0][1]) > 0.5:
                polys.append(pts); pts = []
            pts = pts + seg if not pts else pts + seg[1:]
        if pts:
            polys.append(pts)
        for poly in polys:
            if len(poly) < 2:
                continue
            if obj.get('fill') is not None and len(poly) >= 3:
                dw.polygon(poly, fill=cur)
            if obj.get('color') is not None:
                dw.line(poly, fill=cur, width=wid)
    return np.array(layer, np.int32)


# ---- analysis
def analyse(text, size=None, want_ids=True):
    """text = model reply or code. size = (w, h) of the target, or None for the own RS size."""
    from scipy.ndimage import distance_transform_edt
    code, off = extract_code(text)
    out = {'ok': False, 'why': '', 'elems': []}
    if code is None:
        out['why'] = 'no_code'; return out
    LAST_ERR['line'] = None
    pdf, why = compile_pdf(code)
    if pdf is None:
        out['why'] = why
        if LAST_ERR['line']:                 # byte offset of the failing line
            ln = LAST_ERR['line']; pre = '\n'.join(code.split('\n')[:ln - 1])
            out['err_byte'] = len(text[:off].encode('utf-8')) + len(pre.encode('utf-8')) + (1 if ln > 1 else 0)
        return out
    img, crop, s = raster(pdf)
    if crop is None:
        out['why'] = 'blank'; return out
    h0, w0 = img.shape[:2]
    if size is None:
        size = target_size(h0, w0)
    render = _resize(img, size)
    out.update(ok=True, render=render, code=code, code_off=off, crop=crop)
    if not want_ids:
        return out
    sts = statements(code)
    ids = np.full((size[1], size[0]), -1, np.int32)
    elems = []
    if sts:
        mp, _w = compile_pdf(with_markers(code, sts))
        if mp is not None:
            raw_ids = ownership(mp, crop, s, (h0, w0), len(sts))
            ids = _resize(raw_ids.astype(np.int32).clip(-1, 60000).astype(np.int32) + 1, size, nearest=True).astype(np.int32) - 1
            ink = (render < 245).any(-1)
            ids[~ink] = -1
            if (ids >= 0).any():                      # antialiased fringes go to the nearest owner within 2 px
                dist, (iy, ix) = distance_transform_edt(ids < 0, return_indices=True)
                grow = ink & (ids < 0) & (dist <= 2)
                ids[grow] = ids[iy[grow], ix[grow]]
    enc = lambda a: len(text[:a].encode('utf-8'))
    cnt = np.bincount(ids[ids >= 0].ravel(), minlength=len(sts)) if sts else []
    for k, (a, b) in enumerate(sts):
        stmt = code[a:b]
        is_text = stmt.lstrip().startswith('\\node') and '{' in stmt and not re.search(r'\\draw|--|circle|rectangle', stmt)
        elems.append({'cls': 'text' if is_text else 'graphic', 'start': enc(off + a), 'end': enc(off + b), 'unit': k,
                      'n_vis': int(cnt[k]) if k < len(cnt) else 0, 'tag': stmt.split('[')[0].split('(')[0].strip()[:12]})
        # statements that paint nothing are not elements
        elems[-1]['bg'] = elems[-1]['n_vis'] == 0
    out.update(ids=ids, elems=elems, units=[(a, b) for a, b in sts],
               unit_spans=[(enc(off + a), enc(off + b)) for a, b in sts], slices=[[k] for k in range(len(sts))])
    return out


def score_worker(args):
    """(text, reference analysis, size) -> analysis plus hard IoU element matching"""
    from . import svg as D
    import signal

    def to(s_, f_):
        raise TimeoutError()
    text, gt, size = args
    signal.signal(signal.SIGALRM, to); signal.alarm(120)
    try:
        a = analyse(text, size)
        if not a['ok']:
            return a
        n, npred, ngt, f1 = D.match(a, gt)
        a.update(n_match=n, n_pred=npred, n_gt=ngt, f1=f1)
        return a
    except TimeoutError:
        return {'ok': False, 'why': 'timeout', 'elems': []}
    finally:
        signal.alarm(0)


def gt_worker(item):
    a = analyse('```latex\n' + item['code'] + '```', (item['w'], item['h']))
    if not a['ok']:
        return None
    return dict(item, gt={'ids': a['ids'], 'elems': a['elems'], 'render': a['render'],
                          'ok': True, 'code': a['code'], 'units': a['units'], 'crop': a['crop']})


DROP_PKG = {'hyperref', 'geometry', 'graphicx', 'caption', 'subcaption', 'booktabs', 'multirow', 'tabularx', 'array', 'float',
            'enumitem', 'setspace', 'url', 'colortbl', 'fancyhdr', 'lipsum', 'authblk', 'natbib', 'cite', 'microtype', 'inputenc',
            'fontenc', 'lmodern', 'babel', 'amsthm', 'subfig', 'wrapfig', 'placeins', 'titlesec', 'fullpage', 'algorithm',
            'algorithmic', 'algpseudocode', 'listings', 'xspace', 'soul', 'ulem', 'cleveref', 'thmtools', 'mathtools', 'bm'}


def canonicalize(code):
    """Shorter training targets: standalone class, relevant preamble lines and the tikzpicture environments only. None if empty."""
    envs = re.findall(r'\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}', code, re.S)
    if not envs:
        return None
    pre = code.split('\\begin{document}')[0] if '\\begin{document}' in code else ''
    libs, pkgs, defs = [], [], []
    for line in pre.splitlines():
        s = line.split('%')[0].strip()
        if not s:
            continue
        for m in re.finditer(r'\\usetikzlibrary\{([^}]*)\}', s):
            libs += [x.strip() for x in m.group(1).split(',') if x.strip()]
        for m in re.finditer(r'\\usepackage(\[[^\]]*\])?\{([^}]*)\}', s):
            for p in m.group(2).split(','):
                p = p.strip()
                if p and p not in DROP_PKG and p != 'tikz':
                    pkgs.append((m.group(1) or '') + '{' + p + '}')
        if re.match(r'\\(definecolor|colorlet|newcommand|renewcommand|def|tikzset|pgfmathsetmacro|pgfkeys|tikzstyle|DeclareMathOperator)', s):
            defs.append(s)
    uniq = lambda xs: list(dict.fromkeys(xs))
    out = ['\\documentclass[tikz,border=2pt]{standalone}']
    out += ['\\usepackage' + p for p in uniq(pkgs)]
    if libs:
        out.append('\\usetikzlibrary{' + ','.join(uniq(libs)) + '}')
    out += uniq(defs)
    out.append('\\begin{document}')
    out += envs
    out.append('\\end{document}')
    return '\n'.join(out) + '\n'


# ---- matching elements
# Element = one visible statement. kind is 'text' if it has a label, else 'fill' or 'stroke'.
# node parts may come in any order
NODE_TXT = re.compile(r'node\b(?:\s*(?:\[(?:[^\[\]]|\[[^\]]*\])*\]|\((?:[^()]|\([^()]*\))*\)|at\s*\((?:[^()]|\([^()]*\))*\)))*\s*\{((?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*)\}', re.S)
NORM = re.compile(r'[\s$\\{}^_]+')
FILL_TAGS = ('\\fill', '\\filldraw', '\\shade', '\\shadedraw')


FMT = re.compile(r'\\(?:(?:text(?:bf|it|sf|tt|rm|sc|normal|up|md)|math(?:bf|rm|it|sf|tt|cal|bb|frak)|emph|bf|it|rm|sf|tt|bfseries|itshape|'
                 r'tiny|scriptsize|footnotesize|small|normalsize|large|Large|LARGE|huge|Huge|boldsymbol|bm)\b|(?:text)?color\{[^}]*\})')


def node_label(stmt):
    # formatting commands are style, not content
    parts = [NORM.sub('', FMT.sub('', m.group(1))).lower() for m in NODE_TXT.finditer(stmt)]
    return '|'.join(p for p in parts if p)[:60]


def elements(an):
    if not an.get('ok') or an.get('ids') is None:
        return []
    ids = an['ids']
    H, W = ids.shape
    code = an.get('code', '')
    out = []
    for k, e in enumerate(an['elems']):
        if e.get('bg'):
            continue
        ys, xs = np.nonzero(ids == k)
        if len(xs) == 0:
            continue
        a, b = an['units'][k]
        stmt = code[a:b]
        lab = node_label(stmt)
        tag = e['tag']
        kind = 'text' if lab else ('fill' if tag.startswith(FILL_TAGS) else 'stroke')
        sel = np.linspace(0, len(xs) - 1, min(len(xs), 150)).astype(int)
        out.append({'k': k, 'kind': kind, 'tag': tag, 'label': lab, 'node': stmt.lstrip().startswith('\\node'),
                    'c': np.array([xs.mean() / W, ys.mean() / H]), 'n': len(xs), 'h': (ys.max() - ys.min() + 1) / H,
                    'pts': np.stack([xs[sel] / W, ys[sel] / H], 1)})
    for e in out:
        same = [o['c'] for o in out if o is not e and o['kind'] == e['kind']]
        e['nn'] = float(min(np.linalg.norm(np.array(same) - e['c'], axis=1))) if same else np.inf
    return out



# ---- dependency graph
STY = re.compile(r'([A-Za-z][\w \-]*?)\s*/\.style')
TSTY = re.compile(r'\\tikzstyle\s*\{([^}]+)\}')
NODE_NAME = re.compile(r'\\(?:node|coordinate)\b\s*(?:\[[^\]]*\])?\s*\(([^)\s][^)]*)\)')
PATH_NODE = re.compile(r'\bnode\s*(?:\[[^\]]*\])?\s*\(([^)\s][^)]*)\)')
NAME_OPT = re.compile(r'\bname\s*=\s*([\w\-]+)')
PAREN = re.compile(r'\(\s*([A-Za-z][\w\-]*)(?:\.[\w\s]+)?\s*\)')
OF = re.compile(r'\bof\s+([A-Za-z][\w\-]*)')
FIRST_OPT = re.compile(r'^\s*\\\w+\s*\[([^\]]*)\]')


def _split_top(s):
    out, d, cur = [], 0, ''
    for ch in s:
        if ch in '{[(':
            d += 1
        elif ch in '}])':
            d -= 1
        if ch == ',' and d == 0:
            out.append(cur); cur = ''
        else:
            cur += ch
    out.append(cur)
    return [x.strip() for x in out if x.strip()]


def parse(code, units):
    """-> per statement: scope id, styles used, names defined, names referenced"""
    styles = {s.strip() for s in STY.findall(code)} | {s.strip() for s in TSTY.findall(code)}
    scopes = []          # (begin, end) of each scope
    stack = []
    for m in re.finditer(r'\\(begin|end)\{scope\}', code):
        if m.group(1) == 'begin':
            stack.append(m.start())
        elif stack:
            scopes.append((stack.pop(), m.end()))
    rows = []
    for a, b in units:
        st = code[a:b]
        inner = [s for s in scopes if s[0] <= a and b <= s[1]]
        sc = max(inner)[0] if inner else None
        m = FIRST_OPT.match(st)
        opts = _split_top(m.group(1)) if m else []
        used = {o for o in opts if o in styles}
        defs = set(x.strip() for x in NODE_NAME.findall(st)) | set(x.strip() for x in PATH_NODE.findall(st)) | set(NAME_OPT.findall(st))
        refs = set(PAREN.findall(st)) | set(OF.findall(st))
        rows.append({'scope': sc, 'styles': used, 'defs': defs, 'refs': refs - defs})
    names = set().union(*[r['defs'] for r in rows]) if rows else set()
    for r in rows:
        r['refs'] &= names
    return rows


STYLE_DEF = re.compile(r'([A-Za-z][\w \-]*?)\s*/\.style\s*=\s*')
TIKZSTYLE = re.compile(r'\\tikzstyle\s*\{([^}]+)\}\s*=\s*')
SCOPE = re.compile(r'\\begin\{scope\}\s*\[')


def _value_end(code, i):
    """End of a style value starting at i (a balanced group, else up to the next top-level , or ])."""
    if i < len(code) and code[i] in '{[':
        op, cl = code[i], '}' if code[i] == '{' else ']'
        d = 0
        for j in range(i, len(code)):
            if code[j] == op:
                d += 1
            elif code[j] == cl:
                d -= 1
                if d == 0:
                    return j + 1
        return len(code)
    d = 0
    for j in range(i, len(code)):
        c = code[j]
        if c in '{[(':
            d += 1
        elif c in '}])':
            if d == 0:
                return j
            d -= 1
        elif c == ',' and d == 0:
            return j
    return len(code)


def extra_spans(code, rows, units):
    """Named style definitions and scope options -> [(char_start, char_end, [statement indices])].
    Never overlaps a drawing statement. tikzpicture options are excluded.
    """
    out = []
    defs = {}
    for m in STYLE_DEF.finditer(code):
        defs.setdefault(m.group(1).strip(), []).append((m.start(1), _value_end(code, m.end())))
    for m in TIKZSTYLE.finditer(code):
        defs.setdefault(m.group(1).strip(), []).append((m.start(), _value_end(code, m.end())))
    for name, spans in defs.items():
        users = [k for k, r in enumerate(rows) if name in r['styles']]
        if users:
            for a, z in spans:
                out.append((a, z, users))
    for m in SCOPE.finditer(code):
        z = _value_end(code, m.end() - 1)
        users = [k for k, r in enumerate(rows) if r['scope'] == m.start()]
        if users:
            out.append((m.start(), z, users))
    res = []
    for a, z, ks in out:
        if not any(ua <= a < ub for ua, ub in units):
            res.append((a, z, ks))
    return res


def dependency_spans(an, text, level=2):
    """Shared definitions -> [(byte lo, byte hi, [statement indices])], byte offsets into text.
    level 1 is named nodes / coordinates, level 2 adds styles and scope options (paper setting).
    """
    us = an.get('unit_spans') or []
    try:
        rows = parse(an['code'], an['units'])
    except Exception:
        return []
    users = {}
    for k, r_ in enumerate(rows):
        if r_['refs']:
            for d, rd in enumerate(rows):
                if d != k and rd['defs'] & r_['refs'] and d < len(us):
                    users.setdefault(d, []).append(k)
    out_ = [(us[d][0], us[d][1], ks) for d, ks in users.items()]
    if level >= 2:
        raw_ = text or ''; co = an.get('code_off') or 0
        try:
            for ca, cz, ks in extra_spans(an['code'], rows, an['units']):
                out_.append((len(raw_[:co + ca].encode('utf-8')), len(raw_[:co + cz].encode('utf-8')), list(ks)))
        except Exception:
            pass
    return out_
