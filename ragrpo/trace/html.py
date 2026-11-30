"""HTML tracing (Sec. 3.3): render, id map, element spans and CSS dependencies of one HTML page.

Headless Chromium lays the page out at the target's viewport, JS off. An id pass colors every element
that paints a visible box, a text pass assigns glyph ink to its block container. A unit spans an element's
start tag up to its first kept descendant, and <style> rules are extra units credited by the elements they match.
"""
import atexit, io, os, re, signal
import numpy as np

# renderer assets, see assets/html/README.md
ASSETS = os.environ.get('RAGRPO_HTML_ASSETS',
                        os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'assets', 'html'))
TAILWIND_CSS = f'{ASSETS}/tailwind-2.2.19.min.css'
PLACEHOLDER_IMG = f'{ASSETS}/rick.jpg'
FONTS_CONF = f'{ASSETS}/fonts.conf'
PLACEHOLDER_PAT = re.compile(r'(^|/)rick\.jpg($|\?)|source\.unsplash\.com|placeholder|placehold')
RS = 512
VIEW = (1280, 720)
MAX_H = 4096                # CSS px
RECYCLE = 400               # restart the browser every N renders
PROMPT = ('Generate the complete HTML document (with inline CSS) that reproduces this webpage screenshot. '
          'The page is {W} pixels wide.')
FENCE = re.compile(r'```(?:html|HTML|htm|xml)?[ \t]*\n?(.*?)(?:```|$)', re.S)
BARE = re.compile(r'<!doctype|<html|<head|<body|<style|<div|<header|<nav|<main|<section', re.I)

SKIP_TAGS = {'head', 'meta', 'link', 'title', 'style', 'script', 'base', 'noscript', 'template', '!doctype'}
VOID_TAGS = {'area', 'base', 'br', 'col', 'embed', 'hr', 'img', 'input', 'link', 'meta', 'source', 'track', 'wbr',
             'param', 'keygen'}
ATTR = 'data-ra'


def extract_code(text):
    """-> (html code, char offset in text) or (None, -1). Last ```html fence, else bare HTML."""
    text = text or ''
    ms = [m for m in FENCE.finditer(text) if '<' in m.group(1)]
    if ms:
        return ms[-1].group(1), ms[-1].start(1)
    m = BARE.search(text)
    if m:
        return text[m.start():], m.start()
    return None, -1


def target_size(h, w):
    return (RS, max(64, round(RS * h / w))) if w >= h else (max(64, round(RS * w / h)), RS)


def _resize(img, size, nearest=False):
    from PIL import Image
    return np.asarray(Image.fromarray(img).resize(size, Image.NEAREST if nearest else Image.LANCZOS))


# ---- source parsing
import html.parser as _hp


class _SpanParser(_hp.HTMLParser):
    def __init__(self, src):
        super().__init__(convert_charrefs=True)
        self.src = src
        self.line_starts = [0] + [m.end() for m in re.finditer('\n', src)]
        self.elems, self.stack, self.tags, self.inject = [], [], [], []

    def _off(self):
        ln, col = self.getpos()
        return self.line_starts[ln - 1] + col

    def _open(self, tag, self_closing):
        start = self._off()
        txt = self.get_starttag_text() or ''
        tag_end = start + len(txt)
        idx = None
        if tag not in SKIP_TAGS:
            idx = len(self.elems)
            self.elems.append(dict(tag=tag, start=start, tag_end=tag_end, end=tag_end))
            self.inject.append((tag_end - (2 if txt.endswith('/>') else 1), idx))
        if not self_closing and tag not in VOID_TAGS:
            self.stack.append(idx); self.tags.append(tag)

    def handle_starttag(self, tag, attrs):
        self._open(tag, False)

    def handle_startendtag(self, tag, attrs):
        self._open(tag, True)

    def handle_endtag(self, tag):
        if tag not in self.tags:
            return
        start = self._off()
        gt = self.src.find('>', start)
        end = len(self.src) if gt < 0 else gt + 1
        while self.tags:
            t = self.tags.pop(); idx = self.stack.pop()
            if idx is not None:
                self.elems[idx]['end'] = end if t == tag else start
            if t == tag:
                break

    def close(self):
        super().close()
        for idx in self.stack:
            if idx is not None:
                self.elems[idx]['end'] = len(self.src)


def parse_and_tag(src):
    p = _SpanParser(src)
    try:
        p.feed(src); p.close()
    except (AssertionError, ValueError, IndexError):   # malformed markup: keep what was parsed
        pass
    out, last = [], 0
    for off, k in sorted(p.inject):
        out.append(src[last:off]); out.append(f' {ATTR}="{k}"'); last = off
    out.append(src[last:])
    return ''.join(out), p.elems


STYLE_BLOCK = re.compile(r'<style\b[^>]*>(.*?)(?:</style\s*>|$)', re.S | re.I)


def css_rules(code):
    """-> [(selector, start, end)] char spans of <style> rules, @media / @supports rules listed individually."""
    out = []
    for m in STYLE_BLOCK.finditer(code):
        _rules(code, m.start(1), m.end(1), out)
    return out


def _rules(s, i, n, out):
    while i < n:
        while i < n and s[i] in ' \t\r\n;':
            i += 1
        if s.startswith('/*', i):
            j = s.find('*/', i + 2); i = n if j < 0 else j + 2; continue
        if i >= n:
            break
        j = s.find('{', i, n)
        if j < 0:
            break
        sel = re.sub(r'/\*.*?\*/', '', s[i:j], flags=re.S).strip()
        depth, k = 0, j
        while k < n:
            if s[k] == '{':
                depth += 1
            elif s[k] == '}':
                depth -= 1
                if depth == 0:
                    break
            k += 1
        end = min(k + 1, n)
        if sel.startswith('@'):
            if re.match(r'@(media|supports|layer|container)\b', sel):
                _rules(s, j + 1, max(j + 1, end - 1), out)
        elif sel:
            out.append((sel, i, end))
        i = end


def _match_sel(sel):
    """Selector for querySelectorAll, pseudo-classes and pseudo-elements dropped."""
    parts = []
    for p in sel.split(','):
        q = re.sub(r'::?[a-zA-Z-]+(\([^)]*\))?', '', p).strip()
        q = re.sub(r'([>+~])\s*$', '', q).strip()
        if q:
            parts.append(q)
    return ', '.join(parts)


# ---- browser side
BASE_STYLE = ('*,*::before,*::after{transition:none!important;animation:none!important;'
              'caret-color:transparent!important;scroll-behavior:auto!important}'
              # hide media controls (racy loading state)
              'video::-webkit-media-controls,audio::-webkit-media-controls{display:none!important}')

ADD_STYLE_JS = "(c) => { const s = document.createElement('style'); s.textContent = c; (document.head || document.documentElement).appendChild(s); return true; }"

COLLECT_JS = r"""
(sels) => {
  const sx = window.scrollX, sy = window.scrollY;
  const PH = /(^|\/)rick\.jpg($|\?)|source\.unsplash\.com|placeholder|placehold/;
  const REPLACED = new Set(['IMG','VIDEO','CANVAS','INPUT','TEXTAREA','SELECT','BUTTON','IFRAME','EMBED',
                            'OBJECT','PROGRESS','METER','HR']);
  const SVGNS = 'http://www.w3.org/2000/svg';
  const col = c => { const m = c && c.match(/rgba?\(([^)]+)\)/); if (!m) return null;
    const v = m[1].split(/[\s,\/]+/).filter(Boolean).map(parseFloat); return [v[0], v[1], v[2], v.length > 3 ? v[3] : 1]; };
  const ownBg = e => { const c = col(getComputedStyle(e).backgroundColor); return (c && c[3] > 0.05) ? c : null; };
  const backdrop = e => { for (let p = e.parentElement; p; p = p.parentElement) { const c = ownBg(p); if (c) return c; }
                          return [255, 255, 255, 1]; };
  const differs = (c, bd) => { const a = c[3]; return Math.max(...[0,1,2].map(i => Math.abs(c[i]*a + bd[i]*(1-a) - bd[i]))) > 3; };
  const tagged = e => { let p = e; while (p && !(p.hasAttribute && p.hasAttribute('data-ra'))) p = p.parentElement; return p; };
  const els = Array.from(document.querySelectorAll('[data-ra]'));
  const out = [];
  for (const e of els) {
    const k = +e.getAttribute('data-ra');
    const cs = getComputedStyle(e);
    const r = e.getBoundingClientRect();
    const tag = e.tagName.toLowerCase();
    const isSvg = e.namespaceURI === SVGNS;
    const root = tag === 'html' || tag === 'body';
    const visible = cs.visibility !== 'hidden' && cs.display !== 'none' && r.width > 0 && r.height > 0 && parseFloat(cs.opacity) > 0;
    let box = false, bgvis = false;
    if (visible && !root) {
      const bd = backdrop(e);
      const bg = ownBg(e);
      const bi = cs.backgroundImage || 'none';
      const bw = ['Top','Right','Bottom','Left'].some(s => parseFloat(cs['border'+s+'Width']) > 0 &&
                   cs['border'+s+'Style'] !== 'none' && cs['border'+s+'Style'] !== 'hidden' &&
                   (() => { const c = col(cs['border'+s+'Color']); return c && c[3] > 0.05 && differs(c, bd); })());
      bgvis = !!((bg && differs(bg, bd)) || /gradient\(/.test(bi) || (/url\(/.test(bi) && PH.test(bi)) ||
            (cs.boxShadow && cs.boxShadow !== 'none') || REPLACED.has(e.tagName.toUpperCase()) || (isSvg && tag === 'svg'));
      box = bgvis || bw;
    }
    const p = tagged(e.parentElement);
    out.push({k, tag, visible, root, box: !!box, bgvis, svgchild: isSvg && tag !== 'svg', display: cs.display,
              parent: p ? +p.getAttribute('data-ra') : -1,
              bbox: [r.left + sx, r.top + sy, r.right + sx, r.bottom + sy]});
  }
  // text nodes in document order -> owner = nearest tagged ancestor
  const texts = [];
  const rootN = document.body || document.documentElement;
  if (rootN) {
    const tw = document.createTreeWalker(rootN, NodeFilter.SHOW_TEXT);
    while (tw.nextNode()) {
      const n = tw.currentNode; const t = n.textContent.replace(/\s+/g, ' ').trim();
      if (!t || !n.parentElement) continue;
      const pe = n.parentElement.tagName.toLowerCase();
      if (pe === 'style' || pe === 'script' || pe === 'title') continue;
      const o = tagged(n.parentElement); if (!o) continue;
      const rg = document.createRange(); rg.selectNodeContents(n);
      const rs = [];
      for (const q of rg.getClientRects()) if (q.width > 0 && q.height > 0) rs.push([q.left+sx, q.top+sy, q.right+sx, q.bottom+sy]);
      if (!rs.length) continue;
      texts.push([+o.getAttribute('data-ra'), t.slice(0, 300), rs]);
    }
    for (const e of document.querySelectorAll('input[data-ra],textarea[data-ra],select[data-ra]')) {
      const t = (e.value || e.placeholder || '').trim();
      if (t && e.type !== 'hidden') texts.push([+e.getAttribute('data-ra'), t.slice(0, 300), []]);
    }
  }
  const rules = sels.map(s => { if (!s) return []; try { return Array.from(document.querySelectorAll(s)).map(tagged)
                  .filter(x => x).map(x => +x.getAttribute('data-ra')); } catch (err) { return []; } });
  const H = Math.max(document.documentElement.scrollHeight, document.body ? document.body.scrollHeight : 0);
  return {els: out, texts, rules, H};
}
"""

ID_PASS_JS = r"""
(ids) => {
  const st = document.createElement('style'); st.id = '__ra_id';
  st.textContent = `*,*::before,*::after{color:transparent!important;text-shadow:none!important;
    box-shadow:none!important;outline:none!important;background-image:none!important;
    background-color:transparent!important;border-color:transparent!important;
    text-decoration-color:transparent!important;opacity:1!important;filter:none!important;
    -webkit-text-stroke-color:transparent!important;column-rule-color:transparent!important;
    mix-blend-mode:normal!important;backdrop-filter:none!important;-webkit-text-fill-color:transparent!important}
    ::placeholder{color:transparent!important} ::marker{color:transparent!important}
    img,video,canvas,iframe,embed,object,picture{object-position:-99999px -99999px!important}
    iframe,embed,object{visibility:hidden!important}
    svg *{fill:transparent!important;stroke:transparent!important}`;
  (document.head || document.documentElement).appendChild(st);
  for (const [k, c, bgfill] of ids) {
    const e = document.querySelector(`[data-ra="${k}"]`); if (!e) continue;
    if (e.namespaceURI === 'http://www.w3.org/2000/svg' && e.tagName.toLowerCase() !== 'svg') {
      e.style.setProperty('fill', c, 'important'); e.style.setProperty('stroke', c, 'important');
      e.style.setProperty('stop-color', c, 'important');
    } else {
      if (bgfill) e.style.setProperty('background-color', c, 'important');
      e.style.setProperty('border-color', c, 'important');
    }
  }
  return true;
}
"""

TEXT_PASS_JS = r"""
(() => {
  document.getElementById('__ra_id')?.remove();
  for (const e of document.querySelectorAll('[data-ra]')) {
    for (const p of ['background-color','border-color','fill','stroke','stop-color']) e.style.removeProperty(p);
  }
  const st = document.createElement('style'); st.id = '__ra_txt';
  st.textContent = `*,*::before,*::after{color:#000!important;-webkit-text-fill-color:#000!important;
    text-shadow:none!important;box-shadow:none!important;outline:none!important;
    background:transparent!important;border-color:transparent!important;opacity:1!important;
    filter:none!important;text-decoration-color:#000!important;mix-blend-mode:normal!important}
    ::placeholder{color:#000!important} ::marker{color:#000!important}
    img,video,canvas,iframe,embed,object,picture{visibility:hidden!important}
    svg *{fill:transparent!important;stroke:transparent!important}`;
  (document.head || document.documentElement).appendChild(st);
  return true;
})()
"""


def _id_colour(k):
    v = ((k + 1) * 0x9E3779) & 0xFFFFFF
    if v in (0xFFFFFF, 0):
        v ^= 0x010101
    return v


class _Renderer:
    ORIGIN = 'http://ra.render/'

    def __init__(self):
        from playwright.sync_api import sync_playwright
        self.pid = os.getpid()
        self.pw = sync_playwright().start()
        env = dict(os.environ, FONTCONFIG_FILE=FONTS_CONF) if os.path.exists(FONTS_CONF) else None
        self.browser = self.pw.chromium.launch(env=env, args=[
            '--force-color-profile=srgb', '--disable-gpu', '--font-render-hinting=none', '--disable-lcd-text',
            '--hide-scrollbars', '--disable-dev-shm-usage', '--no-sandbox'])
        self.ctx = self.browser.new_context(viewport={'width': VIEW[0], 'height': VIEW[1]}, device_scale_factor=1,
                                            java_script_enabled=False)
        self.ctx.set_default_timeout(20000)
        self._tw = open(TAILWIND_CSS, 'rb').read() if os.path.exists(TAILWIND_CSS) else None
        self._ph = open(PLACEHOLDER_IMG, 'rb').read() if os.path.exists(PLACEHOLDER_IMG) else None
        self._doc = b''
        self.ctx.route('**/*', self._route)
        self.page = self.ctx.new_page()
        self.n = 0

    def _route(self, route):
        url = route.request.url
        if url.startswith('data:') or url.startswith('about:'):
            return route.continue_()
        if url == self.ORIGIN + 'index.html':
            return route.fulfill(status=200, content_type='text/html; charset=utf-8', body=self._doc)
        if 'tailwind' in url and url.endswith('.css') and self._tw:
            return route.fulfill(status=200, content_type='text/css', body=self._tw)
        if route.request.resource_type == 'image' and self._ph and PLACEHOLDER_PAT.search(url):
            return route.fulfill(status=200, content_type='image/jpeg', body=self._ph)
        return route.abort()

    def shot(self):
        from PIL import Image
        png = self.page.screenshot(type='png', animations='disabled', caret='hide')
        return np.asarray(Image.open(io.BytesIO(png)).convert('RGB'))

    def close(self):
        for f in (lambda: self.ctx.close(), lambda: self.browser.close(), lambda: self.pw.stop()):
            try:
                f()
            except Exception:
                pass


_R = None


def _renderer():
    global _R
    if _R is not None and (_R.pid != os.getpid() or _R.n >= RECYCLE):
        if _R.pid == os.getpid():
            _R.close()
        _R = None                      # inherited through fork: never touch the parent's browser
    if _R is None:
        _R = _Renderer()
    return _R


def _reset():
    global _R
    if _R is not None and _R.pid == os.getpid():
        _R.close()
        try:                           # last resort: our own chromium children only
            import psutil
            for c in psutil.Process().children(recursive=True):
                if any(s in (c.name() or '') for s in ('chrom', 'headless', 'node')):
                    c.kill()
        except Exception:
            pass
    _R = None


@atexit.register
def _bye():
    if _R is not None and _R.pid == os.getpid():
        _R.close()


def render_page(code, viewport=VIEW, attribute=True):
    """-> dict(rgb, H, owner (DOM index, -1 canvas), text_won, info, spans, rules)"""
    tagged, spans = parse_and_tag(code)
    rules = css_rules(code)
    R = _renderer()
    R.n += 1
    W, H0 = int(viewport[0]), int(viewport[1])
    pg = R.page
    pg.set_viewport_size({'width': W, 'height': H0})
    R._doc = tagged.encode('utf-8', 'replace')
    pg.goto(R.ORIGIN + 'index.html', wait_until='load', timeout=20000)
    pg.evaluate(ADD_STYLE_JS, BASE_STYLE)        # add_style_tag hangs with JS disabled
    h = pg.evaluate('Math.max(document.documentElement.scrollHeight, document.body ? document.body.scrollHeight : 0)')
    h = int(min(max(h, H0), MAX_H))
    if h != H0:
        pg.set_viewport_size({'width': W, 'height': h})
    rgb = R.shot()
    out = dict(rgb=rgb, H=rgb.shape[0], spans=spans, rules=rules)
    if not attribute:
        return out
    info = pg.evaluate(COLLECT_JS, [_match_sel(s) for s, _a, _b in rules])
    els = info['els']
    Hh, Ww = rgb.shape[:2]
    ids = [[d['k'], '#%06x' % _id_colour(d['k']), bool(d['bgvis'])] for d in els if d['box'] or d['svgchild']]
    pg.evaluate(ID_PASS_JS, ids)
    idimg = R.shot().astype(np.int64)
    code_px = (idimg[..., 0] << 16) | (idimg[..., 1] << 8) | idimg[..., 2]
    pairs = sorted((_id_colour(k), k) for k, _c, _b in ids)
    vc = np.array([c for c, _ in pairs], np.int64); vk = np.array([k for _, k in pairs], np.int32)
    box_owner = np.full((Hh, Ww), -1, np.int32)
    if len(vc):
        exact = np.isin(code_px, vc)
        box_owner[exact] = vk[np.searchsorted(vc, code_px[exact])]
        unmatched = (~exact) & (code_px != 0xFFFFFF)
        if unmatched.any() and exact.any():                       # anti-aliased edges: nearest decoded pixel
            from scipy.ndimage import distance_transform_edt
            dist, (iy, ix) = distance_transform_edt(~exact, return_indices=True)
            g = unmatched & (dist <= 3)
            box_owner[g] = box_owner[iy[g], ix[g]]
    pg.evaluate(TEXT_PASS_JS)
    txt = R.shot()
    ink = txt.min(axis=2) < 250
    pg.evaluate("document.getElementById('__ra_txt')?.remove()")
    n = len(spans)
    parent = np.full(max(n, 1), -1, np.int64)
    for d in els:
        if d['k'] < n:
            parent[d['k']] = d['parent']
    deep = np.full((Hh, Ww), -1, np.int32)
    text_owner = np.full((Hh, Ww), -1, np.int32)
    for d in sorted(els, key=lambda d: d['k']):
        if d['visible'] and not d['root']:
            x0, y0, x1, y1 = _clip(d['bbox'], Ww, Hh); deep[y0:y1, x0:x1] = d['k']
    for k, _t, rs in info['texts']:
        for q in rs:
            x0, y0, x1, y1 = _clip([q[0] - 1, q[1] - 1, q[2] + 1, q[3] + 1], Ww, Hh); text_owner[y0:y1, x0:x1] = k
    ink_owner = np.where(text_owner >= 0, text_owner, deep)
    owner = box_owner.copy()
    sel = ink & (ink_owner >= 0)
    te, be = ink_owner[sel], box_owner[sel]
    pair = te.astype(np.int64) * (n + 1) + (be + 1)
    uniq, inv = np.unique(pair, return_inverse=True)

    def is_anc(c, a):
        p = parent[c]
        while p >= 0:
            if p == a:
                return True
            p = parent[p]
        return False
    ok_u = np.array([(b < 0) or (b == a) or is_anc(a, b) for a, b in ((u // (n + 1), u % (n + 1) - 1) for u in uniq)], bool)
    take = ok_u[inv.ravel()] if len(uniq) else np.zeros(0, bool)
    sub = owner[sel]; sub[take] = te[take]; owner[sel] = sub
    text_won = np.zeros((Hh, Ww), bool)
    tw_sub = np.zeros(sel.sum(), bool); tw_sub[take] = True; text_won[sel] = tw_sub
    out.update(owner=owner, text_won=text_won, info=info, parent=parent)
    return out


def _clip(b, W, H):
    x0, y0, x1, y1 = int(np.floor(b[0])), int(np.floor(b[1])), int(np.ceil(b[2])), int(np.ceil(b[3]))
    return max(0, x0), max(0, y0), min(W, x1), min(H, y1)


# ---- granularity and analysis
def _granularity(r):
    """-> (kept DOM indices, rollup map kept k -> DOM index or -1, labels {kept k: text})"""
    els = {d['k']: d for d in r['info']['els']}
    n = len(r['spans'])
    owner = r['owner']
    cnt = np.bincount(owner[owner >= 0].ravel(), minlength=n)[:n] if n else np.zeros(0, int)
    textk = {k for k, _t, _r in r['info']['texts']}
    has_ink = lambda k: k < len(cnt) and cnt[k] > 0

    def keep(k):
        d = els.get(k)
        if d is None or not d['visible'] or d['svgchild']:
            return False
        if d['root']:
            return False
        if d['box']:
            return True
        return k in textk and d['display'] not in ('inline', 'contents')
    K = {k for k in els if keep(k)}
    INL = ('inline', 'contents')
    for k in textk:                         # an inline text run belongs to its block container
        a = k
        if a not in els or not els[a]['visible']:
            continue
        while els[a]['display'] in INL and not els[a]['box']:
            p = els[a]['parent']
            if p < 0 or p not in els or els[p]['root']:
                break
            a = p
        if not els[a]['root']:
            K.add(a)
    m = np.full(n, -1, np.int64)
    for k in range(n):
        a = k
        while a >= 0 and a not in K:
            a = els[a]['parent'] if a in els else -1
        if a < 0 and k in els and els[k]['visible'] and not els[k]['root'] and has_ink(k):
            a = k
            K.add(k)
        m[k] = a
    labels = {}
    for k, t, _rs in r['info']['texts']:
        if 0 <= k < n and m[k] >= 0:
            labels.setdefault(int(m[k]), []).append(t)
    v = owner >= 0
    rolled = np.full_like(owner, -1); rolled[v] = m[owner[v]]
    c2 = np.bincount(rolled[rolled >= 0].ravel(), minlength=n)[:n] if n else np.zeros(0, int)
    kept = [k for k in sorted(K) if k < n and c2[k] > 0]
    return kept, m, {k: ' '.join(v_)[:300] for k, v_ in labels.items()}, rolled


def analyse(text, size=None, viewport=None, want_ids=True, want_full=False):
    """text = model reply or HTML. size = scoring (w, h), viewport = layout (W, H), both the target's.
    Same format as the TikZ analyse, plus 'viewport', 'page' and per-elem 'text' / 'box' / 'bbox'.
    """
    code, off = extract_code(text)
    out = {'ok': False, 'why': '', 'elems': []}
    if code is None:
        out['why'] = 'no_code'; return out
    viewport = tuple(viewport or VIEW)
    try:
        r = render_page(code, viewport, attribute=want_ids)
    except Exception as e:
        _reset()
        out['why'] = 'timeout' if 'imeout' in type(e).__name__ + str(e)[:200] else 'render'
        out['err'] = str(e)[:200]
        return out
    rgb = r['rgb']
    H, W = rgb.shape[:2]
    if np.ptp(rgb.reshape(-1, 3), axis=0).max() <= 8:
        out['why'] = 'blank'; return out
    if size is None:
        size = target_size(H, W)
    size = (int(size[0]), int(size[1]))
    render = _resize(rgb, size)
    out.update(ok=True, render=render, code=code, code_off=off, crop=(0, 0, W, H), viewport=viewport, page=(W, H))
    if not want_ids:
        return out
    kept, m, labels, rolled = _granularity(r)
    if not kept:
        out.update(ok=False, why='blank'); return out
    n = len(r['spans'])
    newi = np.full(n + 1, -1, np.int64)
    for i, k in enumerate(kept):
        newi[k] = i
    own = np.where(rolled >= 0, newi[np.clip(rolled, 0, n)], -1).astype(np.int32)
    # grow thin owners so they survive the nearest-neighbour resize
    f = W / size[0]
    if f > 1.5:
        from scipy.ndimage import distance_transform_edt
        frame = [k for k, d in ((d['k'], d) for d in r['info']['els']) if d['box'] and not d['bgvis'] and k < n]
        thin = r['text_won'] | (np.isin(r['owner'], frame) if frame else False)
        tw = np.where(thin, own, -1)
        if (tw >= 0).any():
            dist, (iy, ix) = distance_transform_edt(tw < 0, return_indices=True)
            g = (dist <= f / 2) & (tw < 0)
            own = own.copy(); own[g] = tw[iy[g], ix[g]]
    ids = _resize((own + 1).astype(np.int32), size, nearest=True).astype(np.int32) - 1
    # code units
    spans = r['spans']
    els = {d['k']: d for d in r['info']['els']}
    children = {}
    for d in r['info']['els']:
        children.setdefault(d['parent'], []).append(d['k'])
    keptset = set(kept)

    def kept_desc(k):
        st, res = list(children.get(k, [])), []
        while st:
            c = st.pop()
            if c in keptset:
                res.append(c)
            st.extend(children.get(c, []))
        return res

    def top_kept(k):
        st, res = list(children.get(k, [])), []
        while st:
            c = st.pop()
            if c in keptset:
                res.append(c)
            else:
                st.extend(children.get(c, []))
        return res
    units = []
    for k in kept:
        a, b = spans[k]['start'], spans[k]['end']
        ds = [spans[c]['start'] for c in kept_desc(k) if spans[c]['start'] > a]
        units.append((a, min([b] + ds)))
    ne = len(units)
    slices = [[i] for i in range(ne)]
    for ri, (s_, a, b) in enumerate(r['rules']):
        u = len(units); units.append((a, b)); slices.append([u])
        hit = set()
        for k in (r['info']['rules'][ri] if ri < len(r['info']['rules']) else []):
            if not 0 <= k < n:
                continue
            if k in keptset:
                hit.add(k)
            else:
                tk = top_kept(k)
                hit.update(tk)
                if not tk and m[k] >= 0:
                    hit.add(int(m[k]))
        for kk in hit:
            if newi[kk] >= 0:
                slices[int(newi[kk])].append(u)
    enc = lambda x: len(text[:x].encode('utf-8'))
    cnt = np.bincount(ids[ids >= 0].ravel(), minlength=ne)[:ne]
    sx, sy = size[0] / W, size[1] / H
    elems = []
    for i, k in enumerate(kept):
        a, b = units[i]
        lab = labels.get(k, '')
        bb = els[k]['bbox']
        elems.append({'cls': 'text' if lab else 'graphic', 'start': enc(off + a), 'end': enc(off + b), 'unit': i,
                      'n_vis': int(cnt[i]), 'tag': spans[k]['tag'][:12], 'bg': int(cnt[i]) == 0,
                      'text': lab, 'box': bool(els[k]['box']), 'dom': int(k),
                      'bbox': [bb[0] * sx, bb[1] * sy, bb[2] * sx, bb[3] * sy]})
    out.update(ids=ids, elems=elems, units=units, unit_spans=[(enc(off + a), enc(off + b)) for a, b in units],
               slices=slices, n_elem_units=ne)
    if want_full:
        out.update(owner_full=own, rgb_full=rgb)
    return out


def score_worker(args):
    """(text, reference analysis, size) -> analysis plus hard IoU matching, at the reference's viewport."""
    from . import svg as D

    def to(s_, f_):
        raise TimeoutError()
    text, gt, size = args
    old = signal.signal(signal.SIGALRM, to); signal.alarm(120)
    try:
        a = analyse(text, size, viewport=gt.get('viewport'))
        if not a['ok']:
            return a
        n, npred, ngt, f1 = D.match(a, gt)
        a.update(n_match=n, n_pred=npred, n_gt=ngt, f1=f1)
        return a
    except TimeoutError:
        _reset()
        return {'ok': False, 'why': 'timeout', 'elems': []}
    finally:
        signal.alarm(0); signal.signal(signal.SIGALRM, old)


def gt_worker(item):
    code = item['code']
    a = analyse(code if '```' in code else '```html\n' + code + '```', (item['w'], item['h']),
                viewport=item.get('viewport'))
    if not a['ok']:
        return None
    return dict(item, gt={'ids': a['ids'], 'elems': a['elems'], 'render': a['render'], 'ok': True, 'code': a['code'],
                          'units': a['units'], 'crop': a['crop'], 'viewport': a['viewport'], 'page': a['page']})


# ---- matching elements
# Element = one kept DOM element. kind is 'text' if labelled, else 'fill' if it fills >= 50% of its box, else 'stroke'.
WS = re.compile(r'\s+')
FILL_FRAC = 0.5


def norm_label(t):
    return WS.sub('', (t or '').lower())[:60]


def elements(an):
    if not an.get('ok') or an.get('ids') is None:
        return []
    ids = an['ids']
    H, W = ids.shape
    out = []
    for k, e in enumerate(an['elems']):
        if e.get('bg'):
            continue
        ys, xs = np.nonzero(ids == k)
        if len(xs) == 0:
            continue
        lab = norm_label(e.get('text', ''))
        area = (xs.max() - xs.min() + 1) * (ys.max() - ys.min() + 1)
        kind = 'text' if lab else ('fill' if len(xs) >= FILL_FRAC * area else 'stroke')
        sel = np.linspace(0, len(xs) - 1, min(len(xs), 150)).astype(int)
        out.append({'k': k, 'kind': kind, 'tag': e['tag'], 'label': lab, 'node': bool(lab),
                    'c': np.array([xs.mean() / W, ys.mean() / H]), 'n': len(xs), 'h': (ys.max() - ys.min() + 1) / H,
                    'pts': np.stack([xs[sel] / W, ys[sel] / H], 1)})
    for e in out:
        same = [o['c'] for o in out if o is not e and o['kind'] == e['kind']]
        e['nn'] = float(min(np.linalg.norm(np.array(same) - e['c'], axis=1))) if same else np.inf
    return out


def dependency_spans(an):
    """Every CSS rule unit -> [(byte lo, byte hi, [element indices it styles])]."""
    us = an.get('unit_spans') or []
    sl = an.get('slices') or []; users = {}
    for k in range(len(sl)):
        for u in (sl[k][1:] if sl[k] else []):
            if u < len(us):
                users.setdefault(u, []).append(k)
    return [(us[u][0], us[u][1], ks) for u, ks in users.items()]
