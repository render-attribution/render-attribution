"""SVG figure preparation for the SVG scorers, with the same rules as training.

The reference is rendered at long side 512. Outputs are rendered with their viewBox forced to the input image size.
"""
import common  # noqa: F401  (repo root on sys.path, fonts)
from ragrpo.trace import svg as S


def prep_figure(rec):
    """-> dict(sid, img, w, h, W0, H0, tgt, gt, gt_text), or None if the reference fails."""
    from PIL import Image
    gt_text = open(rec['gt']).read()
    root, vb = S.load_figure(gt_text)
    if root is None or vb is None or vb[2] <= 0 or vb[3] <= 0:
        return None
    w, h = S.target_size(vb)
    g = S.analyse(gt_text, w, h, None)
    if not g['ok']:
        return None
    W0, H0 = Image.open(rec['img']).size
    return {'sid': rec['sid'], 'img': rec['img'], 'w': w, 'h': h, 'W0': W0, 'H0': H0,
            'tgt': g['render'], 'gt': g, 'gt_text': gt_text}


def _root(raw, vb):
    from lxml import etree
    txt = S._salvage(raw.decode('utf-8', errors='replace') if isinstance(raw, bytes) else raw)
    root = etree.fromstring(txt.encode('utf-8'), etree.XMLParser(huge_tree=True, recover=False))
    if not isinstance(root.tag, str) or root.tag.split('}')[-1] != 'svg':
        raise ValueError('not svg')
    root.set('viewBox', vb)
    for k in ('width', 'height'):
        if k in root.attrib:
            del root.attrib[k]
    return etree.tostring(root)


def render_at_input_size(raw, W0, H0):
    return S._on_white(S._render_rgba(_root(raw, '0 0 %d %d' % (W0, H0)), W0, H0))
