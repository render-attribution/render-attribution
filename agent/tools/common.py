"""Shared helpers of the attribution tools (CPU only).

Code is rendered with its root viewBox forced to the input size, so 1 render px = 1 user unit without transforms."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np
from PIL import Image

MAX_SIDE = 1400          # larger inputs are downscaled


def load_target(img_path):
    """Returns (RGB uint8 at working size, W0, H0, work px per image px)."""
    im = Image.open(img_path).convert('RGBA')
    bg = Image.new('RGBA', im.size, (255, 255, 255, 255)); bg.alpha_composite(im)
    W0, H0 = im.size
    sc = min(1.0, MAX_SIDE / max(W0, H0))
    w, h = max(1, round(W0 * sc)), max(1, round(H0 * sc))
    rgb = bg.convert('RGB')
    if (w, h) != (W0, H0):
        rgb = rgb.resize((w, h), Image.LANCZOS)
    return np.asarray(rgb, np.uint8).copy(), W0, H0, sc


def _lin(c):
    c = c / 255.0
    return np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)


def rgb2lab(rgb):
    rgb = np.asarray(rgb, np.float64)
    l = _lin(rgb)
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = l @ M.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    L = 116 * f[..., 1] - 16
    a = 500 * (f[..., 0] - f[..., 1])
    b = 200 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], -1)


def delta_e(c1, c2):
    """CIE76 Delta E between RGB colors."""
    return np.linalg.norm(rgb2lab(c1) - rgb2lab(c2), axis=-1)


def hexc(c):
    c = np.clip(np.round(np.asarray(c, float)), 0, 255).astype(int)
    return '#%02x%02x%02x' % tuple(c[:3])


NAMED = {'black': (0, 0, 0), 'white': (255, 255, 255), 'red': (255, 0, 0), 'green': (0, 128, 0), 'blue': (0, 0, 255),
         'gray': (128, 128, 128), 'grey': (128, 128, 128), 'yellow': (255, 255, 0), 'orange': (255, 165, 0),
         'purple': (128, 0, 128), 'lightgray': (211, 211, 211), 'lightgrey': (211, 211, 211), 'darkgray': (169, 169, 169),
         'darkgrey': (169, 169, 169), 'navy': (0, 0, 128), 'lightblue': (173, 216, 230), 'silver': (192, 192, 192),
         'darkblue': (0, 0, 139), 'darkgreen': (0, 100, 0), 'lightgreen': (144, 238, 144), 'pink': (255, 192, 203),
         'brown': (165, 42, 42), 'cyan': (0, 255, 255), 'magenta': (255, 0, 255), 'teal': (0, 128, 128),
         'maroon': (128, 0, 0), 'olive': (128, 128, 0), 'lime': (0, 255, 0), 'aqua': (0, 255, 255), 'gold': (255, 215, 0),
         'whitesmoke': (245, 245, 245), 'gainsboro': (220, 220, 220), 'dimgray': (105, 105, 105), 'dimgrey': (105, 105, 105),
         'steelblue': (70, 130, 180), 'skyblue': (135, 206, 235), 'tomato': (255, 99, 71), 'salmon': (250, 128, 114),
         'coral': (255, 127, 80), 'beige': (245, 245, 220), 'ivory': (255, 255, 240), 'lavender': (230, 230, 250),
         'darkred': (139, 0, 0), 'crimson': (220, 20, 60), 'indigo': (75, 0, 130), 'violet': (238, 130, 238)}


def parse_colour(v):
    """CSS color -> (r, g, b), or None for none / url() / unknown."""
    if v is None:
        return None
    v = v.strip().lower()
    if not v or v in ('none', 'transparent') or v.startswith('url'):
        return None
    if v.startswith('#'):
        h = v[1:]
        if len(h) == 3:
            h = ''.join(ch * 2 for ch in h)
        if len(h) >= 6:
            try:
                return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))
            except ValueError:
                return None
        return None
    if v.startswith('rgb'):
        import re
        n = re.findall(r'[\d.]+%?', v)
        out = []
        for x in n[:3]:
            out.append(float(x[:-1]) * 2.55 if x.endswith('%') else float(x))
        return tuple(int(round(x)) for x in out) if len(out) == 3 else None
    return NAMED.get(v)


_ALEX = []


def lpips_alex(a, b):
    import torch, lpips
    if not _ALEX:
        torch.set_num_threads(1)
        _ALEX.append(lpips.LPIPS(net='alex', verbose=False).eval())
    T = lambda x: torch.from_numpy(np.ascontiguousarray(np.asarray(x)[..., :3].transpose(2, 0, 1))[None]).float() / 127.5 - 1
    with torch.no_grad():
        return float(_ALEX[0](T(a), T(b)))


def l1(a, b, mask=None):
    d = np.abs(a.astype(np.int16) - b.astype(np.int16)).sum(-1) / 765.0
    return float(d.mean()) if mask is None else (float(d[mask].mean()) if mask.any() else 0.0)
