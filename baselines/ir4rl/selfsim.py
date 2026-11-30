"""IR4RL's TikZ reward (Self-Sim) and prefix renders (our reimplementation of Kaduri et al., arXiv 2609.34587, App. B).

S = 2 tanh(-EMD) + 1 over DeTikZify-v2 SigLIP patch features. Blank renders score -1.
All prefixes of a rollout share the final picture's bounding box, so early prefixes are not rescaled.
Encoder weights come from extract_encoder.py, path in SELFSIM_ENCODER.
"""
import os
import re
import shutil
import subprocess
import tempfile
import time

os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np
from PIL import Image, ImageOps

from ragrpo.trace import tikz as TL

try:
    from . import credit as IRC
except ImportError:          # imported as a top-level module
    import credit as IRC

ENCODER = os.environ.get('SELFSIM_ENCODER', 'models/detikzify-v2-vision')
SIZE = 420                 # encoder input size
MAX_S = 300                # wall-clock cap (s) per rollout
_REG = ('pgf@picminx', 'pgf@picminy', 'pgf@picmaxx', 'pgf@picmaxy')
_BBX = re.compile(r'IRBBX:([-\d.]+)pt:([-\d.]+)pt:([-\d.]+)pt:([-\d.]+)pt')
_END = '\\end{tikzpicture}'


def _inject(code, s):
    """Insert s before the last \\end{tikzpicture}."""
    i = code.rfind(_END)
    return None if i < 0 else code[:i] + s + code[i:]


def print_bbox(code):
    """Make TeX print the bounding box to the log."""
    return _inject(code, '\\typeout{IRBBX:' + ':'.join('\\the\\csname %s\\endcsname' % r for r in _REG) + '}\n')


def set_bbox(code, b):
    """Force the picture's bounding box."""
    return _inject(code, ''.join('\\global\\csname %s\\endcsname=%spt\n' % (r, v) for r, v in zip(_REG, b)))


def compile_log(code, timeout=40):
    """Returns (pdf bytes or None, TeX log)."""
    d = tempfile.mkdtemp(prefix='ir4rl_')
    try:
        open(f'{d}/f.tex', 'w').write(TL.no_page_numbers(code))
        r = subprocess.run([TL.TECTONIC, '-X', 'compile', '--untrusted', '--keep-logs', '--outdir', d, f'{d}/f.tex'],
                           capture_output=True, timeout=timeout, cwd=d)
        lg = open(f'{d}/f.log', errors='replace').read() if os.path.exists(f'{d}/f.log') else ''
        return (open(f'{d}/f.pdf', 'rb').read() if r.returncode == 0 and os.path.exists(f'{d}/f.pdf') else None), lg
    except subprocess.TimeoutExpired:
        return None, ''
    finally:
        shutil.rmtree(d, ignore_errors=True)


def pre(img):
    """DeTikZify's expand(): pad to a white square and resize."""
    return np.asarray(ImageOps.pad(Image.fromarray(np.asarray(img)[..., :3]), (SIZE, SIZE), color='white',
                                   method=Image.Resampling.LANCZOS))


def prefix_job(args):
    """Render every prefix of one rollout. imgs holds an image, 'blank' or None per boundary."""
    text, final_ok = args
    t0, c0 = time.time(), IRC.cpu_seconds()
    out = {'cuts': [], 'imgs': [], 'final': None, 'n_render': 0, 'n_fail': 0, 'n_blank': 0, 'fixed': False}
    code, cuts = IRC.tikz_cuts(text)
    bbox, crop = None, None
    if final_ok and code is not None:
        pdf, lg = compile_log(print_bbox(code) or code)
        out['n_render'] += 1
        if pdf is not None:
            img, crop, _s = TL.raster(pdf)
            if crop is not None:
                out['final'] = pre(img)
            m = _BBX.findall(lg)
            if m and crop is not None:
                bbox = m[-1]
                out['fixed'] = True
    for c, code_j, kind in cuts:
        out['cuts'].append(c)
        if kind == 'coord' or time.time() - t0 > MAX_S:
            out['imgs'].append(None)
            continue
        if bbox is not None:
            code_j = set_bbox(code_j, bbox) or code_j
        pdf, _why = TL.compile_pdf(code_j)
        out['n_render'] += 1
        if pdf is None:
            out['n_fail'] += 1
            out['imgs'].append(None)
            continue
        img, cr, _s = TL.raster(pdf, crop=crop)
        if crop is None and cr is None or not (np.asarray(img)[..., :3] < 245).any():
            out['n_blank'] += 1
            out['imgs'].append('blank')
            continue
        out['imgs'].append(pre(img))
    out.update(cpu=IRC.cpu_seconds() - c0, wall=time.time() - t0)
    return out


def emd_job(M):
    """EMD with uniform masses."""
    from scipy.optimize import linear_sum_assignment
    r, c = linear_sum_assignment(M)
    return float(M[r, c].mean())


class SelfSim:
    """Self-Sim scorer. Encoder on the GPU, assignments on the CPU pool."""

    def __init__(self, device='cuda', dtype=None, path=None, bsz=48):
        import json
        import torch
        from safetensors.torch import load_file
        from transformers import SiglipVisionConfig, SiglipVisionModel
        path = path or ENCODER
        c = json.load(open(f'{path}/source_vision_config.json'))
        keep = ('hidden_size', 'image_size', 'patch_size', 'num_hidden_layers', 'intermediate_size', 'num_attention_heads',
                'hidden_act', 'layer_norm_eps', 'attention_dropout', 'num_channels')
        sd = load_file(f'{path}/model.safetensors')
        cfg = SiglipVisionConfig(**{k: c[k] for k in keep if c.get(k) is not None},
                                 vision_use_head=any(k.startswith('vision_model.head.') for k in sd))
        self.torch, self.device, self.bsz = torch, device, bsz
        self.dtype = dtype or (torch.bfloat16 if device == 'cuda' else torch.float32)
        self.net = SiglipVisionModel(cfg).to(self.dtype)
        miss, unexp = self.net.load_state_dict({k: v.to(self.dtype) for k, v in sd.items()}, strict=False)
        assert not miss and not unexp, (miss[:3], unexp[:3])
        self.net.eval().to(device).requires_grad_(False)

    def features(self, imgs):
        """Unit-norm patch features."""
        torch, out = self.torch, []
        for i in range(0, len(imgs), self.bsz):
            x = torch.from_numpy(np.stack(imgs[i:i + self.bsz]).transpose(0, 3, 1, 2)).to(self.device, self.dtype) / 127.5 - 1
            with torch.inference_mode():
                out.append(torch.nn.functional.normalize(self.net(pixel_values=x).last_hidden_state.float(), dim=-1))
        return torch.cat(out)

    def scores(self, pool, items, tf):
        """items [(key, image)], tf {key: target features} -> list of S."""
        S = []
        for i in range(0, len(items), self.bsz):
            b = items[i:i + self.bsz]
            f = self.features([x[1] for x in b])
            M = [(1 - tf[b[k][0]].matmul(f[k].T)).clamp(0, 2).cpu().numpy() for k in range(len(b))]
            d = pool.map(emd_job, M, chunksize=4) if pool is not None else [emd_job(m) for m in M]
            S += [2 * np.tanh(-x) + 1 for x in d]
        return S


def rollout_scores(res, S_of, R):
    """Prefix scores -> (F, F0). Unrendered boundaries keep the previous score."""
    F0, F, prev = -1.0, [], -1.0
    for j, im in enumerate(res['imgs']):
        if isinstance(im, str):
            prev = -1.0
        elif im is not None:
            prev = S_of[j]
        F.append(prev)
    return F, F0
