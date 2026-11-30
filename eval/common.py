"""Shared helpers for the scorers: input loading, fonts, pixel and perceptual metrics.

Records are a JSON list of dicts with `sid`. Predictions are JSONL lines {"id": sid, "prediction": reply}.
A missing or failed program is scored as a failure, never dropped. It gets LPIPS 0.733, SSIM 0,
a blank white page for the feature metrics, and an empty program for cBLEU and TED.
"""
import json
import os
import sys

import numpy as np

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(EVAL_DIR)
if REPO not in sys.path:
    sys.path.insert(0, REPO)

# Paper SVG / HTML scores use system fonts only. Must be set before cairo / Chromium start.
_FONTS = os.path.join(REPO, 'assets', 'fonts_score.conf')
if 'FONTCONFIG_FILE' not in os.environ and os.path.exists(_FONTS):
    os.environ['FONTCONFIG_FILE'] = _FONTS

LPIPS_FAIL = 0.733                    # LPIPS assigned to a failed program


# ------------------------------------------------------------------------------------------------ inputs
def load_records(path):
    """Load records. Relative file paths are resolved against the records file."""
    base = os.path.dirname(os.path.abspath(path))
    recs = json.load(open(path))
    for r in recs:
        for k in ('img', 'gt', 'tgt', 'ref_html'):
            v = r.get(k)
            if isinstance(v, str) and v and not os.path.isabs(v):
                r[k] = os.path.join(base, v)
    return recs


def load_predictions(path):
    out = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                x = json.loads(line)
                out[str(x['id'])] = x.get('prediction') or ''
    return out


def write_json(obj, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(obj, f, indent=1)


# ------------------------------------------------------------------------------------------------ renders on disk
def save_png(render_dir, sub, sid, img):
    """Save RENDER_DIR/SUB/SID.png. None (failed render) writes nothing."""
    if img is None:
        return
    from PIL import Image
    fn = os.path.join(render_dir, sub, f'{sid}.png')
    os.makedirs(os.path.dirname(fn), exist_ok=True)
    Image.fromarray(np.asarray(img)[..., :3].astype(np.uint8)).save(fn)


def png_sids(d):
    return sorted(f[:-4] for f in os.listdir(d) if f.endswith('.png'))


# ------------------------------------------------------------------------------------------------ pixel metrics
_LPIPS = []


def lpips_ssim(tgt, rnd):
    """LPIPS-Alex and grey-level SSIM (data range 255) of two same-size RGB uint8 images."""
    import torch
    from skimage.metrics import structural_similarity
    if not _LPIPS:
        import lpips
        torch.set_num_threads(1)
        _LPIPS.append(lpips.LPIPS(net='alex', verbose=False).eval())
    a = np.asarray(tgt)[..., :3].astype(np.uint8)
    b = np.asarray(rnd)[..., :3].astype(np.uint8)
    T = lambda x: torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))[None]).float() / 127.5 - 1
    with torch.no_grad():
        lp = float(_LPIPS[0](T(a), T(b)))
    ss = float(structural_similarity(a.mean(-1), b.mean(-1), data_range=255))
    return lp, ss


def pool_init():
    import torch
    torch.set_num_threads(1)


# ------------------------------------------------------------------------------------------------ perceptual metrics
def perceptual(tgt_dir, pred_dir, want_dino=True, cache_dir=None):
    """DreamSim distance and DINOv2-base CLS cosine per target PNG -> {sid: {'dreamsim', 'dino', 'fail'}}.

    A missing prediction PNG is a blank white page of the target size."""
    import torch
    from PIL import Image
    from dreamsim import dreamsim
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    cache_dir = cache_dir or os.environ.get('DREAMSIM_CACHE', os.path.expanduser('~/.cache/dreamsim'))
    ds, pre = dreamsim(pretrained=True, cache_dir=cache_dir, device=dev)
    if want_dino:
        from transformers import AutoImageProcessor, AutoModel
        dp = AutoImageProcessor.from_pretrained('facebook/dinov2-base')
        dm = AutoModel.from_pretrained('facebook/dinov2-base').to(dev).eval()

        @torch.no_grad()
        def dino(ims):
            x = dp(images=ims, return_tensors='pt')['pixel_values'].to(dev)
            return torch.nn.functional.normalize(dm(pixel_values=x).last_hidden_state[:, 0], dim=-1)
    sids = png_sids(tgt_dir)
    tg = {s: Image.open(os.path.join(tgt_dir, f'{s}.png')).convert('RGB') for s in sids}
    tE = {}
    if want_dino:
        for i in range(0, len(sids), 32):
            for s, v in zip(sids[i:i + 32], dino([tg[s] for s in sids[i:i + 32]])):
                tE[s] = v
    R = {}
    for i in range(0, len(sids), 16):
        ch = sids[i:i + 16]
        ims, fail = [], []
        for s in ch:
            fn = os.path.join(pred_dir, f'{s}.png')
            ok = os.path.exists(fn)
            ims.append(Image.open(fn).convert('RGB') if ok else Image.new('RGB', tg[s].size, 'white'))
            fail.append(0 if ok else 1)
        with torch.no_grad():
            a = torch.cat([pre(tg[s]) for s in ch]).to(dev)
            b = torch.cat([pre(im) for im in ims]).to(dev)
            d = ds(a, b).flatten().float().cpu().numpy()
        e = dino(ims) if want_dino else [None] * len(ch)
        for s, dv, ev, fl in zip(ch, d, e, fail):
            R[s] = {'dreamsim': float(dv), 'fail': fl}
            if want_dino:
                R[s]['dino'] = float((ev * tE[s]).sum())
    return R


# ------------------------------------------------------------------------------------------------ reporting
def mean(rows, k):
    v = [r[k] for r in rows.values() if r.get(k) is not None]
    return float(np.mean(v)) if v else float('nan')
