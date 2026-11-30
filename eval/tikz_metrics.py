"""TikZ table (DaTikZ-v3 test, 519 images): DreamSim, SigLIP, LPIPS, KID, cBLEU, TED, compile rate.

  python eval/tikz_metrics.py score --records RECORDS.json --pred PRED.jsonl --out OUTDIR [--workers 8]
  python eval/tikz_metrics.py build-ngrams TRAIN_CODE_DIR [--out eval/assets/cbleu_shared_ngrams.json]

Needs tectonic ($TECTONIC) and the DeTikZify `detikzify` package directory ($DETIKZIFY_DIR) for cBLEU and TED.
Items whose reference does not compile are not scored. SigLIP, KID, cBLEU and TED follow DeTikZify.
"""
import argparse
import importlib.util
import json
import os
import shutil
import sys

import numpy as np

import common as C

ASSET = os.path.join(C.EVAL_DIR, 'assets', 'cbleu_shared_ngrams.json')
SIGLIP = 'google/siglip-so400m-patch14-384'


# --- renders, LPIPS
def tikz_item(args):
    text, item, rd = args
    from ragrpo.trace import tikz as T
    g = T.gt_worker(item)
    if not g:
        return None
    gt = g['gt']
    a = T.score_worker((text, gt, (item['w'], item['h']))) if text else {'ok': False}
    C.save_png(rd, '_tgt', item['sid'], gt['render'])
    if not a.get('ok'):
        return item['sid'], {'ok': 0, 'lpips': C.LPIPS_FAIL}
    C.save_png(rd, 'pred', item['sid'], a['render'])
    lp, _ss = C.lpips_ssim(gt['render'], a['render'])
    return item['sid'], {'ok': 1, 'lpips': lp}


# --- SigLIP features, KID
def _on_white(img):
    from PIL import Image
    if img.mode == 'RGB':
        return img
    if img.mode != 'RGBA':
        img = img.convert('RGBA')
    bg = Image.new('RGB', img.size, (255, 255, 255))
    bg.paste(img, (0, 0), img)
    return bg


def _expand(img):
    """Trim to the ink and pad to a white square, as DeTikZify does."""
    from PIL import Image, ImageChops, ImageOps
    bg = Image.new(img.mode, img.size, 'white')
    bbox = ImageChops.difference(img, bg).getbbox()
    img = img.crop(bbox) if bbox else img
    s = max(img.size)
    return ImageOps.pad(img, (s, s), color='white', method=Image.Resampling.LANCZOS)


def siglip_features(rd, sids):
    """-> (target, prediction) features, [n, d] float32 in `sids` order."""
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModel
    torch.set_num_threads(int(os.environ.get('EVAL_THREADS', 8)))
    model = AutoModel.from_pretrained(SIGLIP, torch_dtype=torch.bfloat16).eval()
    proc = AutoImageProcessor.from_pretrained(SIGLIP)
    tg = {s: _on_white(Image.open(os.path.join(rd, '_tgt', f'{s}.png'))) for s in sids}
    out = []
    for sub in ('_tgt', 'pred'):
        E = []
        for i in range(0, len(sids), 16):
            ims = []
            for s in sids[i:i + 16]:
                fn = os.path.join(rd, sub, f'{s}.png')
                ims.append(_on_white(Image.open(fn)) if os.path.exists(fn) else Image.new('RGB', tg[s].size, 'white'))
            with torch.inference_mode():
                x = proc(images=[_expand(im) for im in ims], return_tensors='pt')['pixel_values'].to(torch.bfloat16)
                E.append(model.get_image_features(pixel_values=x).float().numpy())
        out.append(np.concatenate(E))
    return out[0], out[1]


def cosine(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))


class KID:
    """torchmetrics KID (polynomial kernel) on fixed features, x10^3."""

    def __init__(self, R, F, subsets=100, size=50, seed=0):
        R, F = R.astype(np.float64), F.astype(np.float64)
        d = R.shape[1]
        k = lambda X, Y: (X @ Y.T / d + 1.0) ** 3
        self.Krr, self.Kff, self.Krf = k(R, R), k(F, F), k(R, F)
        self.subsets, self.size, self.seed = subsets, size, seed

    def __call__(self, ix, subsets=None, rng=None):
        rng = rng or np.random.RandomState(self.seed)
        m = min(self.size, len(ix))
        out = []
        for _ in range(subsets or self.subsets):
            r = ix[rng.permutation(len(ix))[:m]]
            f = ix[rng.permutation(len(ix))[:m]]
            kxx = self.Krr[np.ix_(r, r)]; kyy = self.Kff[np.ix_(f, f)]; kxy = self.Krf[np.ix_(r, f)]
            out.append((kxx.sum() - np.trace(kxx) + kyy.sum() - np.trace(kyy)) / (m * (m - 1)) - 2 * kxy.sum() / (m * m))
        return 1e3 * float(np.mean(out))


# --- cBLEU, TED
def _dtz(name):
    """Load a module of DeTikZify's evaluate package from source."""
    d = os.environ.get('DETIKZIFY_DIR')
    if not d:
        sys.exit('set DETIKZIFY_DIR to the detikzify package directory of the DeTikZify repository')
    spec = importlib.util.spec_from_file_location(f'dtz_{name}', os.path.join(d, 'evaluate', f'{name}.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_CB = {}


def _cbleu():
    if 'o' not in _CB:
        m = _dtz('crystalbleu')
        o = m.CrystalBLEU(corpus=[], k=500, n=4, use_cache=False)
        J = json.load(open(ASSET))
        o.__dict__['trivially_shared_ngrams'] = {tuple(g): c for g, c in J['ngrams']}
        _CB['o'], _CB['m'] = o, m
        _CB['eed'] = _dtz('eed').TexEditDistance()
    return _CB['o']


_EED_JIT = []


def eed_fast(hyp, ref, alpha=2.0, rho=0.3, deletion=0.2, insertion=1.0):
    """numba port of torchmetrics' _eed_function (used by TexEditDistance). Results are identical."""
    if not _EED_JIT:
        import numba

        @numba.njit(cache=False)
        def _k(h, r, alpha, rho, deletion, insertion):
            m = h.shape[0]
            visits = np.full(m + 1, -1, np.int64)
            row = np.ones(m + 1); row[0] = 0.0
            nxt = np.empty(m + 1)
            for w in range(r.shape[0]):
                for i in range(m + 1):
                    if i > 0:
                        d = 0.0 if h[i - 1] == r[w] else 1.0
                        a_ = nxt[i - 1] + deletion
                        b_ = row[i - 1] + d
                        c_ = row[i] + insertion
                        v = a_
                        if b_ < v:
                            v = b_
                        if c_ < v:
                            v = c_
                        nxt[i] = v
                    else:
                        nxt[i] = row[i] + 1.0
                mi = 0
                for i in range(1, m + 1):
                    if nxt[i] < nxt[mi]:
                        mi = i
                visits[mi] += 1
                if r[w] == 32:
                    jump = alpha + nxt[mi]
                    for i in range(m + 1):
                        if jump < nxt[i]:
                            nxt[i] = jump
                tmp = row; row = nxt; nxt = tmp
            cov = 0.0
            for i in range(m + 1):
                cov += visits[i] if visits[i] >= 0 else 1
            cov *= rho
            return min(1.0, (row[m] + cov) / (float(r.shape[0]) + cov))
        _EED_JIT.append(_k)
    u = lambda t: np.frombuffer(t.encode('utf-32-le'), dtype=np.uint32).astype(np.int64)
    return float(_EED_JIT[0](u(hyp), u(ref), alpha, rho, deletion, insertion))


def code_item(args):
    """-> cBLEU sufficient statistics and TED. A failed program is passed as ''."""
    sid, hyp, ref = args
    import crystalbleu as CBm
    o = _cbleu()
    ht, rt = o._tokenize(hyp), o._tokenize(ref)
    st = []
    for k in range(1, 5):
        p = CBm.modified_precision([rt], ht, k, ignoring=o.trivially_shared_ngrams)
        st += [p.numerator, p.denominator]
    ph, pr = _CB['eed']._preprocess_sentences([hyp], [[ref]], 'en')
    return sid, {'cb': st + [len(ht), len(rt)], 'ted': 100.0 * eed_fast(ph[0], pr[0][0])}


def bleu_from_stats(S):
    """S is [n, 10] = (num_k, den_k) for k = 1..4, hyp length, ref length. Returns corpus BLEU."""
    s = np.asarray(S, float).sum(0)
    if s[0] == 0:
        return 0.0
    hyp, ref = s[8], s[9]
    bp = 1.0 if hyp > ref else (0.0 if hyp == 0 else float(np.exp(1 - ref / hyp)))
    lp = [np.log(s[2 * k] / s[2 * k + 1]) if s[2 * k] > 0 else np.log(sys.float_info.min) for k in range(4)]
    return float(bp * np.exp(np.mean(lp)))


# --- main
def score(a):
    from multiprocessing import Pool
    recs = C.load_records(a.records)
    if a.limit:
        recs = recs[:a.limit]
    preds = C.load_predictions(a.pred)
    rd = os.path.join(a.out, 'renders')
    shutil.rmtree(os.path.join(rd, 'pred'), ignore_errors=True)
    with Pool(a.workers, initializer=C.pool_init) as p:
        rows = {s: r for s, r in (x for x in p.map(tikz_item, [(preds.get(r['sid'], ''), r, rd) for r in recs], chunksize=1) if x)}
    sids = sorted(rows)
    for s, r in C.perceptual(os.path.join(rd, '_tgt'), os.path.join(rd, 'pred'), want_dino=False).items():
        if s in rows:
            rows[s]['dreamsim'] = r['dreamsim']
    Ft, Fp = siglip_features(rd, sids)
    for i, s in enumerate(sids):
        rows[s]['siglip'] = cosine(Fp[i], Ft[i])
    np.savez(os.path.join(a.out, 'siglip.npz'), sids=np.array(sids), tgt=Ft, pred=Fp)
    # failed programs are scored as empty programs
    code = {r['sid']: r.get('code') or '' for r in recs}
    jobs = [(s, preds.get(s, '') if rows[s]['ok'] else '', code[s]) for s in sids]
    jobs.sort(key=lambda j: -len(j[1]) - len(j[2]))                 # longest first (TED is quadratic)
    _cbleu()                                                         # load before forking
    with Pool(a.workers, initializer=C.pool_init) as p:
        for s, r in p.map(code_item, jobs, chunksize=1):
            rows[s].update(r)
    C.write_json(rows, os.path.join(a.out, 'per_item.json'))
    S = {'n': len(rows), 'DreamSim': 100 * (1 - C.mean(rows, 'dreamsim')), 'SigLIP': 100 * C.mean(rows, 'siglip'),
         'LPIPS': 100 * C.mean(rows, 'lpips'), 'KID': KID(Ft, Fp)(np.arange(len(sids))),
         'cBLEU': 100 * bleu_from_stats([rows[s]['cb'] for s in sids]), 'TED': C.mean(rows, 'ted'),
         'Compile': 100 * C.mean(rows, 'ok')}
    C.write_json(S, os.path.join(a.out, 'summary.json'))
    print(' | '.join(f'{k} {v:.2f}' if k != 'n' else f'n {v}' for k, v in S.items()))


# --- cBLEU shared n-grams from the train split
def _ngram_pass(args):
    """Count order-o grams in one shard (cand None) or count candidates with their first position."""
    f, o, thr, cand = args
    from collections import Counter
    m = _dtz('crystalbleu')
    cb = m.CrystalBLEU(corpus=[], k=500, n=4, use_cache=False)
    if cand is None:
        c = Counter()
        for tex in json.load(open(f)):
            c.update(m.ngrams(cb._tokenize(tex), o))
        return {g: v for g, v in c.items() if v >= thr}
    out = {}
    for pi, tex in enumerate(json.load(open(f))):
        for j, g in enumerate(m.ngrams(cb._tokenize(tex), o)):
            if g in cand:
                if g in out:
                    out[g][0] += 1
                else:
                    out[g] = [1, (pi, j)]
    return out


def build_ngrams(train_dir, out, workers=8):
    """Top 500 1-4-grams of the DaTikZ-v3 train code, same as CrystalBLEU's most_common(500) but in bounded memory.

    TRAIN_DIR holds the `code` column as JSON lists, one file per shard. Ties are broken in DeTikZify's order."""
    from collections import Counter
    from multiprocessing import Pool
    fs = [os.path.join(train_dir, f) for f in sorted(os.listdir(train_dir))]
    with Pool(workers, maxtasksperchild=1) as P:
        s0 = Counter()
        for c in P.map(_ngram_pass, [(fs[0], k, 1, None) for k in range(1, 5)]):
            s0.update(c)
        c0 = s0.most_common(500)[-1][1]
        del s0
        thr = max(1, c0 // len(fs))
        cand = set()
        for c in P.imap(_ngram_pass, [(f, k, thr, None) for k in range(1, 5) for f in fs]):
            cand |= set(c)
        tot = {}
        jobs = [(f, k, 0, cand) for k in range(1, 5) for f in fs]
        for (f, k, _t, _c), c in zip(jobs, P.imap(_ngram_pass, jobs)):
            for g, (n, pos) in c.items():
                if g in tot:
                    tot[g][0] += n
                else:
                    tot[g] = [n, (k, fs.index(f)) + pos]
    top = sorted(tot.items(), key=lambda kv: (-kv[1][0], kv[1][1]))[:500]
    assert top[-1][1][0] >= c0
    C.write_json({'about': 'CrystalBLEU trivially shared n-grams of the DaTikZ-v3 train code (k = 500, n = 4)',
                  'ngrams': [[list(g), v[0]] for g, v in top]}, out)
    print('wrote', out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('score')
    s.add_argument('--records', required=True)
    s.add_argument('--pred', required=True)
    s.add_argument('--out', required=True)
    s.add_argument('--workers', type=int, default=8)
    s.add_argument('--limit', type=int, default=0)
    b = sub.add_parser('build-ngrams')
    b.add_argument('train_dir')
    b.add_argument('--out', default=ASSET)
    b.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    if a.cmd == 'score':
        score(a)
    else:
        build_ngrams(a.train_dir, a.out, a.workers)


if __name__ == '__main__':
    main()
