"""SVG table (VFIG-Bench, VFIG-OOD, SVG-Bench Emoji): DreamSim, DINOv2, SSIM, LPIPS, render rate.

  python eval/svg_metrics.py --records RECORDS.json --pred PRED.jsonl --out OUTDIR [--workers 8]

Targets are the reference SVG rendered at long side 512, or the input image resized when there is no reference code.
Outputs are rendered as in training (30 s budget). Image-only outputs are resized to the target size with Lanczos.
"""
import argparse
import os
import shutil
import signal

import numpy as np

import common as C
import svg_figure as F


def _timeout(_s, _f):
    raise TimeoutError()


def svg_item(args):
    """-> (sid, row), or None if the reference cannot be prepared."""
    raw, rec, rd = args
    from ragrpo.trace import svg as S
    if rec.get('gt'):
        f = F.prep_figure(rec)
        if f is None:
            return None
        an = S.score_worker(((raw or '').encode(), f['gt'], f['tgt'], f['w'], f['h'], (f['W0'], f['H0'])))
        tgt, rnd = f['tgt'], (an['render'] if an['ok'] else None)
    else:
        from PIL import Image
        im = Image.open(rec['img']).convert('RGB')
        W0, H0 = im.size
        sz = (rec['w'], rec['h']) if rec.get('w') else (W0, H0)
        tgt = np.asarray(im.resize(sz, Image.LANCZOS))
        signal.signal(signal.SIGALRM, _timeout)
        signal.alarm(30)
        try:
            d = F.render_at_input_size((raw or '').encode(), W0, H0) if raw else None
            rnd = np.asarray(Image.fromarray(np.asarray(d)[..., :3].astype(np.uint8)).resize(sz, Image.LANCZOS)) \
                if d is not None else None
        except Exception:
            rnd = None
        finally:
            signal.alarm(0)
    C.save_png(rd, '_tgt', rec['sid'], tgt)
    if rnd is None:
        return rec['sid'], {'ok': 0, 'lpips': C.LPIPS_FAIL, 'ssim': 0.0}
    C.save_png(rd, 'pred', rec['sid'], rnd)
    lp, ss = C.lpips_ssim(tgt, rnd)
    return rec['sid'], {'ok': 1, 'lpips': lp, 'ssim': ss}


def summary(rows):
    return {'n': len(rows),
            'DreamSim': 100 * (1 - C.mean(rows, 'dreamsim')), 'DINO': 100 * C.mean(rows, 'dino'),
            'SSIM': 100 * C.mean(rows, 'ssim'), 'LPIPS': 100 * C.mean(rows, 'lpips'), 'Render': 100 * C.mean(rows, 'ok')}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--records', required=True)
    ap.add_argument('--pred', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--limit', type=int, default=0, help='score only the first N records (smoke tests)')
    a = ap.parse_args()
    from multiprocessing import Pool
    recs = C.load_records(a.records)
    if a.limit:
        recs = recs[:a.limit]
    preds = C.load_predictions(a.pred)
    rd = os.path.join(a.out, 'renders')
    shutil.rmtree(os.path.join(rd, 'pred'), ignore_errors=True)       # stale renders must not hide failures
    jobs = [(preds.get(r['sid'], ''), r, rd) for r in recs]
    with Pool(a.workers, initializer=C.pool_init) as p:
        rows = {s: r for s, r in (x for x in p.map(svg_item, jobs, chunksize=1) if x)}
    for s, r in C.perceptual(os.path.join(rd, '_tgt'), os.path.join(rd, 'pred')).items():
        if s in rows:
            rows[s].update(dreamsim=r['dreamsim'], dino=r['dino'])
    C.write_json(rows, os.path.join(a.out, 'per_item.json'))
    S = summary(rows)
    C.write_json(S, os.path.join(a.out, 'summary.json'))
    print(' | '.join(f'{k} {v:.1f}' if k != 'n' else f'n {v}' for k, v in S.items()))


if __name__ == '__main__':
    main()
