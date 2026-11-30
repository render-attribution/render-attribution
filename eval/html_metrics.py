"""HTML table (Design2Code, 484 pages): DreamSim and the official Design2Code scores.

  python eval/html_metrics.py --records RECORDS.json --pred PRED.jsonl --out OUTDIR --d2c-repo DESIGN2CODE_CHECKOUT [--jobs 8]

DreamSim compares the official screenshots of reference and prediction and is reported as 100 (1 - d).
"""
import argparse
import os

import common as C
import d2c_official as D2C

KEYS = [('block', 'Block'), ('text', 'Text'), ('position', 'Position'), ('color', 'Color'), ('clip', 'CLIP')]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--records', required=True)
    ap.add_argument('--pred', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--d2c-repo', default=os.environ.get('D2C_REPO'))
    ap.add_argument('--jobs', type=int, default=8)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    if not a.d2c_repo:
        ap.error('pass --d2c-repo or set D2C_REPO to a checkout of github.com/NoviScl/Design2Code')
    recs = C.load_records(a.records)
    if a.limit:
        recs = recs[:a.limit]
    S = D2C.run(recs, {'pred': C.load_predictions(a.pred)}, a.out, a.d2c_repo, a.jobs)['pred']
    rows = {s: dict(v) for s, v in S.items()}
    for s, r in C.perceptual(os.path.join(a.out, 'ref'), os.path.join(a.out, 'pred'), want_dino=False).items():
        if s in rows:
            rows[s]['dreamsim'] = r['dreamsim']
    C.write_json(rows, os.path.join(a.out, 'per_item.json'))
    summ = {'n': len(rows), 'DreamSim': 100 * (1 - C.mean(rows, 'dreamsim'))}
    summ.update({lab: 100 * C.mean(rows, k) for k, lab in KEYS})
    C.write_json(summ, os.path.join(a.out, 'summary.json'))
    print(' | '.join(f'{k} {v:.1f}' if k != 'n' else f'n {v}' for k, v in summ.items()))


if __name__ == '__main__':
    main()
