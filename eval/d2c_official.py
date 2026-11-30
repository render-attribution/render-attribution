"""Official Design2Code scores (Block, Text, Position, Color, CLIP) of HTML predictions. CPU only.

Runs visual_eval_v3_multi from a checkout of github.com/NoviScl/Design2Code (--d2c-repo or $D2C_REPO).
Apply eval/assets/design2code_indent_fix.patch (whitespace only) to that checkout first.
An empty prediction becomes a blank page and is scored, not dropped. Output goes to OUTDIR/scores.json.
"""
import json
import os
import shutil
import sys
import time

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ.setdefault('OMP_NUM_THREADS', '1')
import common  # noqa: E402  (fonts, repo root on sys.path)


def extract_html(text):
    from ragrpo.trace import html as H
    code, _off = H.extract_code(text or '')
    return code or ''


def _page_job(args):
    pred_list, original = args
    import torch
    torch.set_num_threads(1)
    from metrics.visual_score import visual_eval_v3_multi
    try:
        return visual_eval_v3_multi([pred_list, original])
    except Exception as e:          # record the error and go on
        return {'error': repr(e)[:300]}


def run(records, preds, out, d2c_repo, jobs=8):
    """preds is {NAME: {sid: reply}}. Returns {NAME: {sid: scores}} and writes OUTDIR/scores.json."""
    out = os.path.abspath(out)
    d2c_repo = os.path.abspath(d2c_repo)
    pkg = os.path.join(d2c_repo, 'Design2Code')
    for p in (d2c_repo, pkg):
        if p not in sys.path:
            sys.path.insert(0, p)
    os.environ['PYTHONPATH'] = os.pathsep.join([d2c_repo, pkg] + [p for p in os.environ.get('PYTHONPATH', '').split(os.pathsep) if p])
    shim = os.path.join(out, 'bin')
    os.makedirs(shim, exist_ok=True)
    if not os.path.exists(os.path.join(shim, 'python3')):
        os.symlink(sys.executable, os.path.join(shim, 'python3'))
    os.environ['PATH'] = shim + os.pathsep + os.environ['PATH']
    ref = {r['sid']: r['ref_html'] for r in records}
    sids = sorted(ref, key=lambda s: (len(s), s))
    os.makedirs(os.path.join(out, 'ref'), exist_ok=True)
    inputs = []
    for s in sids:
        dst = os.path.join(out, 'ref', f'{s}.html')
        shutil.copy(ref[s], dst)
        lst = []
        for nm, P in preds.items():
            os.makedirs(os.path.join(out, nm), exist_ok=True)
            p = os.path.join(out, nm, f'{s}.html')
            png = p[:-5] + '.png'
            if os.path.exists(png):
                os.remove(png)
            with open(p, 'w', encoding='utf-8') as f:
                f.write(extract_html(P.get(s, '')))
            lst.append(p)
        inputs.append((lst, dst))
    rick = os.path.join(pkg, 'prompting', 'rick.jpg')        # placeholder image used by the pages
    for d in ['ref'] + list(preds):
        shutil.copy(rick, os.path.join(out, d, 'rick.jpg'))
    import clip
    clip.load('ViT-B/32', device='cpu')                    # download the checkpoint once
    cwd = os.getcwd()
    os.chdir(pkg)                                           # visual_score runs 'python3 metrics/screenshot_single.py'
    from joblib import Parallel, delayed
    t0 = time.time()
    try:
        res = Parallel(n_jobs=min(jobs, 8))(delayed(_page_job)(x) for x in inputs)
    finally:
        os.chdir(cwd)
    S = {nm: {} for nm in preds}
    errs = []
    for s, r in zip(sids, res):
        if isinstance(r, dict) or not r:
            errs.append((s, r))
            continue
        for nm, (_m, final, multi) in zip(preds, r):
            S[nm][s] = dict(final=float(final), block=float(multi[0]), text=float(multi[1]), position=float(multi[2]),
                            color=float(multi[3]), clip=float(multi[4]))
    common.write_json(S, os.path.join(out, 'scores.json'))
    print(f'Design2Code: {len(sids)} pages, {time.time() - t0:.0f} s, errors {len(errs)}', flush=True)
    for s, r in errs:
        print('  error', s, r)
    return S
