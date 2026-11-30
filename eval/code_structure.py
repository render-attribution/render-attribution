"""Code table (VFIG-Bench, SVG): structure kept (shared fill, groups, containment) and edit cost (all, unseen).

  python eval/code_structure.py rel   --records RECORDS.json --out DIR NAME=PRED.jsonl [NAME=PRED.jsonl ...] [--workers 4]
  python eval/code_structure.py vec   --records RECORDS.json --out DIR NAME=PRED.jsonl [...] [--workers 4] [--deadline 900]
  python eval/code_structure.py table --out DIR [--systems NAME,NAME,...] [--ref NAME]

`table` compares all systems on the common item set only, as in the paper. Edit cost uses VEC with tolerance 0.03
of the diagonal. "unseen" = delete, scale and restyle, which no reward covers. Values are x100.
Each job runs in a fresh process because cairo text rendering depends on earlier renders. CPU only.
"""
import argparse
import json
import multiprocessing as mp
import os
import time

os.environ['OMP_NUM_THREADS'] = '1'
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import numpy as np  # noqa: E402

import common as C  # noqa: E402

FAMS = ['T_move', 'T_recol', 'H1_del', 'H3_scale', 'H4_style', 'C_label', 'C_recol1']
UNSEEN = ['H1_del', 'H3_scale', 'H4_style']
BAD = ('unmapped', 'unrendered', 'error')


def _systems(args):
    return {nm: C.load_predictions(fp) for nm, fp in (a.split('=', 1) for a in args)}


def _gt_records(path):
    return [r for r in C.load_records(path) if r.get('gt') not in (None, 'None')]


# --- structure kept (Rel-SR, shared fill)
def _rel_job(args):
    import relsr_svg
    return relsr_svg.job(args)


def cmd_rel(a):
    progs = _systems(a.progs)
    recs = _gt_records(a.records)
    jobs = [(r, nm, P.get(r['sid'], '')) for r in recs for nm, P in progs.items()]
    out = os.path.join(a.out, 'rel_rows.jsonl')
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    with mp.get_context('fork').Pool(min(4, a.workers), maxtasksperchild=1) as pool, open(out, 'a') as fo:
        for i, x in enumerate(pool.imap(_rel_job, jobs, chunksize=1)):
            fo.write(json.dumps(x, sort_keys=True, default=lambda o: o.item() if hasattr(o, 'item') else str(o)) + '\n')
            fo.flush()
            if (i + 1) % 50 == 0:
                print(f'rel: {i + 1}/{len(jobs)} jobs, {time.time() - t0:.0f} s', flush=True)
    print('wrote', out)


def load_rel(d):
    """-> {sid: {name: program row}}."""
    M = {}
    for line in open(os.path.join(d, 'rel_rows.jsonl')):
        x = json.loads(line)
        if 'progs' in x:
            M.setdefault(x['sid'], {}).update(x['progs'])
    return M


# --- edit cost (VEC)
def _vec_child(conn, rec, programs, opts):
    job_sid = rec['sid']
    try:
        try:
            import resource                              # hard cap, the parent also enforces max_rss_mb
            resource.setrlimit(resource.RLIMIT_AS, (12 << 30, 12 << 30))
        except Exception:
            pass
        import vec_svg as V
        rec = dict(rec, sid=job_sid.split('||')[0])       # the real sid seeds the intents
        res = V.score_programs(rec, programs, rel=opts['rel'])
        res['sid'] = job_sid
        conn.send(json.dumps(res, default=_js))
    except Exception as ex:
        import traceback
        conn.send(json.dumps({'sid': job_sid, 'error': repr(ex)[:300], 'tb': traceback.format_exc()[-1500:]}))


def _js(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    return str(o)


def _rss_mb(pid):
    try:
        with open('/proc/%d/status' % pid) as f:
            for line in f:
                if line.startswith('VmRSS:'):
                    return int(line.split()[1]) / 1024.0
    except Exception:
        pass
    return 0.0


def run_jobs(jobs, out_path, workers=4, deadline=900, max_rss_mb=2000):
    """One forked process per job, killed on timeout or memory limit. Killed jobs are written as error lines."""
    ctx = mp.get_context('fork')
    pending, running = list(jobs), {}
    n_done, t_start = 0, time.time()
    with open(out_path, 'a') as fo:
        while pending or running:
            while pending and len(running) < workers:
                rec, payload, opts = pending.pop(0)
                a, b = ctx.Pipe(False)
                p = ctx.Process(target=_vec_child, args=(b, rec, payload, opts), daemon=True)
                p.start()
                b.close()
                running[p] = (rec, a, time.time())
            time.sleep(0.2)
            for p, (rec, a, t0) in list(running.items()):
                line = None
                try:
                    if a.poll():
                        line = a.recv()
                except (EOFError, OSError):
                    line = json.dumps({'sid': rec['sid'], 'error': 'child_died'})
                if line is None and not p.is_alive():
                    line = json.dumps({'sid': rec['sid'], 'error': 'child_died', 'exitcode': p.exitcode})
                if line is None and time.time() - t0 > deadline:
                    p.kill()
                    line = json.dumps({'sid': rec['sid'], 'error': 'timeout', 'deadline': deadline})
                if line is None and max_rss_mb and _rss_mb(p.pid) > max_rss_mb:
                    p.kill()
                    line = json.dumps({'sid': rec['sid'], 'error': 'rss_limit', 'max_rss_mb': max_rss_mb})
                if line is not None:
                    fo.write(line + '\n')
                    fo.flush()
                    p.join(timeout=5)
                    if p.is_alive():
                        p.kill()
                        p.join(timeout=5)
                    a.close()
                    del running[p]
                    n_done += 1
                    print('[%d/%d] %s %.0fs' % (n_done, n_done + len(pending) + len(running), rec['sid'][-40:],
                                                time.time() - t_start), flush=True)


def cmd_vec(a):
    progs = _systems(a.progs)
    recs = _gt_records(a.records)
    jobs = []
    for r in recs:
        pr = {'gt': (open(r['gt']).read(), 'gt')}              # reference keeps its own viewBox
        for nm, P in progs.items():
            pr[nm] = (P.get(r['sid'], ''), 'out')             # outputs use the image size as viewBox
        for nm, prog in pr.items():
            jobs.append((dict(r, sid=r['sid'] + '||' + nm), {nm: prog}, {'rel': a.rel}))
    os.makedirs(a.out, exist_ok=True)
    out = os.path.join(a.out, 'vec_jobs.jsonl')
    run_jobs(jobs, out, a.workers, a.deadline, float(os.environ.get('VEC_MAX_RSS_MB', 2000)))
    print('wrote', out)


def load_vec(d):
    """-> {sid: {name: {intent id: (status, cost)}, '_mem': {intent id: n members}}}."""
    M = {}
    for line in open(os.path.join(d, 'vec_jobs.jsonl')):
        try:
            x = json.loads(line)
        except Exception:
            continue
        sid = x['sid'].partition('||')[0]
        m = M.setdefault(sid, {'_mem': {}})
        for name, pr in (x.get('progs') or {}).items():
            m[name] = {r['id']: (r['status'], r.get('cost')) for r in pr['rows']}
        for it in x.get('intents') or []:
            m['_mem'][it['id']] = len(it['mem'])
    return M


def vec_one(st, cg):
    """min(1, reference cost / system cost), or 0 if the system cannot do the edit."""
    return min(1.0, cg / st[1]) if st[0] == 'ok' else 0.0


# --- table
def unify(code, vec, names):
    """Per-metric means on the item set that every system can be scored on."""
    out = {}
    for typ in ('group', 'contain'):
        per = {n: [] for n in names}
        nfig = 0
        for sid, d in code.items():
            if not all(n in d and d[n].get('rel') for n in names):
                continue
            L = [d[n]['rel'][typ] for n in names]
            k = len(L[0])
            if any(len(z) != k for z in L):
                continue
            used = 0
            for i in range(k):
                if all(z[i][0] == 1 for z in L):
                    for n, z in zip(names, L):
                        per[n].append((sid, z[i][1]))
                    used = 1
            nfig += used
        out[typ] = {'n': len(per[names[0]]), 'figs': nfig, '_per': per}
    per = {n: [] for n in names}
    for sid, d in code.items():
        vals = [((d.get(n) or {}).get('pur') or {}).get('fill', {}).get('shared') for n in names]
        if all(v is not None for v in vals):
            for n, v in zip(names, vals):
                per[n].append((sid, v))
    out['shared_fill'] = {'n': len(per[names[0]]), 'figs': len(per[names[0]]), '_per': per}
    for key, fams in (('edit_all', FAMS), ('edit_unseen', UNSEEN)):
        per = {n: [] for n in names}
        figs = set()
        for sid, m in vec.items():
            if 'gt' not in m or not all(n in m for n in names):
                continue
            for iid, (st, cg) in m['gt'].items():
                if iid.split('#')[0] not in fams or st != 'ok':
                    continue
                rs = [m[n].get(iid) for n in names]
                if any(r is None or r[0] in BAD for r in rs):
                    continue
                for n, r in zip(names, rs):
                    per[n].append((sid, vec_one(r, cg)))
                figs.add(sid)
        out[key] = {'n': len(per[names[0]]), 'figs': len(figs), '_per': per}
    for v in out.values():
        for n in names:
            v[n] = float(np.mean([x for _, x in v['_per'][n]])) if v['_per'][n] else float('nan')
    return out


def boot(per_a, per_b, n=2000):
    """a minus b, bootstrap over figures."""
    f = {}
    for (s, x), (_, y) in zip(per_a, per_b):
        z = f.setdefault(s, [0.0, 0])
        z[0] += x - y
        z[1] += 1
    S = np.array([v[0] for v in f.values()])
    Cn = np.array([v[1] for v in f.values()])
    idx = np.random.RandomState(0).randint(0, len(S), (n, len(S)))
    bs = S[idx].sum(1) / np.maximum(Cn[idx].sum(1), 1)
    return S.sum() / Cn.sum(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


LABEL = {'shared_fill': 'shared fill', 'group': 'groups', 'contain': 'containment', 'edit_all': 'edit cost, all',
         'edit_unseen': 'edit cost, unseen'}


def cmd_table(a):
    code, vec = load_rel(a.out), load_vec(a.out)
    names = a.systems.split(',') if a.systems else sorted({n for d in code.values() for n in d})
    T = unify(code, vec, names)
    keys = ['shared_fill', 'group', 'contain', 'edit_all', 'edit_unseen']
    print('| system | ' + ' | '.join(f'{LABEL[k]} (n={T[k]["n"]}, figs={T[k]["figs"]})' for k in keys) + ' |')
    print('|---|' + '---|' * len(keys))
    for n in names:
        print(f'| {n} | ' + ' | '.join(f'{100 * T[k][n]:.1f}' for k in keys) + ' |')
    if a.ref:
        print(f'\npaired differences, system - {a.ref} (x100, 95% CI over figures):')
        for n in names:
            if n == a.ref:
                continue
            cells = []
            for k in keys:
                m, lo, hi = boot(T[k]['_per'][n], T[k]['_per'][a.ref])
                cells.append(f'{LABEL[k]} {100 * m:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]' + ('*' if lo > 0 or hi < 0 else ''))
            print(f'- {n}: ' + '; '.join(cells))
    C.write_json({k: {kk: vv for kk, vv in v.items() if kk != '_per'} for k, v in T.items()}, os.path.join(a.out, 'table.json'))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    for nm in ('rel', 'vec'):
        s = sub.add_parser(nm)
        s.add_argument('--records', required=True)
        s.add_argument('--out', required=True)
        s.add_argument('--workers', type=int, default=4)
        s.add_argument('progs', nargs='+', metavar='NAME=PRED.jsonl')
        if nm == 'vec':
            s.add_argument('--rel', type=float, default=0.03, help='matching tolerance (fraction of the diagonal)')
            s.add_argument('--deadline', type=int, default=900, help='seconds per (figure, program) job')
    t = sub.add_parser('table')
    t.add_argument('--out', required=True)
    t.add_argument('--systems', help='comma-separated system names (default: all, sorted)')
    t.add_argument('--ref', help='also print every system minus this one with a bootstrap interval')
    a = ap.parse_args()
    {'rel': cmd_rel, 'vec': cmd_vec, 'table': cmd_table}[a.cmd](a)


if __name__ == '__main__':
    main()
