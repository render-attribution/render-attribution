"""Trainer hook for the IR4RL baseline (TikZ): Self-Sim outcome reward + alpha * A^proc per token.

The trainer scores rollouts with `native_score_job`, calls `ir4rl_prefix` after scoring, and calls
`add_process_advantage` after the GRPO advantages and failure mask.
"""
import time

import numpy as np

try:
    from . import selfsim as SS
    from . import credit as IRC
except ImportError:          # imported as top-level modules
    import selfsim as SS
    import credit as IRC

_MODEL = {}


def native_score_job(args):
    """Pool worker that renders one program without attribution."""
    from ragrpo.trace import tikz as TL
    text, size = args[:2]
    try:
        return TL.analyse(text, size, want_ids=False)
    except Exception as e:
        return {'ok': False, 'why': 'exc:' + type(e).__name__, 'elems': []}


def _outs(g):
    return g['outs'] if isinstance(g, dict) else g


def ir4rl_prefix(figs, gens, pool, token_starts, alpha=IRC.ALPHA, lam=IRC.LAM, model=None, device='cuda'):
    """Set o['R'] (Self-Sim) and o['P'] = alpha * A^proc per token. Returns stats for the step log."""
    if model is None:
        if 'm' not in _MODEL:
            _MODEL['m'] = SS.SelfSim(device)
        model = _MODEL['m']
    t0 = time.time()
    tj = [(fi, oi) for fi, g in enumerate(gens) for oi, o in enumerate(_outs(g)) if not o.get('skip') and o['ids']]
    res = pool.map(SS.prefix_job, [(_outs(gens[fi])[oi]['text'], bool(_outs(gens[fi])[oi]['an']['ok'])) for fi, oi in tj],
                   chunksize=1)
    t_render = time.time() - t0
    tf = dict(enumerate(model.features([SS.pre(f['tgt']) for f in figs])))
    items, where = [], []
    for n, ((fi, oi), r) in enumerate(zip(tj, res)):
        if r['final'] is not None:
            items.append((fi, r['final']))
            where.append((n, -1))
        for j, im in enumerate(r['imgs']):
            if im is not None and not isinstance(im, str):
                items.append((fi, im))
                where.append((n, j))
    vals = model.scores(pool, items, tf)
    S_of = [{} for _ in res]
    for (n, j), v in zip(where, vals):
        S_of[n][j] = v
    for g in gens:
        for o in _outs(g):
            o['R'] = -1.0                      # paper rule for blank / malformed
    absP, outc = [], []
    for n, ((fi, oi), r) in enumerate(zip(tj, res)):
        o = _outs(gens[fi])[oi]
        R = S_of[n].get(-1, -1.0) if o['an']['ok'] else -1.0
        o['R'] = R
        outc.append(R)
        F, F0 = SS.rollout_scores(r, S_of[n], R)
        st, ln = token_starts(o['ids'])
        P, _dl, _bt = IRC.rollout_credit(st, ln, r['cuts'], F, F0, R, lam)
        o['P'] = alpha * P
        absP.append(float(np.abs(o['P']).mean()))
    return {'t_ir4rl': round(time.time() - t0, 1), 't_ir_render': round(t_render, 1),
            'ir_cpu': round(sum(r['cpu'] for r in res), 1),
            'ir_renders': float(np.mean([r['n_render'] for r in res])) if res else 0.0,
            'ir_fail': sum(r['n_fail'] for r in res), 'ir_blank': sum(r['n_blank'] for r in res),
            'ir_fixed': float(np.mean([r['fixed'] for r in res])) if res else 0.0,
            'ir_absP': float(np.mean(absP)) if absP else None, 'ir_S': float(np.mean(outc)) if outc else None}


def add_process_advantage(outs, A):
    """A_t = GRPO token advantage + alpha * A^proc_t, for one group."""
    for o, adv in zip(outs, A):
        if o.get('P') is not None and len(o['P']) == len(o['ids']):
            base = np.asarray(o['At'], float) if o.get('At') is not None else np.full(len(o['ids']), float(adv))
            o['At'] = base + o['P']
