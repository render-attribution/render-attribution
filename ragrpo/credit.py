"""RA-GRPO token advantages (Sec. 3.5).

A_ik = (1 - lam) A_i + lam * zbar_ik. A_i is the GRPO advantage. z_ie standardizes the element score s_ie
over the group, and zbar_ik averages z over the reference elements whose code (matched unit plus the
definitions it uses) contains token k. Tokens reached by no element keep A_i. Advantages are clipped and
rescaled so the group total |A| equals GRPO's. A sample that failed to render gets A_i only from the failure on.
"""
import re
import zlib

import numpy as np

LAM = 0.5
ZFLOOR = 0.05        # floor of the per-element std
MIN_VALID = 4        # fewer rendered samples: GRPO advantage only
CLIP = 2.0
ADV_FLOOR = 0.02     # std floor of A_i

# similarity ablation (Tab. 5)
ZFLOOR_SIM = 0.02
MIN_VALID_SIM = 2


def sequence_advantages(R):
    """A_i = (r_i - mean r) / max(std r, ADV_FLOOR), zero if the group has no spread."""
    R = np.asarray(R, float)
    sd = R.std()
    return (R - R.mean()) / max(sd, ADV_FLOOR) if sd > 1e-6 else np.zeros_like(R)


def token_starts(ids, byte_table):
    """-> (byte offset, byte length) of every token. byte_table[id] is b'' for specials."""
    lens = np.array([len(byte_table[i]) if i < len(byte_table) else 0 for i in ids])
    return np.concatenate([[0], np.cumsum(lens)[:-1]]).astype(np.int64), lens


def route(rolls, S, lam, A_seq, kinds=None, zfloor=ZFLOOR):
    """Token advantages of a group.
    rolls  per sample 'starts', 'lens' and 'spans' [(byte_lo, byte_hi, [columns of S])]
    S      samples x columns (element scores, then structure scores q)
    kinds  per column 'v' (element) or 's' (structure), None = all element
    A token reached by both kinds gets the mean of the two per-kind means.
    -> (token advantages per sample, stats)"""
    S = np.asarray(S, float)
    Z = (S - S.mean(0)) / np.maximum(S.std(0), zfloor)
    isv = np.ones(S.shape[1], bool) if kinds is None else np.array([k == 'v' for k in kinds])
    out, tot_g, tot_l, dis, ins, reach = [], 0.0, 0.0, 0, 0, []
    for vi, r in enumerate(rolls):
        ag = float(A_seq[vi]); st = r['starts']; n = len(st)
        acc = {'v': [np.zeros(n), np.zeros(n)], 's': [np.zeros(n), np.zeros(n)]}
        for lo_b, hi_b, cols in r['spans']:
            if not cols:
                continue
            lo, hi = np.searchsorted(st, lo_b, 'left'), np.searchsorted(st, hi_b, 'left')
            if hi <= lo:
                continue
            for kind in ('v', 's'):
                cs_ = [c for c in cols if isv[c] == (kind == 'v')]
                if cs_:
                    acc[kind][0][lo:hi] += float(Z[vi, cs_].sum()); acc[kind][1][lo:hi] += len(cs_)
        for kind in ('v', 's'):
            acc[kind][1][r['lens'] == 0] = 0        # special tokens get no local credit
        mv = np.divide(acc['v'][0], acc['v'][1], out=np.zeros(n), where=acc['v'][1] > 0)
        ms = np.divide(acc['s'][0], acc['s'][1], out=np.zeros(n), where=acc['s'][1] > 0)
        hv, hs = acc['v'][1] > 0, acc['s'][1] > 0
        loc = np.where(hv & hs, (mv + ms) / 2, np.where(hv, mv, ms))
        inside = hv | hs
        At = np.full(n, ag)
        At[inside] = lam * loc[inside] + (1 - lam) * ag
        At = np.clip(At, -CLIP, CLIP)
        out.append(At); tot_g += abs(ag) * n; tot_l += float(np.abs(At).sum()); reach.append(float(inside.mean()) if n else 0.0)
        if inside.any() and ag != 0:
            ins += int(inside.sum()); dis += int((np.sign(At[inside]) != np.sign(ag)).sum())
    sc = tot_g / tot_l if tot_l > 1e-8 else 0.0
    return [At * sc for At in out], {'sign_disagree': dis / ins if ins else 0.0, 'reach': float(np.mean(reach)) if reach else 0.0}


def derange(col_of, key):
    """Shuffled-attribution control (Tab. 5). Random derangement of col_of seeded by key."""
    ks = sorted(col_of)
    if len(ks) < 2:
        return dict(col_of)
    ent = [int(x) if isinstance(x, (int, np.integer)) and x >= 0 else zlib.crc32(str(x).encode()) for x in key]
    rng = np.random.default_rng(ent)
    idx = np.arange(len(ks))
    while True:
        p = rng.permutation(len(ks))
        if (p != idx).all():
            return {k: col_of[ks[p[i]]] for i, k in enumerate(ks)}


def failure_weights(starts, finish, err_byte):
    """0/1 token weights of a failed sample. Token limit gives the second half, an error line gives
    the tokens from that line on, otherwise all tokens."""
    n = len(starts)
    w = np.zeros(n)
    if finish == 'length':
        w[n // 2:] = 1.0
    elif err_byte is not None:
        w[starts >= err_byte - 1] = 1.0
        w[-1] = 1.0
    else:
        w[:] = 1.0
    return w


# --------------------------------------------------------------------------------------- structure credit
_CSS_DECL = re.compile(rb'\{[^{}]*?[A-Za-z-]+\s*:\s*[^;{}\s]', re.S)
_TIKZ_STYLE = re.compile(rb'/\.(?:style|append style)\s*=\s*\{(.*)\}', re.S)
_TIKZSTYLE_OLD = re.compile(rb'\\tikzstyle\s*\{[^}]*\}\s*=\s*\[(.*)\]', re.S)


def functional(b, lo, hi):
    """True if a definition can carry an edit (open tag, scope, named node, or non-empty style)."""
    s = b[lo:hi].strip() if isinstance(b, (bytes, bytearray)) else b[lo:hi].encode('utf-8', 'replace').strip()
    if not s:
        return False
    if s[:1] == b'<':
        return True
    m = _TIKZ_STYLE.search(s) or _TIKZSTYLE_OLD.search(s)
    if m:
        return bool(m.group(1).strip())
    if b'{' in s and b'}' in s and not s.startswith(b'\\'):
        return bool(_CSS_DECL.search(s))
    return True


def member_sets(defs, keep=None, min_size=2):
    """Unique member sets of definitions with >= min_size members (the reference relations)."""
    seen, out = set(), []
    for d in defs:
        s = frozenset(k for k in d[2] if keep is None or k in keep)
        if len(s) >= min_size and s not in seen:
            seen.add(s); out.append(s)
    return out


def structure_scores(ref_sets, out_defs, pairs):
    """Structure score q = best overlap of the matched members and one generated definition's users (Jaccard with |M| in the denominator).
    -> (q per relation, (byte lo, byte hi) of the best definition or None)"""
    q, where = [], []
    U_ = [(lo, hi, set(U)) for lo, hi, U in out_defs]
    for M in ref_sets:
        mapped = {pairs[g] for g in M if g in pairs}
        best, arg = 0.0, None
        if mapped:
            for lo, hi, U in U_:
                inter = len(mapped & U)
                if inter:
                    j = inter / (len(M) + len(U) - inter)
                    if j > best:
                        best, arg = j, (lo, hi)
        q.append(best); where.append(arg)
    return q, where
