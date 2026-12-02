"""IR4RL process advantage from prefix scores (our reimplementation of Kaduri et al., arXiv 2609.34587, Sec. 4).

A^proc_t = sum_{j: b_j >= t} lam^(b_j - t) Delta_j (eq. 4) and A_{i,t} = A^outcome_i + alpha * A^proc_{i,t} (eq. 5).
For TikZ a boundary follows every top-level statement. A prefix that paints nothing scores -1, as in the IR4RL paper; one that fails to render keeps the previous score.
"""
import re

import numpy as np

ALPHA = 10.0
LAM = 0.9


def token_starts(ids, byte_table):
    """Byte offset and length of every token."""
    lens = np.array([len(byte_table[i]) if i < len(byte_table) else 0 for i in ids])
    return np.concatenate([[0], np.cumsum(lens)[:-1]]).astype(np.int64), lens


def boundary_tokens(starts, lens, cuts):
    """Token that holds the last byte before each cut."""
    st = np.asarray(starts)
    return [max(0, int(np.searchsorted(st, c - 1, 'right')) - 1) for c in cuts]


def process_adv(n_tok, b_tok, F, F0, R, lam=LAM):
    """A^proc per token (eq. 4). Returns (P, deltas, boundary tokens)."""
    Fs = np.concatenate([[F0], np.asarray(F, float), [R]])
    dl = np.diff(Fs)
    bt = list(b_tok) + [n_tok - 1]
    r = np.zeros(n_tok)
    for b, d in zip(bt, dl):
        r[min(b, n_tok - 1)] += d
    P = np.zeros(n_tok)
    acc = 0.0
    for t in range(n_tok - 1, -1, -1):       # P_t = r_t + lam * P_{t+1}
        acc = r[t] + lam * acc
        P[t] = acc
    return P, dl, bt


def ir4rl_advantage(A_out, P, alpha=ALPHA):
    """Eq. 5, reference form. The trainer uses hook.py instead."""
    return float(A_out) + alpha * np.asarray(P)


def rollout_credit(starts, lens, cut_bytes, F, F0, R, lam=LAM):
    """Returns (A^proc, deltas, boundary tokens)."""
    bt = boundary_tokens(starts, lens, cut_bytes)
    return process_adv(len(starts), bt, F, F0, R, lam)


_TEX_TOK = re.compile(r'%[^\n]*|\\\\|\\[{}%]|\\begin\{([^}]*)\}|\\end\{([^}]*)\}|[{}]')


def tikz_closer(code):
    """Closing syntax for every open `{` and `\\begin{env}`."""
    stack = []
    for m in _TEX_TOK.finditer(code):
        s = m.group(0)
        if s.startswith('%') or s.startswith('\\\\') or s in ('\\{', '\\}', '\\%'):
            continue
        if m.group(1) is not None:
            stack.append(('env', m.group(1)))
        elif m.group(2) is not None:
            for i in range(len(stack) - 1, -1, -1):
                if stack[i] == ('env', m.group(2)):
                    del stack[i:]
                    break
        elif s == '{':
            stack.append(('b', ''))
        elif s == '}':
            for i in range(len(stack) - 1, -1, -1):
                if stack[i][0] == 'b':
                    del stack[i:]
                    break
    return ''.join('}' if t == 'b' else '\n\\end{%s}' % n for t, n in reversed(stack)) + '\n'


def tikz_cuts(text):
    """Returns (code, [(cut byte offset, closed prefix, 'coord' or 'stmt')]), or (None, [])."""
    from ragrpo.trace import tikz as TL
    code, off = TL.extract_code(text)
    if code is None:
        return None, []
    out = []
    for a, b in TL.statements(code):
        pre = code[:b]
        kind = 'coord' if code[a:b].lstrip().startswith('\\coordinate') else 'stmt'
        out.append((len(text[:off + b].encode('utf-8')), pre + tikz_closer(pre), kind))
    return code, out


def cpu_seconds():
    """CPU seconds of this process and its children."""
    import resource
    s, c = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
    return s.ru_utime + s.ru_stime + c.ru_utime + c.ru_stime
