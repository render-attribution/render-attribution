"""Per-language glue between the trainer (train/grpo.py) and the ragrpo package.

Each domain loads data, builds the prompt, scores the sampled programs and computes RA-GRPO token advantages.
"""
import json

import numpy as np

from ragrpo import credit as CR
from ragrpo import match as M
from ragrpo import rewards as RW
from ragrpo import score as SC
from ragrpo.trace import svg as SVG
from ragrpo.trace import svg_deps as SDP


def byte_table(tok):
    """Token id -> bytes it spells (b'' for special tokens)."""
    try:
        from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode
    except ImportError:                                   # transformers 5
        from transformers.convert_slow_tokenizer import bytes_to_unicode
    dec = {v: k for k, v in bytes_to_unicode().items()}
    V = len(tok)
    out = [b''] * V
    for i, s in enumerate(tok.convert_ids_to_tokens(list(range(V)))):
        if s is None:
            continue
        try:
            out[i] = bytes(dec[c] for c in s)
        except KeyError:
            out[i] = b''
    for i in tok.added_tokens_decoder:
        if i < V:
            out[i] = b''
    return out


def _mark_unusable(o, r, tok, SPECIAL, BT):
    if o['finish'] == 'length':
        r = dict(r, ok=False, why='runaway')
    body = o['ids'][:-1] if o['ids'] and o['ids'][-1] == tok.eos_token_id else o['ids']
    if any(i in SPECIAL or i >= len(BT) for i in body):
        # special tokens in the body would break re-encoding, so skip this program
        r = dict(r, ok=False, why='special'); o['skip'] = True
    o['an'] = r


# SVG
SVG_PROMPT = ('Generate the SVG code for this image. The image is {W}x{H} pixels; '
              'use viewBox="0 0 {W} {H}".')


def _svg_prepare(args):
    """Pool job that prepares one training image."""
    rec, code_reward = args
    from PIL import Image
    gt = open(rec['gt']).read()
    root, vb = SVG.load_figure(gt)
    if root is None or vb is None or vb[2] <= 0 or vb[3] <= 0:
        return None
    w, h = SVG.target_size(vb)
    g = SVG.analyse(gt, w, h, None)
    if not g['ok']:
        return None
    W0, H0 = Image.open(rec['img']).size
    gg, gs, _r, _n = SVG.groups_and_styles(g, gt)
    f = {'sid': rec['sid'], 'gt_rel': (gg, gs), 'img': rec['img'], 'w': w, 'h': h, 'W0': W0, 'H0': H0,
         'tgt': g['render'], 'gt': g, 'gt_text': gt}
    if code_reward:
        f['epure_gt'] = _svg_epure_gt(g, gt)
    return f


def _svg_epure_gt(g, gt):
    """Reference intents for the edit cost E."""
    from ragrpo import editcost_svg as EPS
    armed = EPS._arm()
    try:
        return EPS.gt_prepare(g, gt)
    except (EPS._Cap, Exception) as ex:
        return {'epure_version': EPS.VERSION, 'intents': [], 'why': 'gt_' + type(ex).__name__}
    finally:
        EPS._disarm(armed)


class SvgDomain:
    name = 'svg'
    BAD = ('parse', 'runaway', 'render', 'special', 'timeout')
    pool_kwargs = {'processes': 16}

    def __init__(self, cfg):
        self.cfg = cfg
        self.code_reward = cfg['reward'] == 'code'

    def load(self):
        return json.load(open(self.cfg['train_json'])), json.load(open(self.cfg['dev_json']))

    def prepare(self, recs, pool):
        return [f for f in pool.map(_svg_prepare, [(r, self.code_reward) for r in recs]) if f is not None]

    def prompt(self, f):
        return SVG_PROMPT.format(W=f['W0'], H=f['H0'])

    def analyse(self, figs, gens, pool, ctx):
        cfg, BT = self.cfg, ctx['BT']
        jobs, where = [], []
        for fi, (f, g) in enumerate(zip(figs, gens)):
            for oi, o in enumerate(g['outs']):
                o['raw'] = b''.join(BT[i] if i < len(BT) else b'' for i in o['ids'])
                where.append((fi, oi))
                jobs.append((o['raw'], f['gt'], f['tgt'], f['w'], f['h'], (f['W0'], f['H0'])) +
                            ((f['gt_rel'],) if self.code_reward else ()))
        res = pool.map(SVG.score_worker, jobs, chunksize=1)
        for (fi, oi), r in zip(where, res):
            _mark_unusable(gens[fi]['outs'][oi], r, ctx['tok'], ctx['SPECIAL'], BT)
        tj = [(fi, oi) for fi, g in enumerate(gens) for oi, o in enumerate(g['outs']) if o['an']['ok']]
        out_ = lambda fi, oi: gens[fi]['outs'][oi]
        if ctx['credit'] == 'ragrpo' and cfg['element_score'] == 'fidelity':
            # F1 matching plus geometry term g_e
            tv = pool.map(SC.svg_match_and_geometry, [(out_(fi, oi)['an'], figs[fi]['gt'], cfg['tau'],
                                                       (out_(fi, oi)['raw'], figs[fi]['gt_text'])) for fi, oi in tj], chunksize=2)
            for (fi, oi), (v, pr, geo, gks) in zip(tj, tv):
                an_ = out_(fi, oi)['an']; an_['tol_f1'] = v; an_['tol_pairs'] = pr; an_['lad_geo'] = geo; an_['lad_gks'] = gks
        else:
            tv = pool.map(_svg_match, [(out_(fi, oi)['an'], figs[fi]['gt'], cfg['tau']) for fi, oi in tj], chunksize=2)
            for (fi, oi), (v, pr, sc, gks) in zip(tj, tv):
                an_ = out_(fi, oi)['an']; an_['tol_f1'] = v; an_['tol_pairs'] = pr; an_['tol_s'] = dict(zip(gks, sc))
        if self.code_reward:
            for fi, g in enumerate(gens):
                for o in g['outs']:
                    an_ = o['an']
                    if an_['ok'] and an_.get('tol_pairs') is not None:
                        try:
                            an_['rel'] = SVG.relation_f1(an_, o['raw'].decode('utf-8', 'replace'), figs[fi]['gt_rel'][0],
                                                         figs[fi]['gt_rel'][1], an_['tol_pairs'])
                        except Exception:
                            an_['rel'] = {'mean': None}
            from ragrpo import editcost_svg as EPS
            ev = pool.map(EPS.svg_epure_worker, [({'ok': True}, out_(fi, oi)['raw'], figs[fi]['epure_gt'], None,
                                                  out_(fi, oi)['an'].get('tol_pairs')) for fi, oi in tj], chunksize=2)
            for (fi, oi), v in zip(tj, ev):
                out_(fi, oi)['an']['edit'] = v

    def reward(self, f, o):
        an = o['an']
        f1 = an.get('tol_f1', 0.0)
        if self.code_reward:
            o['R'] = RW.code_aware_reward(an['lpips'], f1, (an.get('rel') or {}).get('mean'), an.get('edit'))
        else:
            o['R'] = RW.appearance_reward(an['lpips'], f1)

    def credit(self, f, outs, A, ctx):
        cfg = self.cfg
        if cfg['element_score'] == 'similarity':
            return self._similarity_credit(outs, A, ctx)
        for o in outs:
            o['At'] = None
        valid = [(oi, o) for oi, o in enumerate(outs) if o['an']['ok'] and not o.get('skip') and o['an'].get('lad_geo') is not None
                 and o['an'].get('emap') is not None]
        gks = next((o['an']['lad_gks'] for _oi, o in valid if o['an'].get('lad_gks')), None)
        if len(valid) < CR.MIN_VALID or not gks:
            return {}
        col = {k: t for t, k in enumerate(gks)}
        if cfg['structure_credit'] and 'sc_sets' not in f:
            try:     # shared definitions of y* that control >= 2 elements
                gb_ = f['gt_text'].encode('utf-8') if isinstance(f['gt_text'], str) else f['gt_text']
                f['sc_sets'] = CR.member_sets([d for d in SDP.dependency_spans(gb_, f['gt']['elems']) if CR.functional(gb_, d[0], d[1])],
                                              keep=set(gks))
            except Exception:
                f['sc_sets'] = []
        nR = len(f['sc_sets']) if cfg['structure_credit'] else 0
        Sa = np.zeros((len(valid), len(gks))); Sg = np.zeros_like(Sa); Q = np.zeros((len(valid), nR)); rolls = []
        for vi, (oi, o) in enumerate(valid):
            an = o['an']
            app = SC.appearance_scores(an['emap'], f['gt']['ids'], gks)
            Sa[vi] = [app.get(k, 0.0) for k in gks]; Sg[vi] = [an['lad_geo'].get(k, 0.0) for k in gks]
            st, ln = CR.token_starts(o['ids'], ctx['BT'])
            col_of = {pk: col[gk] for gk, pk in an['tol_pairs'].items() if gk in col and pk < len(an['elems'])}
            if cfg['shuffle_attribution']:
                col_of = CR.derange(col_of, (cfg['seed'], ctx['step'], f['sid'], oi))
            spans = [(an['elems'][pk]['start'], an['elems'][pk]['end'], [t]) for pk, t in col_of.items()]
            dsp = None
            if cfg['shared_definitions'] or nR:
                try:
                    dsp = SDP.dependency_spans(o['raw'], an['elems'])
                except Exception:
                    dsp = []
            if cfg['shared_definitions']:
                for sa, sz, ks in dsp:
                    cs_ = [col_of[k] for k in ks if k in col_of]
                    if cs_:
                        spans.append((sa, sz, cs_))
            if nR:          # structure credit
                q_, wh_ = CR.structure_scores(f['sc_sets'], [(sa, sz, set(ks)) for sa, sz, ks in dsp if CR.functional(o['raw'], sa, sz)],
                                              an['tol_pairs'])
                Q[vi] = q_
                for r_, w_ in enumerate(wh_):
                    if w_ is not None:
                        spans.append((w_[0], w_[1], [len(gks) + r_]))
            rolls.append({'starts': st, 'lens': ln, 'spans': spans})
        S = SC.W_APP * Sa + (1 - SC.W_APP) * Sg
        A_v = np.array([A[oi] for oi, _o in valid])
        if nR:
            Ats, stt = CR.route(rolls, np.concatenate([S, Q], 1), cfg['lam'], A_v, kinds=['v'] * len(gks) + ['s'] * nR)
        else:
            Ats, stt = CR.route(rolls, S, cfg['lam'], A_v)
        for (oi, _o), At in zip(valid, Ats):
            outs[oi]['At'] = At
        return stt

    def _similarity_credit(self, outs, A, ctx):
        """Ablation of paper Tab. 5 with element score sim(e, m(e))."""
        cfg, BT = self.cfg, ctx['BT']
        for o in outs:
            o['At'] = None
        valid = [(oi, o) for oi, o in enumerate(outs) if o['an']['ok'] and o['an'].get('tol_s') is not None and not o.get('skip')]
        if len(valid) < CR.MIN_VALID_SIM:
            return {}
        gks = sorted(set().union(*[set(o['an']['tol_s']) for _oi, o in valid]))
        if not gks:
            return {}
        S = np.array([[o['an']['tol_s'].get(k, 0.0) for k in gks] for _oi, o in valid])
        Z = (S - S.mean(0)) / np.maximum(S.std(0), CR.ZFLOOR_SIM)
        col = {k: t for t, k in enumerate(gks)}
        lam = cfg['lam']
        raws, tot_g, tot_l, dis, ins = [], 0.0, 0.0, 0, 0
        for vi, (oi, o) in enumerate(valid):
            st_, lens_ = CR.token_starts(o['ids'], BT)
            el = np.full(len(o['ids']), -1, int)              # element of each token, -1 if none
            for k, e in enumerate(o['an'].get('elems', [])):
                lo, hi = np.searchsorted(st_, e['start'], 'left'), np.searchsorted(st_, e['end'], 'left')
                el[lo:hi] = k
            el[lens_ == 0] = -1
            ag = float(A[oi])
            At = np.full(len(el), ag); inside = np.zeros(len(el), bool)
            if not cfg['shared_definitions']:
                for gk, pk in o['an']['tol_pairs'].items():
                    m = el == pk
                    if m.any() and gk in col:
                        At[m] = lam * Z[vi, col[gk]] + (1 - lam) * ag; inside |= m
            else:
                zsum = np.zeros(len(el)); zcnt = np.zeros(len(el)); zel = {}
                for gk, pk in o['an']['tol_pairs'].items():
                    if gk in col:
                        zel[pk] = float(Z[vi, col[gk]]); m = el == pk; zsum[m] += zel[pk]; zcnt[m] += 1
                try:
                    spans = SDP.dependency_spans(o['raw'], o['an']['elems'])
                except Exception:
                    spans = []
                for sa, sz, ks in spans:
                    zs = [zel[k] for k in ks if k in zel]
                    if zs:
                        m = (st_ >= sa) & (st_ < sz) & (lens_ > 0)
                        zsum[m] += sum(zs); zcnt[m] += len(zs)
                inside = zcnt > 0
                At[inside] = lam * zsum[inside] / zcnt[inside] + (1 - lam) * ag
            At = np.clip(At, -CR.CLIP, CR.CLIP)
            raws.append((oi, At)); tot_g += abs(ag) * len(el); tot_l += float(np.abs(At).sum())
            if inside.any() and ag != 0:
                ins += int(inside.sum()); dis += int((np.sign(At[inside]) != np.sign(ag)).sum())
        sc = tot_g / tot_l if tot_l > 1e-8 else 0.0
        for oi, At in raws:
            outs[oi]['At'] = At * sc
        return {'sign_disagree': dis / ins if ins else 0.0}


def _svg_match(args):
    pred_an, gt_an, tau = args
    return M.match_svg_safe(pred_an, gt_an, tau)


# TikZ / HTML
def _chart_score(args):
    """Pool job that traces and matches one TikZ / HTML program."""
    text, gt, size, domain = args
    lib = _lib(domain)
    try:
        return lib.score_worker((text, gt, size))
    except Exception as e:      # unpicklable errors would kill the pool
        return {'ok': False, 'why': 'exc:' + type(e).__name__, 'elems': []}


def _chart_prepare(args):
    rec, domain = args
    return _lib(domain).gt_worker(rec)


def _lib(domain):
    if domain == 'tikz':
        from ragrpo.trace import tikz as L
    else:
        from ragrpo.trace import html as L
    return L


class ChartDomain:
    """TikZ and HTML. Elements are statements or DOM elements."""
    BAD = ('syntax', 'runaway', 'timeout', 'special', 'no_code', 'blank', 'compile')
    pool_kwargs = {'processes': 12, 'maxtasksperchild': 50}

    def __init__(self, cfg):
        self.cfg = cfg
        self.name = cfg['domain']
        self.lib = _lib(self.name)

    def load(self):
        return json.load(open(self.cfg['train_json'])), json.load(open(self.cfg['dev_json']))

    def prepare(self, recs, pool):
        out = [x for x in pool.map(_chart_prepare, [(r, self.name) for r in recs], chunksize=1) if x]
        for f in out:
            f['tgt'] = f['gt']['render']
            f['gt_els'] = self.lib.elements(f['gt'])
        return out

    def prompt(self, f):
        return self.lib.PROMPT.format(W=f['viewport'][0]) if self.name == 'html' else self.lib.PROMPT

    def analyse(self, figs, gens, pool, ctx, native=False):
        BT = ctx['BT']
        jobs, where = [], []
        for fi, (f, g) in enumerate(zip(figs, gens)):
            for oi, o in enumerate(g['outs']):
                o['raw'] = b''.join(BT[i] if i < len(BT) else b'' for i in o['ids'])
                o['text'] = o['raw'].decode('utf-8', errors='replace')
                where.append((fi, oi))
                jobs.append((o['text'], f['gt'], (f['w'], f['h']), self.name))
        if native:          # IR4RL: plain render only
            from baselines.ir4rl import hook
            res = pool.map(hook.native_score_job, [(j[0], j[2]) for j in jobs], chunksize=1)
        else:
            res = pool.map(_chart_score, jobs, chunksize=1)
        for (fi, oi), r in zip(where, res):
            _mark_unusable(gens[fi]['outs'][oi], r, ctx['tok'], ctx['SPECIAL'], BT)
        self._ragrpo = ctx['credit'] == 'ragrpo'

    def reward(self, f, o):
        an, cfg = o['an'], self.cfg
        if cfg['credit'] == 'ir4rl':     # monitoring only
            o['R'] = 1.0 - an['lpips']
            return
        an['els'] = self.lib.elements(an)
        if 'gt_els_d' not in f:
            f['gt_els_d'] = M.diag_els(f['gt_els'], f['gt']['ids'].shape)
        cs = M.match_elements(M.diag_els(an['els'], an['ids'].shape), f['gt_els_d'], cfg['tau'])
        if self._ragrpo:
            an['lad_geo'] = SC.element_geometry(an, f['gt'], an['els'], f['gt_els'], cs['pairs'])
        an['coarse'] = cs; an['tolf1'] = cs['f1']
        o['R'] = RW.appearance_reward(an['lpips'], cs['f1'])

    def dependency_spans(self, o, an):
        if self.name == 'html':
            return self.lib.dependency_spans(an)
        return self.lib.dependency_spans(an, o.get('text') or '', level=self.cfg['shared_definitions'])

    def credit(self, f, outs, A, ctx):
        cfg = self.cfg
        for o in outs:
            o['At'] = None
        gts = f.get('gt_els') or []
        valid = [(oi, o) for oi, o in enumerate(outs) if o['an'].get('ok') and not o.get('skip') and o['an'].get('lad_geo') is not None
                 and o['an'].get('unit_spans') and o['an'].get('emap') is not None and o['an'].get('coarse')]
        if not gts or len(valid) < CR.MIN_VALID:
            return {}
        gk = [e['k'] for e in gts]
        Sa = np.zeros((len(valid), len(gts))); Sg = np.zeros_like(Sa); rolls = []
        for vi, (oi, o) in enumerate(valid):
            an = o['an']; us = an['unit_spans']
            app = SC.appearance_scores(an['emap'], f['gt']['ids'], gk)
            Sa[vi] = [app.get(k, 0.0) for k in gk]; Sg[vi] = [an['lad_geo'].get(t, 0.0) for t in range(len(gts))]
            st, ln = CR.token_starts(o['ids'], ctx['BT'])
            col_of = {}
            for t, j in an['coarse']['pairs'].items():
                k = an['els'][j]['k']
                if k < len(us):
                    col_of[k] = t
            if cfg['shuffle_attribution']:
                col_of = CR.derange(col_of, (cfg['seed'], ctx['step'], f['sid'], oi))
            spans = [(us[k][0], us[k][1], [t]) for k, t in col_of.items()]
            if cfg['shared_definitions']:
                for bs, be, ks in self.dependency_spans(o, an):
                    cs_ = [col_of[k] for k in ks if k in col_of]
                    if cs_:
                        spans.append((bs, be, cs_))
            rolls.append({'starts': st, 'lens': ln, 'spans': spans})
        S = SC.W_APP * Sa + (1 - SC.W_APP) * Sg
        Ats, stt = CR.route(rolls, S, cfg['lam'], np.array([A[oi] for oi, _o in valid]))
        for (oi, _o), At in zip(valid, Ats):
            outs[oi]['At'] = At
        return stt


def make_domain(cfg):
    if cfg['domain'] != 'svg':
        assert cfg['reward'] == 'appearance' and cfg['element_score'] == 'fidelity' and not cfg['structure_credit'], \
            'code-aware reward, structure credit and the similarity ablation are implemented for SVG only'
    assert cfg['credit'] != 'ir4rl' or cfg['domain'] == 'tikz', 'the IR4RL baseline is implemented for TikZ only'
    return SvgDomain(cfg) if cfg['domain'] == 'svg' else ChartDomain(cfg)
