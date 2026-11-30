"""GRPO / RA-GRPO trainer for image-to-code, one process per GPU (see train/launch.sh).

  python train/grpo.py --config train/configs/svg.yaml --credit ragrpo --rank 0 --world 2 \
      --gen_port 8100 --dist_port 8200 --out runs/svg_ragrpo [--set key=value ...]
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time

os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')   # vLLM shares the GPU
import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault('FONTCONFIG_FILE', os.path.join(ROOT, 'assets', 'fonts_score.conf'))

from ragrpo import credit as CR           # noqa: E402
from ragrpo.rewards import FLOOR          # noqa: E402
from train.domains import byte_table, make_domain   # noqa: E402

DEFAULTS = {          # paper values are in train/configs/*.yaml
    'domain': None, 'model': None, 'train_json': None, 'dev_json': None,
    'reward': 'appearance',          # appearance | code (SVG)
    'tau': 0.03,                     # fraction of the image diagonal
    'lam': CR.LAM,
    'element_score': 'fidelity',     # fidelity | similarity (ablation)
    'shared_definitions': 1,         # TikZ uses 2
    'structure_credit': 0,
    'shuffle_attribution': 0,        # control run
    'failure_localization': 1,
    'steps': 150, 'images_per_rank': 4, 'group_size': 8,
    'lr': 5e-5, 'lora_rank': 32, 'kl_init': 0.05, 'kl_target': 0.02, 'kl_min': 0.01,
    'temperature': 0.8, 'top_p': 0.95, 'max_new_tokens': 6144, 'seed': 7,
    'eval_every': 25, 'save_every': 25, 'dev_n': 40,
    'stop_bad': 0.5, 'stop_window': 5,   # early stop on unusable samples
    'ir4rl_alpha': 10.0, 'ir4rl_lam': 0.9,   # IR4RL baseline only
}


def load_config(path, credit, sets):
    cfg = dict(DEFAULTS)
    cfg.update(yaml.safe_load(open(path)))
    for kv in sets:
        k, v = kv.split('=', 1)
        if k not in DEFAULTS:
            raise KeyError(k)
        cfg[k] = yaml.safe_load(v)
    cfg['credit'] = credit
    return cfg


def token_logp(logits, tgt, grad):
    """log p(tgt) in chunks, checkpointed under grad to save memory."""
    import torch
    from torch.utils.checkpoint import checkpoint
    f = lambda l, t: torch.log_softmax(l.float(), -1).gather(-1, t[:, None])[:, 0]
    out = []
    for i in range(0, tgt.shape[0], 1024):
        l, t = logits[i:i + 1024], tgt[i:i + 1024]
        out.append(checkpoint(f, l, t, use_reentrant=False) if grad else f(l, t))
    return torch.cat(out)


def score_programs(dom, figs, gens, pool, ctx, lp, train=False):
    """Trace, match and reward every sampled program."""
    if train and ctx['credit'] == 'ir4rl':
        from baselines.ir4rl import hook
        dom.analyse(figs, gens, pool, ctx, native=True)
        cfg = dom.cfg
        ctx['ir4rl_stats'] = hook.ir4rl_prefix(figs, gens, pool, lambda ids: CR.token_starts(ids, ctx['BT']),
                                               cfg['ir4rl_alpha'], cfg['ir4rl_lam'])
        return gens
    dom.analyse(figs, gens, pool, ctx)
    for f, g in zip(figs, gens):
        for o in g['outs']:
            an = o['an']
            if an['ok']:
                an['lpips'], an['emap'] = lp(f['tgt'], an['render'])
                dom.reward(f, o)
            else:
                o['R'] = FLOOR
    return gens


def assign_advantages(dom, f, outs, cfg, ctx):
    """Program advantages of one group, plus token advantages in o['At']. Returns (A, stats)."""
    A = CR.sequence_advantages([o['R'] for o in outs])
    st = dom.credit(f, outs, A, ctx) if cfg['credit'] == 'ragrpo' else {}
    if cfg['failure_localization']:
        for o, adv in zip(outs, A):
            if o['an'].get('ok') or o.get('skip') or not o['ids']:
                continue
            st_, _ln = CR.token_starts(o['ids'], ctx['BT'])
            o['At'] = adv * CR.failure_weights(st_, o['finish'], o['an'].get('err_byte'))
    if cfg['credit'] == 'ir4rl':
        from baselines.ir4rl import hook
        hook.add_process_advantage(outs, A)
    return A, st


def token_advantages(o, adv, cfg):
    use_tok = cfg['credit'] in ('ragrpo', 'ir4rl') or (cfg['failure_localization'] and not o['an'].get('ok'))
    if use_tok and o.get('At') is not None and len(o['At']) == len(o['ids']):
        return np.asarray(o['At'], float)
    return np.full(len(o['ids']), float(adv))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--credit', choices=['grpo', 'ragrpo', 'ir4rl'], required=True)
    ap.add_argument('--set', nargs='*', action='append', default=[], help='override config keys, e.g. --set shared_definitions=0')
    ap.add_argument('--rank', type=int, default=0)
    ap.add_argument('--world', type=int, default=2)
    ap.add_argument('--dist_port', type=int, required=True)
    ap.add_argument('--gen_port', type=int, required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    cfg = load_config(a.config, a.credit, [kv for group in a.set for kv in group])
    dom = make_domain(cfg)
    os.makedirs(f'{a.out}/dev', exist_ok=True)
    if a.rank == 0:
        json.dump(cfg, open(f'{a.out}/config.json', 'w'), indent=1)
    pool = mp.get_context('fork').Pool(**dom.pool_kwargs)          # fork before CUDA

    import torch
    import torch.distributed as dist
    from multiprocessing.connection import Client
    from peft import LoraConfig, get_peft_model
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from ragrpo.score import Lpips
    os.environ.setdefault('MASTER_ADDR', '127.0.0.1')
    os.environ['MASTER_PORT'] = str(a.dist_port)
    dist.init_process_group('gloo', rank=a.rank, world_size=a.world)
    torch.manual_seed(cfg['seed'])
    log = open(f'{a.out}/log_r{a.rank}.jsonl', 'a')

    for _ in range(600):
        try:
            gen = Client(('127.0.0.1', a.gen_port), authkey=b'ragrpo'); break
        except Exception:
            time.sleep(2)
    proc = AutoProcessor.from_pretrained(cfg['model'])
    tok = proc.tokenizer
    BT = byte_table(tok)
    SPECIAL = set(tok.added_tokens_decoder)
    model = AutoModelForImageTextToText.from_pretrained(cfg['model'], device_map='cuda', torch_dtype=torch.bfloat16)
    model = get_peft_model(model, LoraConfig(r=cfg['lora_rank'], lora_alpha=2 * cfg['lora_rank'], lora_dropout=0.0, bias='none',
                                             target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']))
    model.enable_input_require_grads()
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    with torch.no_grad():                    # same initial adapter on every rank
        for p in params:
            t = p.data.detach().float().cpu(); dist.broadcast(t, 0); p.data.copy_(t.to(p.device, p.dtype))
    opt = torch.optim.AdamW(params, lr=cfg['lr'])
    lp = Lpips('cuda')
    live = f'{a.out}/live_r{a.rank}'
    lora_id = [int(os.environ.get('LORA_BASE_ID', 100000))]

    def push_lora():
        """Save the adapter under a new id, since vLLM caches adapters by id."""
        model.save_pretrained(live)
        lora_id[0] += 1
        return ('pol%d' % lora_id[0], lora_id[0], live)

    cur_lora = push_lora()
    ctx = {'BT': BT, 'tok': tok, 'SPECIAL': SPECIAL, 'credit': cfg['credit'], 'step': 0}

    def build(f):
        img = Image.open(f['img']).convert('RGB')
        m = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': dom.prompt(f)}]}]
        c = tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
        return c, proc(text=[c], images=[img], return_tensors='pt')

    def generate(figs, prompts, n, temp, seed):
        gen.send({'prompts': prompts, 'images': [f['img'] for f in figs], 'n': n, 'temperature': temp,
                  'top_p': cfg['top_p'] if temp > 0 else 1.0, 'max_tokens': cfg['max_new_tokens'], 'seed': seed,
                  'lora': cur_lora})
        return gen.recv()

    def score(figs, gens, train=False):
        return score_programs(dom, figs, gens, pool, ctx, lp, train)

    train, dev = dom.load()
    rng = np.random.RandomState(cfg['seed']); order = rng.permutation(len(train))
    mine = [train[i] for j, i in enumerate(order) if j % a.world == a.rank]
    dev_mine = [d for j, d in enumerate(dev[:cfg['dev_n']]) if j % a.world == a.rank]
    dev_figs = dom.prepare(dev_mine, pool)
    cursor = [0]

    def next_figs(k):
        out = []
        while len(out) < k:
            recs = [mine[(cursor[0] + i) % len(mine)] for i in range(k - len(out))]
            cursor[0] += len(recs)
            out += dom.prepare(recs, pool)
        return out

    def evaluate(step):
        """Greedy decoding on dev images, for monitoring only."""
        gens = score(dev_figs, generate(dev_figs, [build(f)[0] for f in dev_figs], 1, 0.0, 0))
        rows = [{'sid': f['sid'], 'ok': g['outs'][0]['an']['ok'], 'R': g['outs'][0]['R'],
                 'lpips': g['outs'][0]['an'].get('lpips'), 'text': g['outs'][0]['raw'].decode('utf-8', 'replace')}
                for f, g in zip(dev_figs, gens)]
        with open(f'{a.out}/dev/step{step}_r{a.rank}.jsonl', 'w') as fh:
            for r in rows:
                fh.write(json.dumps(r) + '\n')
        dist.barrier()
        if a.rank == 0:
            allr = [json.loads(l) for rk in range(a.world) for l in open(f'{a.out}/dev/step{step}_r{rk}.jsonl')]
            ok = [r for r in allr if r['ok']]
            summ = {'step': step, 'n': len(allr), 'render': len(ok) / max(len(allr), 1),
                    'lpips_valid': float(np.mean([r['lpips'] for r in ok])) if ok else None,
                    'R': float(np.mean([r['R'] for r in allr])) if allr else None}
            with open(f'{a.out}/dev_summary.jsonl', 'a') as fh:
                fh.write(json.dumps(summ) + '\n')
            print('EVAL', json.dumps(summ), flush=True)
            if step > 0:
                model.save_pretrained(f'{a.out}/step{step}')

    evaluate(0)
    bad_hist, kl_coef = [], [cfg['kl_init']]
    for step in range(1, cfg['steps'] + 1):
        t0 = time.time()
        ctx['step'] = step
        figs = next_figs(cfg['images_per_rank'])
        built = [build(f) for f in figs]
        gens = generate(figs, [b[0] for b in built], cfg['group_size'], cfg['temperature'],
                        cfg['seed'] * 100003 + step * 101 + a.rank)
        t_gen = time.time() - t0
        gens = score(figs, gens, train=True)
        t_score = time.time() - t0 - t_gen
        rec = {'step': step, 'prompt_mismatch': sum(g['prompt_ids'] != b[1]['input_ids'][0].tolist() for g, b in zip(gens, built))}
        rec.update(ctx.pop('ir4rl_stats', {}))
        Rs, why, items, stats = [], [], [], []
        for f, b, g in zip(figs, built, gens):
            Rs += [o['R'] for o in g['outs']]
            why += [o['an']['why'] for o in g['outs'] if not o['an']['ok']]
            A, st = assign_advantages(dom, f, g['outs'], cfg, ctx)
            if st:
                stats.append(st)
            for o, adv in zip(g['outs'], A):
                items.append((b[1], o, float(adv)))

        model.gradient_checkpointing_enable()
        model.config.use_cache = False
        opt.zero_grad()
        kls, n_items = [], len(items)
        for inp, o, adv in items:
            if o.get('skip') or not o['ids']:
                continue
            ids = torch.tensor([inp['input_ids'][0].tolist() + o['ids']], device='cuda')
            plen = inp['input_ids'].shape[1]
            kw = {k: v.cuda() for k, v in inp.items() if k not in ('input_ids', 'attention_mask')}
            att = torch.ones_like(ids)
            keep = ids.shape[1] - plen + 1
            out = model(input_ids=ids, attention_mask=att, logits_to_keep=keep, **kw)
            lpr = token_logp(out.logits[0, :-1], ids[0, plen:], True)
            del out
            with torch.no_grad(), model.disable_adapter():
                ro = model(input_ids=ids, attention_mask=att, logits_to_keep=keep, **kw)
                rlp = token_logp(ro.logits[0, :-1], ids[0, plen:], False)
                del ro
            d = (rlp - lpr).clamp(-10, 10)
            kl = (torch.exp(d) - d - 1).mean()
            At = torch.tensor(token_advantages(o, adv, cfg), device='cuda', dtype=lpr.dtype)
            loss = (-(At * lpr).mean() + kl_coef[0] * kl) / n_items
            loss.backward()
            if ids.shape[1] > 4000:
                torch.cuda.empty_cache()
            kls.append(float(kl.detach()))
        for p in params:
            g_ = p.grad if p.grad is not None else torch.zeros_like(p)
            h = g_.detach().float().cpu(); dist.all_reduce(h); p.grad = (h / a.world).to(p.device, p.dtype)
        gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        opt.step()
        coef_used = kl_coef[0]
        kt = torch.tensor([float(np.mean(kls)) if kls else 0.0]); dist.all_reduce(kt); kbar = kt.item() / a.world
        if cfg['kl_target'] > 0:
            if kbar > 1.5 * cfg['kl_target']:
                kl_coef[0] = min(kl_coef[0] * 2, 1.0)
            elif kbar < cfg['kl_target'] / 1.5:
                kl_coef[0] = max(kl_coef[0] / 2, cfg['kl_min'])
        model.gradient_checkpointing_disable()
        model.config.use_cache = True
        cur_lora = push_lora()
        rec.update({'R': float(np.mean(Rs)), 'n_roll': len(Rs), 'floors': {w: why.count(w) for w in set(why)},
                    'kl': float(np.mean(kls)) if kls else None, 'kl_coef': coef_used, 'gnorm': gn,
                    't_gen': round(t_gen, 1), 't_score': round(t_score, 1), 't_step': round(time.time() - t0, 1),
                    'ntok': float(np.mean([len(it[1]['ids']) for it in items]))})
        if stats:
            for k_ in ('sign_disagree', 'reach'):
                v_ = [s[k_] for s in stats if k_ in s]
                rec[k_] = float(np.mean(v_)) if v_ else None
        bad_hist.append(sum(rec['floors'].get(k, 0) for k in dom.BAD) / max(1, rec['n_roll']))
        log.write(json.dumps(rec) + '\n'); log.flush()
        print('STEP', json.dumps(rec), flush=True)
        if cfg['save_every'] and step % cfg['save_every'] == 0 and step % cfg['eval_every'] and a.rank == 0:
            model.save_pretrained(f'{a.out}/step{step}')
        if step % cfg['eval_every'] == 0 or step == cfg['steps']:
            evaluate(step)
        if cfg['stop_bad'] > 0:
            flag = torch.tensor([float(len(bad_hist) >= cfg['stop_window'] and np.mean(bad_hist[-cfg['stop_window']:]) > cfg['stop_bad'])])
            dist.all_reduce(flag, op=dist.ReduceOp.MAX)
            if flag.item() > 0:
                if a.rank == 0:
                    model.save_pretrained(f'{a.out}/step{step}_stopped')
                print('STOP: too many unusable samples at step', step, flush=True)
                break
    dist.barrier()
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
