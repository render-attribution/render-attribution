"""Build the training, dev and test records of the paper runs from public datasets and the id lists in data/.

  python data/build_records.py svg  --vfig_root VFIG_DATA --bench_svgs VFIG_BENCH_SVG_DIR --out data/svg
  python data/build_records.py tikz --datikz DATIKZ_V3_PARQUET_DIR --out data/tikz
  python data/build_records.py html --websight WEBSIGHT_ROWS.jsonl --out data/html [--sft]
  python data/build_records.py fetch-websight --out WEBSIGHT_ROWS.jsonl
  python data/build_records.py test --out data [--bench_svgs DIR] [--emoji_svgs DIR] [--ood_imgs DIR]
                                    [--datikz_test PARQUET] [--d2c DIR]
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
os.environ.setdefault('FONTCONFIG_FILE', os.path.join(os.path.dirname(HERE), 'assets', 'fonts_score.conf'))


LIMIT = [None]          # --limit, for quick tests


def read_tsv(name):
    rows = [l.rstrip('\n').split('\t') for l in open(os.path.join(HERE, name)) if l.strip() and not l.startswith('#')]
    return rows[:LIMIT[0]] if LIMIT[0] else rows


def render_input(svg_path, png_path):
    """Render a VFIG-Bench input image the way VFIG's data preparation does."""
    import re
    import cairosvg
    from PIL import Image
    svg = open(svg_path).read()
    m = re.search(r"<svg[^>]*\sstyle=\"[^\"]*background-color\s*:\s*([^;\"\s]+)", svg, re.IGNORECASE)
    bg = m.group(1).strip() if m else None
    if bg and (bg.lower() in ('transparent', 'none') or (bg.lower().startswith('rgba') and bg.rstrip(')').endswith(',0'))):
        bg = None
    cairosvg.svg2png(bytestring=svg.encode(), write_to=png_path, **({'background_color': bg} if bg else {}))
    img = Image.open(png_path)
    if img.mode not in ('RGB', 'L'):
        img = img.convert('RGBA')
        if img.getchannel('A').getextrema() == (255, 255):
            img.convert('RGB').save(png_path)
        else:
            out = Image.new('RGB', img.size, (255, 255, 255)); out.paste(img, (0, 0), img); out.save(png_path)


def build_svg(a):
    train = [{'sid': sid, 'gt': os.path.join(a.vfig_root, g), 'img': os.path.join(a.vfig_root, p)} for sid, g, p in read_tsv('svg_train.tsv')]
    miss = [r['sid'] for r in train if not (os.path.exists(r['gt']) and os.path.exists(r['img']))]
    os.makedirs(f'{a.out}/dev_img', exist_ok=True)
    dev = []
    for sid, g in read_tsv('svg_dev.tsv'):
        png = f'{a.out}/dev_img/{os.path.basename(g)[:-4]}.png'
        render_input(os.path.join(a.bench_svgs, g), png)
        dev.append({'sid': sid, 'gt': os.path.join(a.bench_svgs, g), 'img': png})
    return train, dev, miss


def _tikz_item(args):
    """Reference render and input image (150 dpi, long side <= 1024) of one program."""
    sid, code, out = args
    from PIL import Image
    from ragrpo.trace import tikz as T
    pdf, _why = T.compile_pdf(code)
    if pdf is None:
        return None
    img, crop, _s = T.raster(pdf, dpi=150)
    if crop is None:
        return None
    h, w = img.shape[:2]
    if max(h, w) > 1024:
        sc = 1024 / max(h, w)
        img = np.asarray(Image.fromarray(img).resize((max(16, round(w * sc)), max(16, round(h * sc))), Image.BICUBIC))
    tw, th = T.target_size(img.shape[0], img.shape[1])
    an = T.analyse('```latex\n' + code + '```', (tw, th))
    if not an['ok']:
        return None
    Image.fromarray(img).save(f'{out}/img/{sid}_in.png')
    Image.fromarray(an['render']).save(f'{out}/img/{sid}_tgt.png')
    return {'sid': sid, 'code': code, 'img': f'{out}/img/{sid}_in.png', 'tgt': f'{out}/img/{sid}_tgt.png', 'w': tw, 'h': th}


def build_tikz(a):
    import pyarrow.parquet as pq
    os.makedirs(f'{a.out}/img', exist_ok=True)
    cache, res = {}, {}
    for split in ('train', 'dev'):
        jobs = []
        for sid, shard, row in read_tsv(f'tikz_{split}.tsv'):
            if shard not in cache:
                cache[shard] = pq.read_table(os.path.join(a.datikz, shard), columns=['code']).column('code').to_pylist()
            code = cache[shard][int(row)]
            jobs.append((sid, code.strip() + '\n' if split == 'train' else code, a.out))   # matches the paper runs
        with Pool(a.nproc, maxtasksperchild=20) as p:
            res[split] = p.map(_tikz_item, jobs, chunksize=2)
    miss = [j for split in res for j, r in zip(read_tsv(f'tikz_{split}.tsv'), res[split]) if r is None]
    return [r for r in res['train'] if r], [r for r in res['dev'] if r], miss


def _html_item(args):
    """Reference render and input screenshot (long side <= 1280) of one page."""
    sid, code, vp, out = args
    from PIL import Image
    from ragrpo.trace import html as H
    try:
        w, h = H.target_size(vp[1], vp[0])
        an = H.analyse(code, (w, h), vp, want_full=True)
        if not an['ok']:
            return None
        im = Image.fromarray(an['rgb_full'])
        if max(im.size) > 1280:
            s = 1280 / max(im.size)
            im = im.resize((max(1, round(im.size[0] * s)), max(1, round(im.size[1] * s))), Image.LANCZOS)
        im.save(f'{out}/img/{sid}_in.png')
        Image.fromarray(an['render']).save(f'{out}/img/{sid}_tgt.png')
        return {'sid': sid, 'code': code, 'img': f'{out}/img/{sid}_in.png', 'tgt': f'{out}/img/{sid}_tgt.png', 'w': w, 'h': h,
                'viewport': list(vp)}
    except Exception:
        return None


def build_html(a):
    rows = {}
    for l in open(a.websight):
        r = json.loads(l)
        rows[int(r['row'])] = r['text']
    os.makedirs(f'{a.out}/img', exist_ok=True)
    splits = {'train': read_tsv('html_train.tsv'), 'dev': read_tsv('html_dev.tsv')}
    if a.sft:
        splits['sft'] = read_tsv('html_sft.tsv')
    res = {}
    for split, ids in splits.items():
        jobs = [(x[0], rows[int(x[1])], (int(x[2]), int(x[3])), a.out) for x in ids]
        with Pool(a.nproc, maxtasksperchild=300) as p:
            res[split] = p.map(_html_item, jobs, chunksize=4)
    miss = [x[0] for split, ids in splits.items() for x, r in zip(ids, res[split]) if r is None]
    if a.sft:
        from ragrpo.trace import html as H
        conv = lambda r: {'messages': [{'role': 'user', 'content': '<image>' + H.PROMPT.format(W=r['viewport'][0])},
                                       {'role': 'assistant', 'content': '```html\n' + r['code'].strip() + '\n```'}], 'images': [r['img']]}
        sp = {x[0]: x[4] for x in splits['sft']}
        items = [r for r in res['sft'] if r]
        json.dump([conv(r) for r in items if sp[r['sid']] == 'train'], open(f'{a.out}/sft_train.json', 'w'))
        json.dump([conv(r) for r in items if sp[r['sid']] == 'eval'], open(f'{a.out}/sft_eval.json', 'w'))
    return [r for r in res['train'] if r], [r for r in res['dev'] if r], miss


def build_test(a):
    """Test records, one JSON per benchmark in --out. Only the benchmarks whose source is given are built."""
    from ragrpo.trace import svg as S
    done = {}
    for name, src, tsv in (('vfig_bench_test', a.bench_svgs, 'svg_vfig_bench_test.tsv'), ('emoji_test', a.emoji_svgs, 'svg_emoji_test.tsv')):
        if not src:
            continue
        os.makedirs(f'{a.out}/{name}_img', exist_ok=True)
        recs = []
        for sid, g in read_tsv(tsv):
            png = f'{a.out}/{name}_img/{g[:-4]}.png'
            rec = {'sid': sid, 'gt': os.path.join(src, g), 'img': png}
            if name == 'vfig_bench_test':
                render_input(rec['gt'], png)
            else:
                # emoji: the input is the scoring render of the reference at 512 x 512
                from PIL import Image
                sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'eval'))
                import svg_figure as F
                Image.new('RGB', (512, 512), 'white').save(png)
                Image.fromarray(np.asarray(F.prep_figure(rec)['tgt'])[..., :3].astype(np.uint8)).save(png)
            recs.append(rec)
        done[name] = recs
    if a.ood_imgs:
        recs = []
        for sid, f, W, H in read_tsv('svg_vfig_ood_test.tsv'):
            w, h = S.target_size((0, 0, int(W), int(H)))
            recs.append({'sid': sid, 'img': os.path.join(a.ood_imgs, f), 'w': w, 'h': h})
        done['vfig_ood_test'] = recs
    if a.datikz_test:
        import pyarrow.parquet as pq
        code = pq.read_table(a.datikz_test, columns=['code']).column('code').to_pylist()
        os.makedirs(f'{a.out}/datikz_v3_test/img', exist_ok=True)
        rows = read_tsv('tikz_datikz_v3_test.tsv')
        with Pool(a.nproc, maxtasksperchild=20) as p:
            res = p.map(_tikz_item, [(sid, code[int(r)], f'{a.out}/datikz_v3_test') for sid, r, _w, _h in rows], chunksize=2)
        bad = [x[0] for x, r in zip(rows, res) if r is None or (r['w'], r['h']) != (int(x[2]), int(x[3]))]
        if bad:
            print('tikz test items that do not reproduce:', bad)
        done['datikz_v3_test'] = [r for r in res if r]
    if a.d2c:
        n = len([f for f in os.listdir(a.d2c) if f.endswith('.html')])
        done['design2code'] = [{'sid': f'd2c{i:04d}', 'img': os.path.join(a.d2c, f'{i:04d}.png'),
                                'ref_html': os.path.join(a.d2c, f'{i:04d}.html'), 'viewport': [1280, 720]} for i in range(n)]
    for name, recs in done.items():
        json.dump(recs, open(f'{a.out}/{name}.json', 'w'))
        print(f'{name}: {len(recs)}')


def fetch_websight(a):
    from datasets import load_dataset
    ds = load_dataset('HuggingFaceM4/WebSight', 'v0.1', split='train', streaming=True).select_columns(['text'])
    with open(a.out, 'w') as f:
        for i, r in enumerate(ds):
            if i >= a.rows:
                break
            f.write(json.dumps({'row': i, 'text': r['text']}) + '\n')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('domain', choices=['svg', 'tikz', 'html', 'fetch-websight', 'test'])
    ap.add_argument('--out', required=True)
    ap.add_argument('--vfig_root', help='VFIG-Data after VFIG data preparation (svgs/, renders/)')
    ap.add_argument('--bench_svgs', help='directory of the VFIG-Bench reference SVGs')
    ap.add_argument('--datikz', help='directory of the DaTikZ-v3 parquet files')
    ap.add_argument('--websight', help='WebSight v0.1 rows as JSONL (see fetch-websight)')
    ap.add_argument('--emoji_svgs', help='directory of the SVG-Bench svg-emoji test SVGs')
    ap.add_argument('--ood_imgs', help='directory of the VFIG-OOD images')
    ap.add_argument('--datikz_test', help='the DaTikZ-v3 test parquet file (test-00000-of-00001.parquet)')
    ap.add_argument('--d2c', help='Design2Code directory with 0000.html, 0000.png, ...')
    ap.add_argument('--sft', action='store_true')
    ap.add_argument('--rows', type=int, default=70000)
    ap.add_argument('--nproc', type=int, default=8)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    a.out = os.path.abspath(a.out)   # records store absolute paths
    LIMIT[0] = a.limit or None
    if a.domain == 'fetch-websight':
        fetch_websight(a); sys.exit(0)
    if a.domain == 'test':
        os.makedirs(a.out, exist_ok=True); build_test(a); sys.exit(0)
    os.makedirs(a.out, exist_ok=True)
    train, dev, miss = {'svg': build_svg, 'tikz': build_tikz, 'html': build_html}[a.domain](a)
    json.dump(train, open(f'{a.out}/train.json', 'w')); json.dump(dev, open(f'{a.out}/dev.json', 'w'))
    print(f'{a.domain}: train {len(train)}, dev {len(dev)}, missing / failed {len(miss)}')
