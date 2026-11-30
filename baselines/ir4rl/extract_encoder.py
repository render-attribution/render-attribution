"""Extract the Self-Sim encoder (SigLIP vision tower) from nllg/detikzify-v2-8b.

    python extract_encoder.py --src <local snapshot of nllg/detikzify-v2-8b> --out models/detikzify-v2-vision
"""
import argparse
import json
import os

PREFIX = 'model.vision_model.'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    from safetensors import safe_open
    from safetensors.torch import save_file
    wm = json.load(open(os.path.join(a.src, 'model.safetensors.index.json')))['weight_map']
    keys = [k for k in wm if k.startswith(PREFIX)]
    sd = {}
    for shard in sorted({wm[k] for k in keys}):
        with safe_open(os.path.join(a.src, shard), 'pt') as f:
            for k in keys:
                if wm[k] == shard:
                    sd[k[len(PREFIX):]] = f.get_tensor(k)
    os.makedirs(a.out, exist_ok=True)
    save_file(sd, os.path.join(a.out, 'model.safetensors'))
    cfg = json.load(open(os.path.join(a.src, 'config.json')))['vision_config']
    json.dump(cfg, open(os.path.join(a.out, 'source_vision_config.json'), 'w'), indent=1)
    print(len(sd), 'tensors ->', a.out)


if __name__ == '__main__':
    main()
