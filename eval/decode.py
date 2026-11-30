"""Greedy vLLM decoding of a benchmark into the predictions JSONL the scorers read. Needs one GPU.

  python eval/decode.py --domain svg|tikz|html --model START_MODEL [--lora ADAPTER_DIR] --records RECORDS.json --out PRED.jsonl

Prompts, token limits and engine settings match the paper numbers. SVG replies are kept even when truncated.
TikZ and HTML replies that hit the token limit count as failures.
"""
import argparse
import json
import os

os.environ.setdefault('VLLM_USE_FLASHINFER_SAMPLER', '0')   # its capability check fails on some GPUs

import common as C

SVG_PROMPT = ('Generate the SVG code for this image. The image is {W}x{H} pixels; '
              'use viewBox="0 0 {W} {H}".')
SETTINGS = {'svg': dict(max_tokens=6144, repetition_penalty=1.0, keep_length=True),
            'tikz': dict(max_tokens=4096, repetition_penalty=1.05, keep_length=False),
            'html': dict(max_tokens=8192, repetition_penalty=1.0, keep_length=False)}


def byte_table(tok):
    """token id -> its bytes (b'' for special tokens)."""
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


def prompt_text(domain, rec):
    from PIL import Image
    if domain == 'svg':
        W0, H0 = Image.open(rec['img']).size
        return SVG_PROMPT.format(W=W0, H=H0)
    if domain == 'tikz':
        from ragrpo.trace import tikz as T
        return T.PROMPT
    from ragrpo.trace import html as H
    return H.PROMPT.format(W=(rec.get('viewport') or [1280])[0])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--domain', required=True, choices=sorted(SETTINGS))
    ap.add_argument('--model', required=True, help='start model (HF directory or hub id)')
    ap.add_argument('--lora', help='LoRA adapter trained from it (omit to decode the start model)')
    ap.add_argument('--records', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--gpu-util', type=float, default=0.6)
    ap.add_argument('--batch', type=int, default=64)
    a = ap.parse_args()
    from PIL import Image
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    st = SETTINGS[a.domain]
    recs = C.load_records(a.records)
    tok = AutoProcessor.from_pretrained(a.model).tokenizer
    BT = byte_table(tok)
    llm = LLM(model=a.model, enable_lora=True, max_lora_rank=32, max_loras=1, gpu_memory_utilization=a.gpu_util,
              max_model_len=16384, limit_mm_per_prompt={'image': 1}, seed=0,
              enforce_eager=True, attention_backend='TRITON_ATTN', mm_encoder_attn_backend='TORCH_SDPA')
    sp = SamplingParams(n=1, temperature=0.0, top_p=1.0, max_tokens=st['max_tokens'], seed=0,
                        repetition_penalty=st['repetition_penalty'])
    lora = LoRARequest('adapter', 1, os.path.abspath(a.lora)) if a.lora else None
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'w') as fo:
        for b in range(0, len(recs), a.batch):
            batch = recs[b:b + a.batch]
            ins = [{'prompt': tok.apply_chat_template([{'role': 'user', 'content': [
                        {'type': 'image'}, {'type': 'text', 'text': prompt_text(a.domain, r)}]}],
                        tokenize=False, add_generation_prompt=True),
                    'multi_modal_data': {'image': Image.open(r['img']).convert('RGB')}} for r in batch]
            for r, o in zip(batch, llm.generate(ins, sp, lora_request=lora, use_tqdm=False)):
                c = o.outputs[0]
                if a.domain == 'svg':
                    text = b''.join(BT[t] for t in c.token_ids if t < len(BT)).decode('utf-8', 'replace')
                else:
                    text = tok.decode(c.token_ids, skip_special_tokens=True) if c.finish_reason == 'stop' else ''
                fo.write(json.dumps({'id': r['sid'], 'prediction': text}) + '\n')
            print(f'{min(b + a.batch, len(recs))}/{len(recs)}', flush=True)
    print('wrote', a.out)


if __name__ == '__main__':
    main()
