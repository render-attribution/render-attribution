"""vLLM rollout server, one per GPU (run from the vLLM environment).

Returns sampled token ids and its own prompt ids, so the trainer can check that tokenisations agree.
"""
import argparse
import os
import sys
import time
from multiprocessing.connection import Listener

from PIL import Image

os.environ.setdefault('VLLM_USE_FLASHINFER_SAMPLER', '0')

ap = argparse.ArgumentParser()
ap.add_argument('--port', type=int, required=True)
ap.add_argument('--model', required=True)
ap.add_argument('--ready', required=True, help='file written once the engine is up')
ap.add_argument('--util', type=float, default=0.35, help='GPU memory share (the trainer shares the GPU)')
ap.add_argument('--max_images', type=int, default=2)
a = ap.parse_args()

from vllm import LLM, SamplingParams              # noqa: E402
from vllm.lora.request import LoRARequest         # noqa: E402

# enforce_eager: CUDA graphs gave wrong image features on sm120 GPUs
llm = LLM(model=a.model, enable_lora=True, max_lora_rank=32, max_loras=1, gpu_memory_utilization=a.util,
          max_model_len=16384, limit_mm_per_prompt={'image': a.max_images}, seed=0,
          enforce_eager=True, attention_backend='TRITON_ATTN', mm_encoder_attn_backend='TORCH_SDPA')
lis = Listener(('127.0.0.1', a.port), authkey=b'ragrpo')
open(a.ready, 'w').write(str(os.getpid()))
print('ready', flush=True)
while True:
    conn = lis.accept()
    try:
        while True:
            try:
                req = conn.recv()
            except EOFError:
                break
            if req == 'quit':
                conn.close(); sys.exit(0)
            t = time.time()
            ins = [{'prompt': p, 'multi_modal_data': {'image': Image.open(im).convert('RGB')}}
                   for p, im in zip(req['prompts'], req['images'])]
            sp = SamplingParams(n=req['n'], temperature=req['temperature'], top_p=req['top_p'],
                                max_tokens=req['max_tokens'], seed=req['seed'])
            lr = LoRARequest(*req['lora']) if req.get('lora') else None
            outs = llm.generate(ins, sp, lora_request=lr, use_tqdm=False)
            conn.send([{'prompt_ids': list(o.prompt_token_ids),
                        'outs': [{'ids': list(c.token_ids), 'finish': c.finish_reason} for c in o.outputs]}
                       for o in outs])
            print('served %d x %d in %.1fs' % (len(ins), req['n'], time.time() - t), flush=True)
    finally:
        try:
            conn.close()
        except Exception:
            pass
