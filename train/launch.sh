#!/bin/bash
# One GRPO / RA-GRPO run: a vLLM server per GPU, a 2-step smoke run, then the full run.
#   GPUS=0,1 train/launch.sh CONFIG {grpo|ragrpo} OUT_DIR [--set key=value ...]
# Env: GPUS (default 0,1), TRAIN_PY, VLLM_PY, BASE_PORT (default 8100), SKIP_SMOKE=1.
set -u
CONFIG=$1; CREDIT=$2; OUT=$3; shift 3; EXTRA=("$@")
ROOT=$(cd "$(dirname "$0")/.." && pwd)
IFS=',' read -ra G <<< "${GPUS:-0,1}"; N=${#G[@]}
TPY=${TRAIN_PY:-python}; VPY=${VLLM_PY:-python}; BP=${BASE_PORT:-8100}
export FONTCONFIG_FILE=${FONTCONFIG_FILE:-$ROOT/assets/fonts_score.conf}
MODEL=$($TPY -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['model'])" "$CONFIG")
mkdir -p "$OUT/logs"
SP=()
for r in $(seq 0 $((N - 1))); do
  rm -f "$OUT/logs/ready$r"
  CUDA_VISIBLE_DEVICES=${G[$r]} nohup $VPY "$ROOT/train/gen_server.py" --port $((BP + r)) --model "$MODEL" \
    --ready "$OUT/logs/ready$r" > "$OUT/logs/gen$r.log" 2>&1 &
  SP+=($!); sleep 25                     # stagger vLLM inits
done
cleanup() { for p in "${SP[@]}"; do pkill -P "$p" 2>/dev/null; kill "$p" 2>/dev/null; done; }   # engine child first
trap cleanup EXIT
for i in $(seq 1 180); do
  n=0; for r in $(seq 0 $((N - 1))); do [ -f "$OUT/logs/ready$r" ] && n=$((n + 1)); done
  [ $n = $N ] && break; sleep 5
done
[ $n = $N ] || { echo "rollout servers not ready ($n/$N)"; exit 1; }

run() {  # out_dir lora_base_id dist_port [extra --set]
  local d=$1 lb=$2 dp=$3; shift 3; rm -rf "$d"; mkdir -p "$d"; local pids=()
  for r in $(seq 0 $((N - 1))); do
    CUDA_VISIBLE_DEVICES=${G[$r]} LORA_BASE_ID=$lb $TPY "$ROOT/train/grpo.py" --config "$CONFIG" --credit "$CREDIT" \
      --rank $r --world $N --gen_port $((BP + r)) --dist_port $dp --out "$d" "${EXTRA[@]}" "$@" > "$d/stdout_r$r.log" 2>&1 &
    pids+=($!)
  done
  local ok=0; for p in "${pids[@]}"; do wait "$p" || ok=1; done; return $ok
}

if [ -z "${SKIP_SMOKE:-}" ]; then
  # smoke run gate: SVG dev LPIPS < 0.30, TikZ / HTML render rate >= 0.3 and LPIPS < 0.7
  run "$OUT/smoke" 1 $((BP + 100)) --set steps=2 eval_every=2 dev_n=4 || { echo "smoke run failed"; exit 1; }
  $TPY - "$OUT/smoke/dev_summary.jsonl" "$CONFIG" <<'EOF' || { echo "smoke gate failed"; exit 1; }
import json, sys, yaml
s = json.loads(open(sys.argv[1]).readline()); dom = yaml.safe_load(open(sys.argv[2]))['domain']
lp = s['lpips_valid'] if s['lpips_valid'] is not None else 9
sys.exit(0 if (lp < 0.30 if dom == 'svg' else (s['render'] >= 0.3 and lp < 0.7)) else 1)
EOF
fi
run "$OUT/run" 100000 $((BP + 101))
