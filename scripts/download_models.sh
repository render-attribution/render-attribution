#!/usr/bin/env bash
# Download the start models (models/) and the RA-GRPO adapters (checkpoints/) used by the configs and eval/README.md.
# Uses the `hf` command of huggingface_hub (installed with requirements.txt). Run from the repository root.
set -euo pipefail
dl() { hf download "$1" --local-dir "$2"; }
dl XunmeiLiu/VFIG-4B                         models/VFIG-4B
dl JackieLin0123/SciTikZer-4B                models/SciTikZer-4B
dl render-attribution/Qwen3-VL-4B-SFT-HTML           models/HTML-SFT-4B
for m in RA-GRPO-SVG-4B RA-GRPO-SVG-Code-4B RA-GRPO-TikZ-4B RA-GRPO-HTML-4B; do
  dl render-attribution/$m checkpoints/$m
done
