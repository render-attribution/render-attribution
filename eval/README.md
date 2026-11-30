# Evaluation

These scripts compute every number in the result tables. Scoring runs on the CPU, and `decode.py` needs one GPU. Run them from the repository root.

```
decode.py                        runs a model on a benchmark and saves its replies
svg_metrics.py                   SVG table
tikz_metrics.py                  TikZ table
html_metrics.py, d2c_official.py HTML table, with the official Design2Code scorer
code_structure.py                code structure table
bootstrap.py                     the "Gain over GRPO" rows with 95% intervals
```

All renders use the fonts in `assets/fonts_score.conf`. Other fonts change how text looks and so change the SVG and HTML scores.

## Inputs

Each model gives one JSONL file per benchmark, with one line per test item that holds the item id and the raw model reply. The scripts pull the code out of the reply. A missing or failed reply counts as a failure and is never dropped.

Each benchmark is a JSON list with one entry per item. It holds the input image and the reference code, or only the image for VFIG-OOD. `data/README.md` explains how to build these files.

## Extra downloads

- DreamSim 0.2.1, `facebook/dinov2-base` and `google/siglip-so400m-patch14-384` download themselves on first use.
- cBLEU and TED use code from https://github.com/potamides/DeTikZify. Clone it and set `DETIKZIFY_DIR` to `<clone>/detikzify`.
- The HTML table uses the official scorer from https://github.com/NoviScl/Design2Code. Clone it, apply `eval/assets/design2code_indent_fix.patch` and set `D2C_REPO` to the clone.
- TikZ needs tectonic.

## Commands

First run each model on the benchmark. `decode.py` needs the vLLM environment, and the scoring scripts the training environment. Use our adapters from `checkpoints/` or your own from `runs/.../run/stepN`, and leave out `--lora` to run the start model.

```
python eval/decode.py --domain svg  --model models/VFIG-4B      --lora checkpoints/RA-GRPO-SVG-4B  --records data/vfig_bench_test.json --out preds/svg_vfig_ragrpo.jsonl
python eval/decode.py --domain tikz --model models/SciTikZer-4B --lora checkpoints/RA-GRPO-TikZ-4B --records data/datikz_v3_test.json --out preds/tikz_ragrpo.jsonl
python eval/decode.py --domain html --model models/HTML-SFT-4B  --lora checkpoints/RA-GRPO-HTML-4B --records data/design2code.json --out preds/html_ragrpo.jsonl
```

Then score the replies. The GRPO rows work the same way with the GRPO replies.

```
python eval/svg_metrics.py --records data/vfig_bench_test.json --pred preds/svg_vfig_ragrpo.jsonl --out scores/svg_vfig_ragrpo
python eval/tikz_metrics.py score --records data/datikz_v3_test.json --pred preds/tikz_ragrpo.jsonl --out scores/tikz_ragrpo
python eval/html_metrics.py --records data/design2code.json --pred preds/html_ragrpo.jsonl --out scores/html_ragrpo --d2c-repo $D2C_REPO
```

Run the SVG commands once for each of VFIG-Bench, VFIG-OOD and SVG-Bench Emoji. For the "Gain over GRPO" rows, compare the two score folders.

```
python eval/bootstrap.py --table svg --a scores/svg_vfig_grpo --b scores/svg_vfig_ragrpo
```

The code structure table scores six SVG models together.

```
S="base=preds/svg_vfig_start.jsonl grpo_app=preds/svg_vfig_grpo.jsonl grpo_code=preds/svg_vfig_grpo_code.jsonl \
   ragrpo_app=preds/svg_vfig_ragrpo.jsonl ragrpo_code_nostruct=preds/svg_vfig_ragrpo_code_nostruct.jsonl ragrpo_code=preds/svg_vfig_ragrpo_code.jsonl"
python eval/code_structure.py rel --records data/vfig_bench_test.json --out scores/code $S
python eval/code_structure.py vec --records data/vfig_bench_test.json --out scores/code $S
python eval/code_structure.py table --out scores/code --systems base,grpo_app,grpo_code,ragrpo_app,ragrpo_code_nostruct,ragrpo_code
```

The `vec` step takes a few hours on four CPU cores. The "agent edits" column of this table needs an editing agent and a judge, so it is not included here.

Cairo can render text a few pixels differently from run to run. This moves single SVG scores a little, but not the means.
