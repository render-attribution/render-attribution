# Data

This folder lists the images used for training and testing. We only give ids into public datasets, not the images or programs themselves. `build_records.py` turns the ids back into training records.

## Training sets

```
svg_train.tsv     2,906 SVG figures from VFIG-Data
svg_dev.tsv       40 SVG figures from VFIG-Bench, only for the curves logged during training
tikz_train.tsv    3,094 TikZ programs from the DaTikZ-v3 train split
tikz_dev.tsv      40 TikZ programs from the DaTikZ-v3 test split, only for training curves
html_train.tsv    2,908 web pages from WebSight v0.1
html_dev.tsv      120 web pages from WebSight v0.1, only for training curves
html_sft.tsv      44,165 web pages from WebSight v0.1 for training the HTML start model
```

The lists are already filtered. We keep SVG figures that fit the token limit, TikZ programs that compile and can be traced, and HTML pages that render with at least two elements.

To rebuild the records, run

```
python data/build_records.py svg  --vfig_root VFIG_DATA --bench_svgs VFIG_BENCH_SVGS --out data/svg
python data/build_records.py tikz --datikz DATIKZ_V3_PARQUET_DIR --out data/tikz
python data/build_records.py fetch-websight --out data/websight_rows.jsonl
python data/build_records.py html --websight data/websight_rows.jsonl --out data/html
```

TikZ needs tectonic. HTML needs Chromium and the files in `assets/html/`. The script reproduces the records of our runs.

## Test sets

```
svg_vfig_bench_test.tsv     200 figures from VFIG-Bench
svg_vfig_ood_test.tsv       198 images from VFIG-OOD
svg_emoji_test.tsv          200 emoji from SVG-Bench
tikz_datikz_v3_test.tsv     519 programs from the DaTikZ-v3 test split
```

For Design2Code we use all 484 pages, so there is no list. To build the test records, run

```
python data/build_records.py test --out data --bench_svgs VFIG_BENCH_SVGS --emoji_svgs SVG_BENCH_EMOJI_SVGS \
    --ood_imgs VFIG_OOD_IMAGES --datikz_test DATIKZ_V3_TEST_PARQUET --d2c DESIGN2CODE_DIR
```

This writes `vfig_bench_test.json`, `vfig_ood_test.json`, `emoji_test.json`, `datikz_v3_test.json` and `design2code.json`, the files that `eval/README.md` uses. Leave out a source to skip that benchmark.

## Start models

We start from VFIG-4B for SVG, SciTikZer-4B for TikZ and our HTML model Qwen3-VL-4B-SFT-HTML (see `train/sft_html/`). Put them under `models/` with the names used in `train/configs/`.
