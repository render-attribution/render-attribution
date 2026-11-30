# HTML start model

There is no public 4B model that turns a screenshot into HTML, so we fine-tune Qwen3-VL-4B-Instruct on 44k WebSight pages and start the HTML runs from it.

1. Build the data. This writes `data/html/sft_train.json` and `data/html/sft_eval.json`.

   ```
   python data/build_records.py html --websight rows.jsonl --out data/html --sft
   ```

   We already removed pages that are the same as or close to any training, dev or test page.

2. Train with [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory).

   ```
   llamafactory-cli train train/sft_html/html_sft.yaml
   ```

3. Merge the LoRA weights into `models/HTML-SFT-4B`.

   ```
   llamafactory-cli export train/sft_html/html_merge.yaml
   ```
