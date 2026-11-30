# IR4RL

IR4RL (Kaduri et al., 2026) renders every prefix of a program during training and rewards each step by how much it improves the render. There is no public code, so this folder is our own version for TikZ. We use it for the IR4RL row of the TikZ table.

## Files

```
selfsim.py           the Self-Sim reward of IR4RL and the rendering of program prefixes
credit.py            the process advantage for each token
hook.py              how the trainer adds the process advantage to the GRPO advantage
extract_encoder.py   extracts the image encoder that Self-Sim needs from DeTikZify-v2
tikz_ir4rl.yaml      the config of our run
```

All prefixes of a program are cropped like the final program, so short prefixes are not stretched. The IR4RL paper leaves this open, and cropping favors IR4RL.

## Running it

The run uses the same start model, data and number of steps as our GRPO and RA-GRPO TikZ runs. Only the reward and the credit are different.

```
python baselines/ir4rl/extract_encoder.py --src DETIKZIFY_V2_8B --out models/detikzify-v2-vision
SELFSIM_ENCODER=models/detikzify-v2-vision train/launch.sh baselines/ir4rl/tikz_ir4rl.yaml ir4rl runs/tikz_ir4rl
```

IR4RL compiles a median of 22 prefixes for each sample, so each training step takes about 1.8 times as long as RA-GRPO.
