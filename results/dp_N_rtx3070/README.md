# Diffusion Policy without tactile input (`dp_N`)

- **Experiment:** Diffusion Policy without tactile input, fold A and fold B
- **Responsible:** Jonathan
- **Hardware:** RTX 3070 (Andreas's PC), shared group settings
- **Settings:** `configs/dp_N_foldA.json` and `dp_N_foldB.json` unchanged (50,000 steps, batch size 8, seed 1000), code at commit `f9c3a28`

## Results

Primary metric: decision just before the heavy and normal movements separate (`divergence_onset - 1`).

| | Heavy correct | Normal correct | Total | At the branch frame |
|---|---:|---:|---:|---:|
| [Fold A](foldA/eval_results.md) | 3 / 17 | 14 / 20 | 17 / 37 (46%) | 18 / 37 |
| [Fold B](foldB/eval_results.md) | 0 / 20 | 17 / 21 | 17 / 41 (41%) | 20 / 41 |
| **Both** | **3 / 37** | **31 / 41** | **34 / 78 (44%)** | **38 / 78 (49%)** |

Always answering "normal" would give 41 / 78 (53%). On these unseen sessions the model is not better than guessing,
and it answers "normal" too often.

## Limits

- One training run per fold.
- Offline evaluation only, no real robot.
- Compare decision times only with `dp_T`, not with ACT, because the prediction horizons differ (63 vs. 100 steps).
- Each recording session contains only one box type, so the model can learn the session instead of the box.
  Tests of this are on the branch `no-tactile-analysis`.

The checkpoints are too large for the repository. Ask Andreas if you need them.
