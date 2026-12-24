# Diffusion Policy with tactile input (`dp_T`)

- **Experiment:** Diffusion Policy with 23 tactile values, fold A and fold B
- **Responsible:** Mario
- **Hardware:** NVIDIA L20 (SZTU server), shared group settings
- **Settings:** `configs/dp_T_foldA.json` and `dp_T_foldB.json` unchanged (50,000 steps, batch size 8, seed 1000)
- **Evaluation:** `eval_offline.py` with fixed noise seeds (branch `tactile-cond`, commit `30bfdb0`)

## Results

Primary metric: decision just before the heavy and normal movements separate (`divergence_onset - 1`).

| | Heavy correct | Normal correct | Total | At the branch frame |
|---|---:|---:|---:|---:|
| [Fold A](foldA/eval_results.md) | 4 / 17 | 7 / 20 | 11 / 37 (30%) | 3 / 37 |
| [Fold B](foldB/eval_results.md) | 2 / 20 | 21 / 21 | 23 / 41 (56%) | 22 / 41 |
| **Both** | **6 / 37** | **28 / 41** | **34 / 78 (44%)** | **25 / 78 (32%)** |

Always answering "normal" would give 41 / 78 (53%). Diffusion Policy without touch also reaches 34 / 78
(branch `dp-no-tactile`), so this run shows no benefit from touch.

- In fold A most decisions are the wrong way round, at the branch frame 34 of 37. We do not know why.
- Swapping in the touch values of the other box type changes 9 of 78 decisions. In fold A it changes 5 of 37, the same
  number as only changing the random noise.

## Limits

- One training run per fold.
- Offline evaluation only, no real robot.
- Compare decision times only with `dp_N`, not with ACT, because the prediction horizons differ (63 vs. 100 steps).
- Each recording session contains only one box type, so the model can learn the session instead of the box.
- State normalization used the statistics of all 78 recordings, not only the training recordings.

The checkpoints are too large for the repository. Ask Mario if you need them.
