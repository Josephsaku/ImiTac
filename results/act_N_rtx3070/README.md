# ACT without tactile input (`act_N`)

- **Experiment:** ACT without tactile input, fold A and fold B
- **Responsible:** Andreas
- **Hardware:** RTX 3070 (Andreas's PC), shared group settings
- **Settings:** `configs/act_N_foldA.json` and `act_N_foldB.json` unchanged (50,000 steps, batch size 8, seed 1000), code at commit `f9c3a28`

## Results

Primary metric: decision just before the heavy and normal movements separate (`divergence_onset - 1`).

| | Heavy correct | Normal correct | Total | At the branch frame |
|---|---:|---:|---:|---:|
| [Fold A](foldA/eval_results.md) | 5 / 17 | 13 / 20 | 18 / 37 (49%) | 20 / 37 |
| [Fold B](foldB/eval_results.md) | 0 / 20 | 20 / 21 | 20 / 41 (49%) | 20 / 41 |
| **Both** | **5 / 37** | **33 / 41** | **38 / 78 (49%)** | **40 / 78 (51%)** |

Always answering "normal" would give 41 / 78 (53%). On these unseen sessions the model is not better than guessing,
and it answers "normal" too often.

## Limits

- One training run per fold. Other `act_N` runs in the group with the same settings reach 53% to 60%
  (branches `Lau` and `tactile-cond`), so a single run can differ by several points.
- Offline evaluation only, no real robot.
- Each recording session contains only one box type, so the model can learn the session instead of the box.
  Tests of this are on the branch `no-tactile-analysis`.

The checkpoints are too large for the repository. Ask Andreas if you need them.
