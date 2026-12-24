# Offline Evaluation: `dp_T_foldA`

- **Policy:** `diffusion` · **Tactile:** `True` · **Fold:** `foldA`
- **Checkpoint:** `outputs/train/dp_T_foldA/checkpoints/last/pretrained_model`
- **Horizon / n_obs_steps:** `63` / `2` (`dp_eval_horizon=63`)
- **Test episodes:** `37` (stride `1`)
- **Selected arm joints for projection:** `[0, 1, 2, 3, 4, 5, 6]`

## Decision Metrics (strictly observations ≤ `branch_frame_rel`)

- **Divergence onset (train-only):** `+16 fr` relative to `lift_start_rel` (triggered by `['left_arm_joint_6']`)

| Metric | Value |
|---|---:|
| **Accuracy at `divergence_onset - 1` (primary)** | **0.2973** (11/37) |
| Heavy / Normal accuracy at `divergence_onset - 1` | 0.2353 / 0.3500 |
| Accuracy at `branch_frame_rel` (secondary) | 0.0811 (3/37) |
| Heavy / Normal accuracy at branch | 0.1176 / 0.0500 |
| Decision time vs. liftoff (mean ± std, frames) | 34.33 ± 4.11 (n=3) |
| Decision time vs. liftoff (median, frames) | 35.0 |

## Action L1 Error by Phase (step 0 / chunk mean, rad)

| Phase | Step-0 L1 | Chunk-Mean L1 | Count |
|---|---:|---:|---:|
| `approach` | 0.0239 | 0.0655 | 191 |
| `grasp_to_lift` | 0.0157 | 0.0248 | 877 |
| `lift_to_branch` | 0.0144 | 0.0398 | 1824 |
| `post_branch` | 0.0216 | 0.0655 | 639 |
| Noise-floor flip rate at `divergence_onset - 1` (same input, diff seed) | 0.1351 |
| Noise-floor flip rate at `branch_frame_rel` (same input, diff seed) | 0.0811 |

## Tactile Perturbation / Swap Tests (at `divergence_onset - 1`)

| Perturbation | Flip Rate | Flip-to-Opposite Rate | Tested |
|---|---:|---:|---:|
| `swap_other_class` | 0.1351 | 0.7838 | 37 |
| `zero_tactile` | 0.1351 | n/a | 37 |
| `class_mean_other` | 0.1351 | 0.8378 | 37 |

## Tactile Perturbation / Swap Tests (at `branch_frame_rel`)

| Perturbation | Flip Rate | Flip-to-Opposite Rate | Tested |
|---|---:|---:|---:|
| `swap_other_class` | 0.0541 | 0.9189 | 37 |
| `zero_tactile` | 0.1081 | n/a | 37 |
| `class_mean_other` | 0.0270 | 0.9459 | 37 |
