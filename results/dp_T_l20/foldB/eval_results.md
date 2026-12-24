# Offline Evaluation: `dp_T_foldB`

- **Policy:** `diffusion` · **Tactile:** `True` · **Fold:** `foldB`
- **Checkpoint:** `outputs/train/dp_T_foldB/checkpoints/last/pretrained_model`
- **Horizon / n_obs_steps:** `63` / `2` (`dp_eval_horizon=63`)
- **Test episodes:** `41` (stride `1`)
- **Selected arm joints for projection:** `[0, 1, 2, 3, 4, 5, 6]`

## Decision Metrics (strictly observations ≤ `branch_frame_rel`)

- **Divergence onset (train-only):** `+29 fr` relative to `lift_start_rel` (triggered by `['left_arm_joint_6']`)

| Metric | Value |
|---|---:|
| **Accuracy at `divergence_onset - 1` (primary)** | **0.5610** (23/41) |
| Heavy / Normal accuracy at `divergence_onset - 1` | 0.1000 / 1.0000 |
| Accuracy at `branch_frame_rel` (secondary) | 0.5366 (22/41) |
| Heavy / Normal accuracy at branch | 0.0500 / 1.0000 |
| Decision time vs. liftoff (mean ± std, frames) | -12.95 ± 19.53 (n=22) |
| Decision time vs. liftoff (median, frames) | -20.0 |

## Action L1 Error by Phase (step 0 / chunk mean, rad)

| Phase | Step-0 L1 | Chunk-Mean L1 | Count |
|---|---:|---:|---:|
| `approach` | 0.0167 | 0.0520 | 295 |
| `grasp_to_lift` | 0.0127 | 0.0251 | 1074 |
| `lift_to_branch` | 0.0137 | 0.0360 | 1919 |
| `post_branch` | 0.0180 | 0.0501 | 664 |
| Noise-floor flip rate at `divergence_onset - 1` (same input, diff seed) | 0.0000 |
| Noise-floor flip rate at `branch_frame_rel` (same input, diff seed) | 0.0000 |

## Tactile Perturbation / Swap Tests (at `divergence_onset - 1`)

| Perturbation | Flip Rate | Flip-to-Opposite Rate | Tested |
|---|---:|---:|---:|
| `swap_other_class` | 0.0976 | 0.5366 | 41 |
| `zero_tactile` | 0.0488 | n/a | 41 |
| `class_mean_other` | 0.0488 | 0.4878 | 41 |

## Tactile Perturbation / Swap Tests (at `branch_frame_rel`)

| Perturbation | Flip Rate | Flip-to-Opposite Rate | Tested |
|---|---:|---:|---:|
| `swap_other_class` | 0.0732 | 0.5366 | 41 |
| `zero_tactile` | 0.0244 | n/a | 41 |
| `class_mean_other` | 0.0244 | 0.4878 | 41 |
