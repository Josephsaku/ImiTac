# Offline Evaluation: `act_T_foldB`

- **Policy:** `act` · **Tactile:** `True` · **Fold:** `foldB`
- **Checkpoint:** `outputs/act_T_foldB/checkpoints/050000/pretrained_model`
- **Horizon / n_obs_steps:** `100` / `1`
- **Test episodes:** `41` (stride `1`)
- **Selected arm joints for projection:** `[0, 1, 2, 3, 4, 5, 6]`

## Decision Metrics (strictly observations ≤ `branch_frame_rel`)

- **Divergence onset (train-only):** `+29 fr` relative to `lift_start_rel` (triggered by `['left_arm_joint_6']`)

| Metric | Value |
|---|---:|
| **Accuracy at `divergence_onset - 1` (primary)** | **0.5122** (21/41) |
| Heavy / Normal accuracy at `divergence_onset - 1` | 0.0000 / 1.0000 |
| Accuracy at `branch_frame_rel` (secondary) | 0.5122 (21/41) |
| Heavy / Normal accuracy at branch | 0.0000 / 1.0000 |
| Decision time vs. liftoff (mean ± std, frames) | -22.05 ± 11.74 (n=21) |
| Decision time vs. liftoff (median, frames) | -25.0 |

## Action L1 Error by Phase (step 0 / chunk mean, rad)

| Phase | Step-0 L1 | Chunk-Mean L1 | Count |
|---|---:|---:|---:|
| `approach` | 0.0293 | 0.0785 | 295 |
| `grasp_to_lift` | 0.0345 | 0.0514 | 1074 |
| `lift_to_branch` | 0.0258 | 0.0733 | 1919 |
| `post_branch` | 0.0271 | 0.0694 | 664 |

## Tactile Perturbation / Swap Tests (at `divergence_onset - 1`)

| Perturbation | Flip Rate | Flip-to-Opposite Rate | Tested |
|---|---:|---:|---:|
| `swap_other_class` | 0.0244 | 0.5122 | 41 |
| `zero_tactile` | 0.0244 | n/a | 41 |
| `class_mean_other` | 0.0244 | 0.5122 | 41 |

## Tactile Perturbation / Swap Tests (at `branch_frame_rel`)

| Perturbation | Flip Rate | Flip-to-Opposite Rate | Tested |
|---|---:|---:|---:|
| `swap_other_class` | 0.0488 | 0.5366 | 41 |
| `zero_tactile` | 0.0244 | n/a | 41 |
| `class_mean_other` | 0.0488 | 0.5366 | 41 |
