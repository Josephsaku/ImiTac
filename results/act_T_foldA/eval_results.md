# Offline Evaluation: `act_T_foldA`

- **Policy:** `act` · **Tactile:** `True` · **Fold:** `foldA`
- **Checkpoint:** `outputs/act_T_foldA/checkpoints/050000/pretrained_model`
- **Horizon / n_obs_steps:** `100` / `1`
- **Test episodes:** `37` (stride `1`)
- **Selected arm joints for projection:** `[0, 1, 2, 3, 4, 5, 6]`

## Decision Metrics (strictly observations ≤ `branch_frame_rel`)

- **Divergence onset (train-only):** `+16 fr` relative to `lift_start_rel` (triggered by `['left_arm_joint_6']`)

| Metric | Value |
|---|---:|
| **Accuracy at `divergence_onset - 1` (primary)** | **0.8108** (30/37) |
| Heavy / Normal accuracy at `divergence_onset - 1` | 1.0000 / 0.6500 |
| Accuracy at `branch_frame_rel` (secondary) | 0.8108 (30/37) |
| Heavy / Normal accuracy at branch | 0.9412 / 0.7000 |
| Decision time vs. liftoff (mean ± std, frames) | -19.50 ± 11.91 (n=30) |
| Decision time vs. liftoff (median, frames) | -24.5 |

## Action L1 Error by Phase (step 0 / chunk mean, rad)

| Phase | Step-0 L1 | Chunk-Mean L1 | Count |
|---|---:|---:|---:|
| `approach` | 0.0436 | 0.0827 | 191 |
| `grasp_to_lift` | 0.0313 | 0.0432 | 877 |
| `lift_to_branch` | 0.0293 | 0.0531 | 1824 |
| `post_branch` | 0.0421 | 0.0957 | 639 |

## Tactile Perturbation / Swap Tests (at `divergence_onset - 1`)

| Perturbation | Flip Rate | Flip-to-Opposite Rate | Tested |
|---|---:|---:|---:|
| `swap_other_class` | 0.0541 | 0.2432 | 37 |
| `zero_tactile` | 0.0811 | n/a | 37 |
| `class_mean_other` | 0.0811 | 0.2703 | 37 |

## Tactile Perturbation / Swap Tests (at `branch_frame_rel`)

| Perturbation | Flip Rate | Flip-to-Opposite Rate | Tested |
|---|---:|---:|---:|
| `swap_other_class` | 0.0270 | 0.2162 | 37 |
| `zero_tactile` | 0.0541 | n/a | 37 |
| `class_mean_other` | 0.0270 | 0.2162 | 37 |
