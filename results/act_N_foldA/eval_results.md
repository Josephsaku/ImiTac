# Offline Evaluation: `act_N_foldA`

- **Policy:** `act` · **Tactile:** `False` · **Fold:** `foldA`
- **Checkpoint:** `outputs/act_N_foldA/checkpoints/050000/pretrained_model`
- **Horizon / n_obs_steps:** `100` / `1`
- **Test episodes:** `37` (stride `1`)
- **Selected arm joints for projection:** `[0, 1, 2, 3, 4, 5, 6]`

## Decision Metrics (strictly observations ≤ `branch_frame_rel`)

- **Divergence onset (train-only):** `+16 fr` relative to `lift_start_rel` (triggered by `['left_arm_joint_6']`)

| Metric | Value |
|---|---:|
| **Accuracy at `divergence_onset - 1` (primary)** | **0.5676** (21/37) |
| Heavy / Normal accuracy at `divergence_onset - 1` | 0.4706 / 0.6500 |
| Accuracy at `branch_frame_rel` (secondary) | 0.4865 (18/37) |
| Heavy / Normal accuracy at branch | 0.5294 / 0.4500 |
| Decision time vs. liftoff (mean ± std, frames) | 2.83 ± 26.72 (n=18) |
| Decision time vs. liftoff (median, frames) | 12.0 |

## Action L1 Error by Phase (step 0 / chunk mean, rad)

| Phase | Step-0 L1 | Chunk-Mean L1 | Count |
|---|---:|---:|---:|
| `approach` | 0.0386 | 0.0822 | 191 |
| `grasp_to_lift` | 0.0235 | 0.0398 | 877 |
| `lift_to_branch` | 0.0223 | 0.0563 | 1824 |
| `post_branch` | 0.0357 | 0.0918 | 639 |
