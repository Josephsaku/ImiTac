# Offline Evaluation: `act_N_foldA`

- **Policy:** `act` · **Tactile:** `False` · **Fold:** `foldA`
- **Checkpoint:** `..\experiments\cover\train\act_N_foldA_cover_border\checkpoints\last\pretrained_model`
- **Horizon / n_obs_steps:** `100` / `1`
- **Test episodes:** `37` (stride `1`)
- **Selected arm joints for projection:** `[0, 1, 2, 3, 4, 5, 6]`

## Decision Metrics (strictly observations ≤ `branch_frame_rel`)

- **Divergence onset (train-only):** `+16 fr` relative to `lift_start_rel` (triggered by `['left_arm_joint_6']`)

| Metric | Value |
|---|---:|
| **Accuracy at `divergence_onset - 1` (primary)** | **0.5405** (20/37) |
| Heavy / Normal accuracy at `divergence_onset - 1` | 0.3529 / 0.7000 |
| Accuracy at `branch_frame_rel` (secondary) | 0.6486 (24/37) |
| Heavy / Normal accuracy at branch | 0.4118 / 0.8500 |
| Decision time vs. liftoff (mean ± std, frames) | -4.17 ± 29.17 (n=24) |
| Decision time vs. liftoff (median, frames) | -19.5 |

## Action L1 Error by Phase (step 0 / chunk mean, rad)

| Phase | Step-0 L1 | Chunk-Mean L1 | Count |
|---|---:|---:|---:|
| `approach` | 0.0235 | 0.0689 | 191 |
| `grasp_to_lift` | 0.0204 | 0.0366 | 877 |
| `lift_to_branch` | 0.0203 | 0.0536 | 1824 |
| `post_branch` | 0.0333 | 0.0861 | 639 |
