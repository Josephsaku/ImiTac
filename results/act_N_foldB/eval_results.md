# Offline Evaluation: `act_N_foldB`

- **Policy:** `act` · **Tactile:** `False` · **Fold:** `foldB`
- **Checkpoint:** `outputs/act_N_foldB/checkpoints/050000/pretrained_model`
- **Horizon / n_obs_steps:** `100` / `1`
- **Test episodes:** `41` (stride `1`)
- **Selected arm joints for projection:** `[0, 1, 2, 3, 4, 5, 6]`

## Decision Metrics (strictly observations ≤ `branch_frame_rel`)

- **Divergence onset (train-only):** `+29 fr` relative to `lift_start_rel` (triggered by `['left_arm_joint_6']`)

| Metric | Value |
|---|---:|
| **Accuracy at `divergence_onset - 1` (primary)** | **0.4878** (20/41) |
| Heavy / Normal accuracy at `divergence_onset - 1` | 0.0000 / 0.9524 |
| Accuracy at `branch_frame_rel` (secondary) | 0.5122 (21/41) |
| Heavy / Normal accuracy at branch | 0.0500 / 0.9524 |
| Decision time vs. liftoff (mean ± std, frames) | -19.90 ± 18.64 (n=21) |
| Decision time vs. liftoff (median, frames) | -25.0 |

## Action L1 Error by Phase (step 0 / chunk mean, rad)

| Phase | Step-0 L1 | Chunk-Mean L1 | Count |
|---|---:|---:|---:|
| `approach` | 0.0271 | 0.0782 | 295 |
| `grasp_to_lift` | 0.0239 | 0.0556 | 1074 |
| `lift_to_branch` | 0.0225 | 0.0735 | 1919 |
| `post_branch` | 0.0255 | 0.0650 | 664 |
