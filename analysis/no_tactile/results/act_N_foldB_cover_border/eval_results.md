# Offline Evaluation: `act_N_foldB`

- **Policy:** `act` · **Tactile:** `False` · **Fold:** `foldB`
- **Checkpoint:** `..\experiments\cover\train\act_N_foldB_cover_border\checkpoints\last\pretrained_model`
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
| Decision time vs. liftoff (mean ± std, frames) | -22.38 ± 10.88 (n=21) |
| Decision time vs. liftoff (median, frames) | -25.0 |

## Action L1 Error by Phase (step 0 / chunk mean, rad)

| Phase | Step-0 L1 | Chunk-Mean L1 | Count |
|---|---:|---:|---:|
| `approach` | 0.0216 | 0.0710 | 295 |
| `grasp_to_lift` | 0.0174 | 0.0402 | 1074 |
| `lift_to_branch` | 0.0141 | 0.0579 | 1919 |
| `post_branch` | 0.0225 | 0.0661 | 664 |
