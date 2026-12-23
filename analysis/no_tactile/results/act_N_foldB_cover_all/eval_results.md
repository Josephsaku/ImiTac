# Offline Evaluation: `act_N_foldB`

- **Policy:** `act` · **Tactile:** `False` · **Fold:** `foldB`
- **Checkpoint:** `..\experiments\cover\train\act_N_foldB_cover_all\checkpoints\last\pretrained_model`
- **Horizon / n_obs_steps:** `100` / `1`
- **Test episodes:** `41` (stride `1`)
- **Selected arm joints for projection:** `[0, 1, 2, 3, 4, 5, 6]`

## Decision Metrics (strictly observations ≤ `branch_frame_rel`)

- **Divergence onset (train-only):** `+29 fr` relative to `lift_start_rel` (triggered by `['left_arm_joint_6']`)

| Metric | Value |
|---|---:|
| **Accuracy at `divergence_onset - 1` (primary)** | **0.4634** (19/41) |
| Heavy / Normal accuracy at `divergence_onset - 1` | 0.1000 / 0.8095 |
| Accuracy at `branch_frame_rel` (secondary) | 0.6098 (25/41) |
| Heavy / Normal accuracy at branch | 0.4500 / 0.7619 |
| Decision time vs. liftoff (mean ± std, frames) | 8.92 ± 26.69 (n=25) |
| Decision time vs. liftoff (median, frames) | 13.0 |

## Action L1 Error by Phase (step 0 / chunk mean, rad)

| Phase | Step-0 L1 | Chunk-Mean L1 | Count |
|---|---:|---:|---:|
| `approach` | 0.0189 | 0.0817 | 295 |
| `grasp_to_lift` | 0.0213 | 0.0496 | 1074 |
| `lift_to_branch` | 0.0160 | 0.0629 | 1919 |
| `post_branch` | 0.0240 | 0.0640 | 664 |
