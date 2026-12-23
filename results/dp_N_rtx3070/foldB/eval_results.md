# Offline Evaluation: `dp_N_foldB`

- **Policy:** `diffusion` · **Tactile:** `False` · **Fold:** `foldB`
- **Checkpoint:** `outputs\train\dp_N_foldB\checkpoints\last\pretrained_model`
- **Horizon / n_obs_steps:** `63` / `2` (`dp_eval_horizon=63`)
- **Test episodes:** `41` (stride `1`)
- **Selected arm joints for projection:** `[0, 1, 2, 3, 4, 5, 6]`

## Decision Metrics (strictly observations ≤ `branch_frame_rel`)

- **Divergence onset (train-only):** `+29 fr` relative to `lift_start_rel` (triggered by `['left_arm_joint_6']`)

| Metric | Value |
|---|---:|
| **Accuracy at `divergence_onset - 1` (primary)** | **0.4146** (17/41) |
| Heavy / Normal accuracy at `divergence_onset - 1` | 0.0000 / 0.8095 |
| Accuracy at `branch_frame_rel` (secondary) | 0.4878 (20/41) |
| Heavy / Normal accuracy at branch | 0.0000 / 0.9524 |
| Decision time vs. liftoff (mean ± std, frames) | 10.90 ± 27.68 (n=20) |
| Decision time vs. liftoff (median, frames) | 19.0 |

## Action L1 Error by Phase (step 0 / chunk mean, rad)

| Phase | Step-0 L1 | Chunk-Mean L1 | Count |
|---|---:|---:|---:|
| `approach` | 0.0172 | 0.0618 | 295 |
| `grasp_to_lift` | 0.0119 | 0.0235 | 1074 |
| `lift_to_branch` | 0.0130 | 0.0376 | 1919 |
| `post_branch` | 0.0196 | 0.0511 | 664 |
