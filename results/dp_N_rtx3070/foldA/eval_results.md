# Offline Evaluation: `dp_N_foldA`

- **Policy:** `diffusion` · **Tactile:** `False` · **Fold:** `foldA`
- **Checkpoint:** `outputs\train\dp_N_foldA\checkpoints\last\pretrained_model`
- **Horizon / n_obs_steps:** `63` / `2` (`dp_eval_horizon=63`)
- **Test episodes:** `37` (stride `1`)
- **Selected arm joints for projection:** `[0, 1, 2, 3, 4, 5, 6]`

## Decision Metrics (strictly observations ≤ `branch_frame_rel`)

- **Divergence onset (train-only):** `+16 fr` relative to `lift_start_rel` (triggered by `['left_arm_joint_6']`)

| Metric | Value |
|---|---:|
| **Accuracy at `divergence_onset - 1` (primary)** | **0.4595** (17/37) |
| Heavy / Normal accuracy at `divergence_onset - 1` | 0.1765 / 0.7000 |
| Accuracy at `branch_frame_rel` (secondary) | 0.4865 (18/37) |
| Heavy / Normal accuracy at branch | 0.1765 / 0.7500 |
| Decision time vs. liftoff (mean ± std, frames) | -4.50 ± 30.20 (n=18) |
| Decision time vs. liftoff (median, frames) | -15.5 |

## Action L1 Error by Phase (step 0 / chunk mean, rad)

| Phase | Step-0 L1 | Chunk-Mean L1 | Count |
|---|---:|---:|---:|
| `approach` | 0.0237 | 0.0679 | 191 |
| `grasp_to_lift` | 0.0154 | 0.0239 | 877 |
| `lift_to_branch` | 0.0120 | 0.0346 | 1824 |
| `post_branch` | 0.0184 | 0.0616 | 639 |
