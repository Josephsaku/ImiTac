# Group Experiments Guide (ImiTac)

Shared, reproducible setup for the 4 controlled imitation learning experiments on **`lerobot==0.7.1`**. Every run uses the same episodes, trimmed 30 FPS videos (`320×180`), 11-dim actions, and session splits (`splits.json`). Within each model family, **all hyperparameters are identical between `T` (tactile) and `N` (no tactile)** — only the dataset changes.

## Get the code

```bash
git clone https://github.com/Josephsaku/ImiTac.git
cd ImiTac
git checkout policy-tactile-common
```

## Who runs what

- **Training:** Mario launches **all 8 training runs** (4 variants × 2 folds) via the Slurm array script (`sbatch scripts/run_all_slurm.sh`).
- **Evaluation:** Once checkpoints are ready, **each person runs offline evaluation for their own runs** (Andreas: `act_N`, Joesaku: `act_T`, Jonathan: `dp_N`, Mario: `dp_T`) and shares `results/<run_name>/eval_results.json`.

## Experiment Matrix

| Owner | Run Prefix | Policy | Tactile | HF Dataset (`revision=v3.0`) | `state` / `action` |
|---|---|---|---|---|---|
| Andreas | `act_N` | ACT | No | `Mario12355/dexh13_box_weight_notactile` | `11` / `11` |
| Joesaku | `act_T` | ACT | Yes | `Mario12355/dexh13_box_weight_tactile` | `34` / `11` |
| Jonathan | `dp_N` | Diffusion Policy | No | `Mario12355/dexh13_box_weight_notactile` | `11` / `11` |
| Mario | `dp_T` | Diffusion Policy | Yes | `Mario12355/dexh13_box_weight_tactile` | `34` / `11` |

## Session Splits (`splits.json`, 78 Episodes)

| Fold | Train Sessions (Episodes) | Test Sessions (Episodes) |
|---|---|---|
| `foldA` | `heavy_dec19` + `normal_dec19_b` (41) | `heavy_dec18` + `normal_dec19_a` (37) |
| `foldB` | `heavy_dec18` + `normal_dec19_a` (37) | `heavy_dec19` + `normal_dec19_b` (41) |

## Setup

Checkout branch `policy-tactile-common` and define two shell shortcuts:

```bash
TRAIN='uv run --no-project --python 3.12 --with lerobot[dataset,diffusion,training]==0.7.1 --with av>=14.0 --with datasets==5.2.0 python -u'
EVAL='uv run --no-project --python 3.12 --with lerobot[dataset,diffusion,training]==0.7.1 --with av>=14.0 --with datasets==5.2.0 --with matplotlib python -u'
```

- **Dataloader troubleshooting:** If the PyTorch dataloader crashes (e.g., multiprocessing/shared-memory errors), add `--num-workers 0` to the training command.
- **Data source:** By default, scripts download the public datasets from Hugging Face. If you already have `processed/` locally, append `--local-data`.
- **Metadata for evaluation:** `eval_offline.py` defaults to `--episodes-csv processed/episodes.csv`. If you do not have `processed/` locally, grab `extras/episodes.csv` from either HF dataset repo and pass `--episodes-csv path/to/episodes.csv`:

```bash
python3 -c "from huggingface_hub import hf_hub_download; print(hf_hub_download('Mario12355/dexh13_box_weight_tactile', 'extras/episodes.csv', repo_type='dataset'))"
```

## Shared Training Settings

All runs use `seed=1000`, `steps=50000`, `batch_size=8`, `save_freq=25000`, `log_freq=200`, and LeRobot `0.7.1` policy defaults:

- **ACT:** `n_obs_steps=1`, `chunk_size=100`, `n_action_steps=100`, `resnet18`, `dim_model=512`, `lr=1e-5`.
- **Diffusion Policy:** `n_obs_steps=2`, `horizon=64`, `n_action_steps=32`, `crop_shape=[160, 288]` (~89% × 90% of `180×320`), `resnet18`, `down_dims=[512, 1024, 2048]`, `DDPM` (`100` steps), `lr=1e-4`.

## Running on Slurm (All 8 Jobs)

```bash
sbatch scripts/run_all_slurm.sh                 # all 8 runs (array 0-7)
sbatch --array=0,1 scripts/run_all_slurm.sh     # subset, e.g. act_T only
USE_LOCAL_DATA=1 sbatch scripts/run_all_slurm.sh
```

---

## Individual Commands

Each run writes checkpoints to `outputs/train/<run_name>/` and evaluation outputs (`eval_results.json`, `eval_results.md`, `decision_accuracy_vs_liftoff.png`) to `results/<run_name>/`.

### Andreas — ACT without Tactile (`act_N`)

```bash
# Train
$TRAIN scripts/train_from_config.py --config configs/act_N_foldA.json --device cuda
$TRAIN scripts/train_from_config.py --config configs/act_N_foldB.json --device cuda

# Evaluate
$EVAL scripts/eval_offline.py --config configs/act_N_foldA.json \
  --checkpoint outputs/train/act_N_foldA/checkpoints/last/pretrained_model \
  --out-dir results/act_N_foldA --device cuda
$EVAL scripts/eval_offline.py --config configs/act_N_foldB.json \
  --checkpoint outputs/train/act_N_foldB/checkpoints/last/pretrained_model \
  --out-dir results/act_N_foldB --device cuda
```

### Joesaku — ACT with Tactile (`act_T`)

```bash
# Train
$TRAIN scripts/train_from_config.py --config configs/act_T_foldA.json --device cuda
$TRAIN scripts/train_from_config.py --config configs/act_T_foldB.json --device cuda

# Evaluate (includes tactile swap tests; pass --compare-json once act_N results exist)
$EVAL scripts/eval_offline.py --config configs/act_T_foldA.json \
  --checkpoint outputs/train/act_T_foldA/checkpoints/last/pretrained_model \
  --out-dir results/act_T_foldA --device cuda \
  --compare-json results/act_N_foldA/eval_results.json
$EVAL scripts/eval_offline.py --config configs/act_T_foldB.json \
  --checkpoint outputs/train/act_T_foldB/checkpoints/last/pretrained_model \
  --out-dir results/act_T_foldB --device cuda \
  --compare-json results/act_N_foldB/eval_results.json
```

### Jonathan — Diffusion Policy without Tactile (`dp_N`)

```bash
# Train
$TRAIN scripts/train_from_config.py --config configs/dp_N_foldA.json --device cuda
$TRAIN scripts/train_from_config.py --config configs/dp_N_foldB.json --device cuda

# Evaluate
$EVAL scripts/eval_offline.py --config configs/dp_N_foldA.json \
  --checkpoint outputs/train/dp_N_foldA/checkpoints/last/pretrained_model \
  --out-dir results/dp_N_foldA --device cuda
$EVAL scripts/eval_offline.py --config configs/dp_N_foldB.json \
  --checkpoint outputs/train/dp_N_foldB/checkpoints/last/pretrained_model \
  --out-dir results/dp_N_foldB --device cuda
```

### Mario — Diffusion Policy with Tactile (`dp_T`)

```bash
# Train
$TRAIN scripts/train_from_config.py --config configs/dp_T_foldA.json --device cuda
$TRAIN scripts/train_from_config.py --config configs/dp_T_foldB.json --device cuda

# Evaluate (includes tactile swap tests; pass --compare-json once dp_N results exist)
$EVAL scripts/eval_offline.py --config configs/dp_T_foldA.json \
  --checkpoint outputs/train/dp_T_foldA/checkpoints/last/pretrained_model \
  --out-dir results/dp_T_foldA --device cuda \
  --compare-json results/dp_N_foldA/eval_results.json
$EVAL scripts/eval_offline.py --config configs/dp_T_foldB.json \
  --checkpoint outputs/train/dp_T_foldB/checkpoints/last/pretrained_model \
  --out-dir results/dp_T_foldB --device cuda \
  --compare-json results/dp_N_foldB/eval_results.json
```

---

## Merging Results & How to Interpret Them

Once the `results/*/eval_results.json` files are collected in one folder:

```bash
python3 scripts/merge_results.py --results-dir results --out-md results/summary.md --out-csv results/summary.csv
```

- **Compare decision time only within a model family** (`act_T` vs. `act_N`, `dp_T` vs. `dp_N`). ACT (`chunk_size=100`, `n_obs_steps=1`) and Diffusion Policy (eval-only `dp_eval_horizon=63 = horizon - n_obs_steps + 1`, `n_obs_steps=2`; training keeps `n_action_steps=32`) have different prediction horizons and histories, so cross-family decision times are not directly comparable.
- **Scoring method:** `eval_offline.py` projects predicted **relative displacements** (`chunk[k] - chunk[0]`) onto the train-only `(heavy - normal)` displacement direction (`scoring_mode: "relative_displacement"`), removing static grasp-pose offsets and improving robustness to speed differences across sessions.
- **Evaluation metrics:** The primary metric is `accuracy_at_divergence_onset`, evaluated at the last frame before the train-only `divergence_onset` (first frame after `lift_start_rel` where `state[t]-state[lift]` separates by `> 1.0 * pooled_std` and `>= 0.03 rad` for `>= 5` consecutive frames) to avoid inflated scores from teacher-forced arm states near `branch_frame_rel`. `accuracy_at_branch`, decision time relative to `lift_start_rel`, action L1 per phase, and tactile swap/perturbation flip rates (evaluated at both `divergence_onset - 1` and `branch_frame_rel` for `T` runs) are reported as secondary diagnostics.

## Local Smoke Benchmark & Rough L20 Estimates

Measured locally on CPU (Intel i7-1260P, `batch_size=2`, `1–2` steps); L20 times for `50,000` steps (`batch_size=8`) are rough estimates only:

| Family | Params | CPU `step_s` (`bs=2`) | Peak RSS (CPU) | Rough NVIDIA L20 Estimate (`50k` steps) |
|---|---:|---:|---:|---|
| ACT | 52M | `1.12 s` | `~1.7 GB` | ~1–2 h / run |
| Diffusion Policy | 265M | `15.15 s` | `~4.9 GB` | ~4–8 h / run |
