# AGENTS.md

## Commands

Dependencies are pinned in `pyproject.toml`. Use Python `3.12` (recommended) with `uv`.

- **Syntax check (Python / Slurm):**
  `python3 -m py_compile scripts/eval_offline.py`
  `python3 -m py_compile scripts/*.py`
  `bash -n scripts/run_all_slurm.sh`
- **Regenerate splits / configs (also verifies T/N parity; needs `processed/episodes.csv`):**
  `python3 scripts/make_splits.py`
  `python3 scripts/generate_configs.py`
- **Smoke test (CPU, writes checkpoints under `/tmp/imitac_smoke`):**
  `uv run python -u scripts/smoke_test.py --steps 2 --batch-size 2 --device cpu`
- **Train (HF Hub default; add `--local-data` for `processed/`, `--num-workers 0` if dataloader crashes):**
  `uv run python -u scripts/train_from_config.py --config configs/act_T_foldA.json --device cuda`
- **Evaluate checkpoint (add `--episodes-csv path/to/episodes.csv` if `processed/` is absent):**
  `uv run python -u scripts/eval_offline.py --config configs/act_T_foldA.json --checkpoint outputs/train/act_T_foldA/checkpoints/last/pretrained_model --out-dir results/act_T_foldA --device cuda`
- **Merge results:**
  `python3 scripts/merge_results.py --results-dir results --out-md results/summary.md --out-csv results/summary.csv`
- **Slurm array (all 8 runs on NVIDIA L20):**
  `sbatch scripts/run_all_slurm.sh` (`USE_LOCAL_DATA=1` for local `processed/`)

## Project & Stack

Controlled offline-evaluation benchmark comparing ACT and Diffusion Policy with (`T`) and without (`N`) PaXini DexH13 tactile module features on a single-arm (left) Diana7 box-lifting task (30 FPS, 78 episodes, 2 session folds). See `docs/group_experiments.md` for runbooks and `docs/data.md` for tactile/raw-data caveats.

- **Stack:** Python `>=3.12` (`3.12` recommended), `lerobot[dataset,diffusion,training]==0.7.1`, `datasets==5.2.0`, `av>=14.0`, `matplotlib`, `uv`, Slurm (L20 GPU).
- **Datasets (HF `revision=v3.0`, public, `cc-by-4.0`):** `Mario12355/dexh13_box_weight_notactile` (`state: 11`) and `Mario12355/dexh13_box_weight_tactile` (`state: 34`). Raw archive `Mario12355/dexh13_box_weight_raw` is **private**.

## Gotchas & Domain Rules

- **Training extra:** `lerobot==0.7.1` training fails without the `training` extra (`accelerate`), pinned in `pyproject.toml`.
- **Config loading on Python 3.14:** `PreTrainedConfig.from_pretrained` works on Python `3.12.3` but fails on Python `3.14` (`draccus`); keep `_build_policy_config_from_dict` in `scripts/eval_offline.py`.
- **DP batch dim:** Keep `.unsqueeze(0)` in `build_obs_dict` for `n_obs_steps > 1` (see inline comment in `scripts/eval_offline.py`).
- **DP eval horizon:** `eval_offline.py` sets `n_action_steps = horizon - n_obs_steps + 1` (`63`) **only at eval time** (`dp_eval_horizon`); training configs stay at `n_action_steps=32`.
- **State vs. action space:** `observation.state[7:11]` is measured logical joint space (16-joint indexing, passive `[3, 7, 11]` excluded); `action[7:11]` is commanded active motor space (13-motor indexing).
- **Session confound & metrics:** Every session contains one class, and raw `observation.state[0:11]` separates classes at liftoff (`j4`/`j6`/`hand_logical_5`). Keep `splits.json` session folds, `scoring_mode: "relative_displacement"` (`chunk[k] - chunk[0]`), and `accuracy_at_divergence_onset` (train-only `state[t] - state[lift_start_rel]`) as the primary metric.
- **Horizon comparability:** Compare `decision_time_rel_liftoff` **only within a model family** (`act_T` vs. `act_N`, `dp_T` vs. `dp_N`).
- **Tactile & raw-data caveats:** See `docs/data.md`.

## Boundaries

- **Always:**
  - Run `python3 -m py_compile <file>` after editing Python scripts and `bash -n scripts/run_all_slurm.sh` after editing Slurm scripts.
  - After any change to training or eval code, run `uv run python scripts/smoke_test.py --steps 2 --batch-size 2 --device cpu`.
  - Keep `eval_offline.py` decision metrics strictly causal to observations `<= branch_frame_rel`, and compute class means and `divergence_onset` on `train_episodes` only.
  - Edit `scripts/generate_configs.py` (never hand-edit a single `configs/*.json`) so the built-in T/N parity check runs.
- **Ask first:**
  - Pushing commits to `origin`, changing `splits.json` or the `divergence_onset` / scoring definitions, or modifying Hugging Face repo visibility/tags/cards.
  - Deleting or re-extracting raw archives or processed datasets.
- **Never:**
  - Modify raw recordings or `processed/` datasets in place.
  - Print or commit `HF_TOKEN`.
  - Make `Mario12355/dexh13_box_weight_raw` public.
  - Pass class labels, `wrench`, or VR hand-tracking streams as policy inputs.
