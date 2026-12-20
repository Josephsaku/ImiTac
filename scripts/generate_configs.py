#!/usr/bin/env python3
"""Generate the 8 controlled LeRobot v0.7.1 experiment configs:
4 variants (act_T, act_N, dp_T, dp_N) x 2 folds (foldA, foldB).

Within each model family, every hyperparameter is identical between T and N;
only the dataset (tactile vs. notactile) changes.
"""

from __future__ import annotations

import json
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    splits = json.loads((root / "splits.json").read_text(encoding="utf-8"))
    out_dir = root / "configs"
    out_dir.mkdir(parents=True, exist_ok=True)

    lerobot_version = "0.7.1"
    common_train = {
        "seed": 1000,
        "steps": 50000,
        "batch_size": 8,
        "log_freq": 200,
        "save_freq": 25000,
        "save_checkpoint": True,
        "num_workers": 4,
    }

    # Exact LeRobot 0.7.1 policy defaults (only DP crop_shape adjusted to ~90% of 180x320)
    families = {
        "act": {
            "policy": {
                "type": "act",
                "n_obs_steps": 1,
                "chunk_size": 100,
                "n_action_steps": 100,
                "vision_backbone": "resnet18",
                "dim_model": 512,
                "dropout": 0.1,
                "kl_weight": 10.0,
                "optimizer_lr": 1e-5,
                "optimizer_lr_backbone": 1e-5,
                "push_to_hub": False,
            },
        },
        "dp": {
            "policy": {
                "type": "diffusion",
                "n_obs_steps": 2,
                "horizon": 64,
                "n_action_steps": 32,
                "crop_shape": [160, 288],  # ~89% x 90% of (H=180, W=320), divisible by 16
                "crop_is_random": True,
                "vision_backbone": "resnet18",
                "down_dims": [512, 1024, 2048],
                "num_train_timesteps": 100,
                "noise_scheduler_type": "DDPM",
                "optimizer_lr": 1e-4,
                "push_to_hub": False,
            },
        },
    }

    variants = [
        ("act_T", "act", "tactile", "Joesaku"),
        ("act_N", "act", "notactile", "Andreas"),
        ("dp_T", "dp", "tactile", "Mario"),
        ("dp_N", "dp", "notactile", "Jonathan"),
    ]

    generated = []
    built: dict[tuple[str, str, bool], dict] = {}
    for var_name, fam_name, ds_key, owner in variants:
        ds_info = splits["datasets"][ds_key]
        for fold_name in ("foldA", "foldB"):
            fold_info = splits["folds"][fold_name]
            run_name = f"{var_name}_{fold_name}"
            cfg = {
                "run_name": run_name,
                "variant": var_name,
                "family": fam_name,
                "tactile": ds_key == "tactile",
                "fold": fold_name,
                "owner": owner,
                "lerobot_version": lerobot_version,
                "dataset": {
                    "repo_id": ds_info["hf_repo_id"],
                    "local_path": ds_info["local_path"],
                    "revision": "v3.0",
                    "video_backend": "pyav",
                    "episodes": fold_info["train_episodes"],
                },
                "test_episodes": fold_info["test_episodes"],
                "train": dict(common_train),
                "policy": dict(families[fam_name]["policy"]),
                "output_dir": f"outputs/train/{run_name}",
                "eval_output_dir": f"results/{run_name}",
            }
            built[(fam_name, fold_name, ds_key == "tactile")] = cfg
            out_path = out_dir / f"{run_name}.json"
            out_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
            generated.append(out_path.name)

    verify_tn_parity(built)
    print(f"Generated {len(generated)} configs in {out_dir} (T/N parity verified): {generated}")


def verify_tn_parity(configs: dict[tuple[str, str, bool], dict]) -> None:
    """Fail if T and N configs in the same (family, fold) differ in anything except dataset/identity fields."""
    def strip_allowed(c: dict) -> dict:
        out = json.loads(json.dumps(c))
        for k in ("run_name", "variant", "tactile", "owner", "output_dir", "eval_output_dir"):
            out.pop(k, None)
        out["dataset"].pop("repo_id", None)
        out["dataset"].pop("local_path", None)
        return out

    pairs = sorted({(fam, fold) for fam, fold, _ in configs})
    for fam, fold in pairs:
        t_cfg = strip_allowed(configs[(fam, fold, True)])
        n_cfg = strip_allowed(configs[(fam, fold, False)])
        if t_cfg != n_cfg:
            diffs = [k for k in set(t_cfg) | set(n_cfg) if t_cfg.get(k) != n_cfg.get(k)]
            raise AssertionError(f"T/N parity mismatch for ({fam}, {fold}) in keys {diffs}")


if __name__ == "__main__":
    main()
