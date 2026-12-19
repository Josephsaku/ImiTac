#!/usr/bin/env python3
"""Run a LeRobot v0.7.1 training job from one of the JSON configs in configs/.

Supports both Hugging Face Hub loading (default) and --local-data for offline
training on processed/box_notactile and processed/box_tactile_modules25.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from lerobot.configs.default import DatasetConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
from lerobot.scripts import lerobot_train


def build_policy_cfg(pol: dict, device: str | None) -> ACTConfig | DiffusionConfig:
    ptype = pol["type"]
    kwargs = {k: v for k, v in pol.items() if k != "type"}
    if "crop_shape" in kwargs and kwargs["crop_shape"] is not None:
        kwargs["crop_shape"] = tuple(kwargs["crop_shape"])
    if "down_dims" in kwargs and kwargs["down_dims"] is not None:
        kwargs["down_dims"] = tuple(kwargs["down_dims"])
    if device is not None:
        kwargs["device"] = device
    if ptype == "act":
        return ACTConfig(**kwargs)
    if ptype == "diffusion":
        return DiffusionConfig(**kwargs)
    raise ValueError(f"Unsupported policy type: {ptype}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ACT or Diffusion Policy from JSON config.")
    parser.add_argument("--config", type=Path, required=True, help="Path to configs/*.json")
    parser.add_argument("--local-data", action="store_true", help="Load dataset from local_path instead of HF Hub")
    parser.add_argument("--steps", type=int, default=None, help="Override train.steps")
    parser.add_argument("--batch-size", type=int, default=None, help="Override train.batch_size")
    parser.add_argument("--save-freq", type=int, default=None, help="Override train.save_freq")
    parser.add_argument("--log-freq", type=int, default=None, help="Override train.log_freq")
    parser.add_argument("--num-workers", type=int, default=None, help="Override train.num_workers")
    parser.add_argument("--seed", type=int, default=None, help="Override train.seed")
    parser.add_argument("--device", type=str, default=None, help="Override policy device (e.g., cuda, cpu)")
    parser.add_argument("--output-dir", type=Path, default=None, help="Override output_dir")
    parser.add_argument("--wandb", action="store_true", help="Enable Weights & Biases logging")
    args = parser.parse_args()

    raw = json.loads(args.config.read_text(encoding="utf-8"))
    ds_raw = raw["dataset"]
    tr_raw = raw["train"]

    ds_kwargs = {
        "repo_id": ds_raw["repo_id"],
        "episodes": ds_raw["episodes"],
        "video_backend": ds_raw.get("video_backend", "pyav"),
    }
    if args.local_data:
        ds_kwargs["root"] = str(Path(ds_raw["local_path"]).resolve())
    else:
        ds_kwargs["revision"] = ds_raw.get("revision", "v3.0")

    dataset_cfg = DatasetConfig(**ds_kwargs)
    policy_cfg = build_policy_cfg(raw["policy"], device=args.device)

    out_dir = Path(args.output_dir) if args.output_dir is not None else Path(raw["output_dir"])
    steps = args.steps if args.steps is not None else tr_raw["steps"]
    batch_size = args.batch_size if args.batch_size is not None else tr_raw["batch_size"]
    save_freq = args.save_freq if args.save_freq is not None else tr_raw["save_freq"]
    log_freq = args.log_freq if args.log_freq is not None else tr_raw["log_freq"]
    num_workers = args.num_workers if args.num_workers is not None else tr_raw["num_workers"]
    seed = args.seed if args.seed is not None else tr_raw["seed"]

    cfg = TrainPipelineConfig(
        dataset=dataset_cfg,
        policy=policy_cfg,
        output_dir=out_dir,
        job_name=raw["run_name"],
        seed=seed,
        steps=steps,
        batch_size=batch_size,
        log_freq=log_freq,
        save_freq=save_freq,
        save_checkpoint=tr_raw.get("save_checkpoint", True),
        num_workers=num_workers,
    )
    if hasattr(cfg, "wandb") and cfg.wandb is not None:
        cfg.wandb.enable = bool(args.wandb)

    print(f"Starting run={raw['run_name']} | local_data={args.local_data} | steps={steps} | bs={batch_size} | seed={seed} | out={out_dir}")
    print(f"  dataset={ds_kwargs['repo_id']} | n_train_eps={len(ds_raw['episodes'])}")
    print(f"  policy={raw['policy']}")
    sys.stdout.flush()
    lerobot_train.train(cfg)


if __name__ == "__main__":
    main()
