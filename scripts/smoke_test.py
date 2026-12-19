#!/usr/bin/env python3
"""CPU/GPU smoke run for ACT and Diffusion Policy (T variant, Fold A).

Runs a few training steps with batch_size=2, measures s/step and peak memory,
saves smoke checkpoints under --smoke-dir (default: /tmp/imitac_smoke) for
end-to-end testing of scripts/eval_offline.py.
"""

from __future__ import annotations

import argparse
import json
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path


def run_smoke(cfg_path: Path, out_dir: Path, steps: int, batch_size: int, device: str) -> dict:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    cmd = [
        sys.executable, "-u", "scripts/train_from_config.py",
        "--config", str(cfg_path),
        "--local-data",
        "--steps", str(steps),
        "--save-freq", str(steps),
        "--log-freq", "1",
        "--batch-size", str(batch_size),
        "--num-workers", "0",
        "--device", device,
        "--output-dir", str(out_dir),
    ]
    t0 = time.perf_counter()
    res = subprocess.run(cmd, check=True, text=True, capture_output=True)
    dt = time.perf_counter() - t0
    peak_kb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    peak_mb = peak_kb / 1024.0
    print(f"\n=== Smoke OK: {cfg_path.name} ===")
    print(f"  wall_time={dt:.2f}s for {steps} steps (bs={batch_size}, incl. startup/load)")
    print(f"  approx_s_per_step={dt / steps:.2f}s (wall/steps; upper bound incl. load)")
    print(f"  peak_child_rss={peak_mb:.1f} MB")
    # Print last few lines of training output (loss logs)
    tail = [l for l in res.stdout.splitlines() if "step:" in l.lower() or "loss" in l.lower() or "starting" in l.lower()]
    for l in tail[-5:]:
        print("  |", l)
    ckpt = out_dir / "checkpoints" / "last" / "pretrained_model"
    assert ckpt.exists(), f"Missing smoke checkpoint at {ckpt}"
    return {
        "config": str(cfg_path),
        "steps": steps,
        "batch_size": batch_size,
        "device": device,
        "wall_time_s": round(dt, 2),
        "wall_s_per_step": round(dt / steps, 2),
        "peak_rss_mb": round(peak_mb, 1),
        "checkpoint": str(ckpt),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-dir", type=Path, default=Path("/tmp/imitac_smoke"))
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--out-json", type=Path, default=Path("/tmp/imitac_smoke/summary.json"))
    args = parser.parse_args()

    args.smoke_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for name in ("act_T_foldA", "dp_T_foldA"):
        results.append(
            run_smoke(Path(f"configs/{name}.json"), args.smoke_dir / name, args.steps, args.batch_size, args.device)
        )
    args.out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved smoke summary to {args.out_json}")


if __name__ == "__main__":
    main()
