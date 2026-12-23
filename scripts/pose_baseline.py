#!/usr/bin/env python3
"""Pose-only baseline: how well does the arm/hand pose alone reveal the box class?

Fits a standardized nearest-centroid classifier on observation.state[0:11] of the
train episodes at a single frame (default: lift_start_rel) and evaluates it on the
test episodes of each session fold. No images, tactile data or future frames are used.
This is a reference for the session/pose confound, not a policy.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from merge_results import wilson_ci95


def predict_nearest_centroid(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray) -> np.ndarray:
    """Predict 1 (heavy) / 0 (normal) using train-only standardization and class centroids."""
    mean = x_train.mean(axis=0)
    std = np.maximum(x_train.std(axis=0), 1e-8)
    z_train = (x_train - mean) / std
    z_test = (x_test - mean) / std
    dist = [((z_test - z_train[y_train == c].mean(axis=0)) ** 2).sum(axis=1) for c in (0, 1)]
    return (dist[1] < dist[0]).astype(np.int64)


def summarize(y: np.ndarray, pred: np.ndarray) -> dict[str, Any]:
    ok = pred == y
    lo, hi = wilson_ci95(int(ok.sum()), len(y))
    return {
        "n": len(y),
        "correct": int(ok.sum()),
        "accuracy": float(ok.mean()),
        "ci95": [lo, hi],
        "heavy_accuracy": float(ok[y == 1].mean()),
        "normal_accuracy": float(ok[y == 0].mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Pose-only nearest-centroid baseline per session fold.")
    parser.add_argument("--data-dir", type=Path, default=Path("processed/box_notactile"))
    parser.add_argument("--episodes-csv", type=Path, default=Path("data/episodes.csv"))
    parser.add_argument("--splits-json", type=Path, default=Path("splits.json"))
    parser.add_argument("--frame", choices=("grasp_start_rel", "lift_start_rel"), default="lift_start_rel")
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    splits = json.loads(args.splits_json.read_text(encoding="utf-8"))
    with open(args.episodes_csv, encoding="utf-8") as f:
        meta = {int(r["episode_index"]): r for r in csv.DictReader(f)}

    pose: dict[int, np.ndarray] = {}
    for ep, m in meta.items():
        path = args.data_dir / "data" / "chunk-000" / f"file-{ep:03d}.parquet"
        states = pq.read_table(path, columns=["observation.state"])["observation.state"]
        pose[ep] = np.asarray(states[int(m[args.frame])].as_py()[:11], dtype=np.float64)

    def arrays(eps: list[int]) -> tuple[np.ndarray, np.ndarray]:
        return np.stack([pose[e] for e in eps]), np.array([int(meta[e]["label"]) for e in eps])

    result: dict[str, Any] = {"method": "nearest_centroid_state_0_11", "frame": args.frame, "folds": {}}
    all_y, all_pred = [], []
    for fold, info in splits["folds"].items():
        x_train, y_train = arrays(info["train_episodes"])
        x_test, y_test = arrays(info["test_episodes"])
        pred = predict_nearest_centroid(x_train, y_train, x_test)
        result["folds"][fold] = summarize(y_test, pred)
        all_y.append(y_test)
        all_pred.append(pred)
    result["pooled"] = summarize(np.concatenate(all_y), np.concatenate(all_pred))

    print(f"Pose-only baseline at {args.frame}")
    print("| Fold | Correct | Accuracy [Wilson 95% CI] | Heavy / Normal |")
    print("|---|---:|---|---:|")
    for name, r in [*result["folds"].items(), ("pooled", result["pooled"])]:
        print(f"| {name} | {r['correct']}/{r['n']} | {r['accuracy']:.3f} [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}] "
              f"| {r['heavy_accuracy']:.2f} / {r['normal_accuracy']:.2f} |")

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"Saved {args.out_json}")


if __name__ == "__main__":
    main()
