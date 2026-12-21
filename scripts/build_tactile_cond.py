#!/usr/bin/env python3
"""Build fold-specific tactile-conditioned LeRobot v3.0 datasets:
  - processed/box_tactile_cond_foldA
  - processed/box_tactile_cond_foldB

For each fold:
  1. Per frame t, compute causal 15-frame mean of the 23 tactile features (state[11:34]).
  2. Fit standardized LogisticRegression on frames in [lift_start_rel, branch_frame_rel)
     of train episodes using the episode label (heavy=1, normal=0).
  3. Generate p_heavy(t) for every frame of every episode:
       - Train episodes: 5-fold episode-level StratifiedKFold out-of-fold predictions
       - Test episodes:  estimator trained on the full train fold
  4. Report estimator accuracy at divergence_onset - 1 (and branch_frame_rel) on test episodes.
  5. Save local dataset (state: 11 joints + 1 p_heavy(t) = 12-dim) with verified parity.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def causal_rolling_mean(arr: np.ndarray, window: int = 15) -> np.ndarray:
    """Causal rolling mean over [max(0, t - window + 1), t] along axis 0."""
    n, d = arr.shape
    csum = np.zeros((n + 1, d), dtype=np.float64)
    csum[1:] = np.cumsum(arr.astype(np.float64), axis=0)
    idx_hi = np.arange(1, n + 1)
    idx_lo = np.maximum(0, idx_hi - window)
    counts = (idx_hi - idx_lo)[:, None].astype(np.float64)
    return ((csum[idx_hi] - csum[idx_lo]) / counts).astype(np.float32)


def compute_array_stats(arr: np.ndarray) -> dict[str, Any]:
    a = arr.astype(np.float64)
    if a.ndim == 1:
        a = a[:, None]
    return {
        "min": a.min(axis=0).tolist(),
        "max": a.max(axis=0).tolist(),
        "mean": a.mean(axis=0).tolist(),
        "std": a.std(axis=0).tolist(),
        "count": [int(a.shape[0])],
        "q01": np.quantile(a, 0.01, axis=0).tolist(),
        "q10": np.quantile(a, 0.10, axis=0).tolist(),
        "q50": np.quantile(a, 0.50, axis=0).tolist(),
        "q90": np.quantile(a, 0.90, axis=0).tolist(),
        "q99": np.quantile(a, 0.99, axis=0).tolist(),
    }


def wilson_ci95(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def compute_div_onset_from_arrays(
    states_11: dict[int, np.ndarray],
    ep_meta: dict[int, dict[str, Any]],
    train_eps: list[int],
    std_thresh: float = 1.0,
    min_rad_diff: float = 0.03,
    min_len: int = 5,
    max_dt: int = 120,
) -> int:
    """Exact same train-only divergence_onset definition as scripts/eval_offline.py."""
    buckets: dict[int, dict[int, list[np.ndarray]]] = {0: defaultdict(list), 1: defaultdict(list)}
    for ep in train_eps:
        lbl = int(ep_meta[ep]["label"])
        lift = int(ep_meta[ep]["lift_start_rel"])
        st = states_11[ep]
        s0 = st[lift]
        for fi in range(lift, min(len(st), lift + max_dt)):
            buckets[lbl][fi - lift].append(st[fi] - s0)
    hits = []
    for dt in range(max_dt):
        if len(buckets[0][dt]) < 3 or len(buckets[1][dt]) < 3:
            hits.append(False)
            continue
        a = np.vstack(buckets[1][dt])
        b = np.vstack(buckets[0][dt])
        va = np.var(a, axis=0, ddof=1)
        vb = np.var(b, axis=0, ddof=1)
        sp = np.sqrt(((len(a) - 1) * va + (len(b) - 1) * vb) / (len(a) + len(b) - 2))
        diff = np.abs(a.mean(axis=0) - b.mean(axis=0))
        d = np.divide(diff, np.maximum(sp, 1e-8))
        hits.append(bool(np.any((d > std_thresh) & (diff >= min_rad_diff))))
    run = 0
    for dt, f in enumerate(hits):
        run = run + 1 if f else 0
        if run >= min_len:
            return dt - min_len + 1
    return 47


def make_clf(seed: int = 42) -> Pipeline:
    return Pipeline([
        ("sc", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
    ])


def write_cond_dataset(
    out_dir: Path,
    ref_notac_dir: Path,
    ep_rows: list[dict[str, Any]],
    p_heavy_map: dict[int, np.ndarray],
) -> None:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    data_out = out_dir / "data" / "chunk-000"
    vid_out = out_dir / "videos" / "observation.images.scene" / "chunk-000"
    ep_meta_out = out_dir / "meta" / "episodes" / "chunk-000"
    for d in (data_out, vid_out, ep_meta_out):
        d.mkdir(parents=True, exist_ok=True)

    ref_info = json.loads((ref_notac_dir / "meta" / "info.json").read_text(encoding="utf-8"))
    ref_stats = json.loads((ref_notac_dir / "meta" / "stats.json").read_text(encoding="utf-8"))
    ref_ep_meta = pq.read_table(ref_notac_dir / "meta" / "episodes" / "chunk-000" / "file-000.parquet").to_pandas()

    all_states = []
    ep_meta_rows = []
    for row in ep_rows:
        ep_i = int(row["episode_index"])
        ref_tbl = pq.read_table(ref_notac_dir / "data" / "chunk-000" / f"file-{ep_i:03d}.parquet")
        st_11 = np.asarray(ref_tbl["observation.state"].to_pylist(), dtype=np.float32)
        act_11 = np.asarray(ref_tbl["action"].to_pylist(), dtype=np.float32)
        ts = np.asarray(ref_tbl["timestamp"].to_pylist(), dtype=np.float32)
        fi = np.asarray(ref_tbl["frame_index"].to_pylist(), dtype=np.int64)
        ei = np.asarray(ref_tbl["episode_index"].to_pylist(), dtype=np.int64)
        gi = np.asarray(ref_tbl["index"].to_pylist(), dtype=np.int64)
        ti = np.asarray(ref_tbl["task_index"].to_pylist(), dtype=np.int64)

        p_col = p_heavy_map[ep_i].reshape(-1, 1).astype(np.float32)
        assert p_col.shape[0] == st_11.shape[0], f"Row mismatch ep {ep_i}"
        st_12 = np.concatenate([st_11, p_col], axis=1)
        assert np.all(np.isfinite(st_12)), f"Non-finite state in ep {ep_i}"

        schema = pa.schema([
            ("observation.state", pa.list_(pa.float32(), 12)),
            ("action", pa.list_(pa.float32(), 11)),
            ("timestamp", pa.float32()),
            ("frame_index", pa.int64()),
            ("episode_index", pa.int64()),
            ("index", pa.int64()),
            ("task_index", pa.int64()),
        ])
        tbl = pa.table(
            {
                "observation.state": pa.FixedSizeListArray.from_arrays(pa.array(st_12.reshape(-1), type=pa.float32()), 12),
                "action": pa.FixedSizeListArray.from_arrays(pa.array(act_11.reshape(-1), type=pa.float32()), 11),
                "timestamp": pa.array(ts, type=pa.float32()),
                "frame_index": pa.array(fi, type=pa.int64()),
                "episode_index": pa.array(ei, type=pa.int64()),
                "index": pa.array(gi, type=pa.int64()),
                "task_index": pa.array(ti, type=pa.int64()),
            },
            schema=schema,
        )
        pq.write_table(tbl, data_out / f"file-{ep_i:03d}.parquet")
        shutil.copy2(
            ref_notac_dir / "videos" / "observation.images.scene" / "chunk-000" / f"file-{ep_i:03d}.mp4",
            vid_out / f"file-{ep_i:03d}.mp4",
        )
        mrow = ref_ep_meta.iloc[ep_i].to_dict()
        for sk, sv in compute_array_stats(st_12).items():
            mrow[f"stats/observation.state/{sk}"] = sv
        ep_meta_rows.append(mrow)
        all_states.append(st_12)

    pq.write_table(pa.Table.from_pandas(pd.DataFrame(ep_meta_rows), preserve_index=False), ep_meta_out / "file-000.parquet")
    shutil.copy2(ref_notac_dir / "meta" / "tasks.parquet", out_dir / "meta" / "tasks.parquet")

    cat_states = np.concatenate(all_states, axis=0)
    new_stats = dict(ref_stats)
    new_stats["observation.state"] = compute_array_stats(cat_states)
    assert all(v > 0 for v in new_stats["observation.state"]["std"]), "Zero-std dim!"
    (out_dir / "meta" / "stats.json").write_text(json.dumps(new_stats, indent=2) + "\n", encoding="utf-8")

    new_info = json.loads(json.dumps(ref_info))
    new_info["features"]["observation.state"] = {
        "dtype": "float32",
        "shape": [12],
        "names": ref_info["features"]["observation.state"]["names"] + ["tac_p_heavy"],
    }
    (out_dir / "meta" / "info.json").write_text(json.dumps(new_info, indent=4) + "\n", encoding="utf-8")
    print(f"Wrote {out_dir}: {len(ep_rows)} eps, {cat_states.shape[0]} frames, state=[12], action=[11], p_heavy std={new_stats['observation.state']['std'][11]:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits-json", type=Path, default=Path("splits.json"))
    parser.add_argument("--episodes-csv", type=Path, default=Path("data/episodes.csv"))
    parser.add_argument("--tactile-dir", type=Path, default=Path("processed/box_tactile_modules25"))
    parser.add_argument("--notactile-dir", type=Path, default=Path("processed/box_notactile"))
    parser.add_argument("--out-root", type=Path, default=Path("processed"))
    parser.add_argument("--stats-out", type=Path, default=Path("analysis/cond_estimator_stats.json"))
    parser.add_argument("--window", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    splits = json.loads(args.splits_json.read_text(encoding="utf-8"))
    with open(args.episodes_csv, encoding="utf-8") as f:
        ep_rows = list(csv.DictReader(f))
    ep_meta = {int(r["episode_index"]): r for r in ep_rows}

    # Load all states & compute causal 15-frame tactile means
    states_11: dict[int, np.ndarray] = {}
    tac_causal: dict[int, np.ndarray] = {}
    for r in ep_rows:
        ep = int(r["episode_index"])
        tbl = pq.read_table(args.tactile_dir / "data/chunk-000" / f"file-{ep:03d}.parquet", columns=["observation.state"])
        st = np.asarray(tbl["observation.state"].to_pylist(), dtype=np.float32)
        states_11[ep] = st[:, :11]
        tac_causal[ep] = causal_rolling_mean(st[:, 11:34], window=args.window)

    summary: dict[str, Any] = {"window": args.window, "folds": {}}
    for fold_name in ("foldA", "foldB"):
        train_eps: list[int] = splits["folds"][fold_name]["train_episodes"]
        test_eps: list[int] = splits["folds"][fold_name]["test_episodes"]
        y_train_ep = np.array([int(ep_meta[e]["label"]) for e in train_eps], dtype=np.int64)
        div_onset = compute_div_onset_from_arrays(states_11, ep_meta, train_eps)

        def collect_frames(ep_list: list[int]) -> tuple[np.ndarray, np.ndarray]:
            xs, ys = [], []
            for ep in ep_list:
                m = ep_meta[ep]
                s = int(m["lift_start_rel"])
                e = int(m["branch_frame_rel"])
                xs.append(tac_causal[ep][s:e])
                ys.append(np.full(e - s, int(m["label"]), dtype=np.int64))
            return np.vstack(xs), np.concatenate(ys)

        p_heavy_map: dict[int, np.ndarray] = {}

        # Out-of-fold predictions for train episodes (5-fold StratifiedKFold by episode)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
        train_arr = np.asarray(train_eps)
        for tr_i, va_i in skf.split(train_arr, y_train_ep):
            tr_sub = train_arr[tr_i].tolist()
            va_sub = train_arr[va_i].tolist()
            Xtr, ytr = collect_frames(tr_sub)
            clf = make_clf(args.seed)
            clf.fit(Xtr, ytr)
            for ep in va_sub:
                p_heavy_map[ep] = clf.predict_proba(tac_causal[ep])[:, 1].astype(np.float32)

        # Full train-fold estimator for test episodes
        Xtr_full, ytr_full = collect_frames(train_eps)
        clf_full = make_clf(args.seed)
        clf_full.fit(Xtr_full, ytr_full)
        for ep in test_eps:
            p_heavy_map[ep] = clf_full.predict_proba(tac_causal[ep])[:, 1].astype(np.float32)

        # Evaluate estimator on test episodes at divergence_onset - 1 and branch_frame_rel
        # Also evaluate OOF train accuracy at divergence_onset - 1 for reference
        def eval_at(ep_list: list[int]) -> dict[str, Any]:
            c_div = h_div = n_div = nh = nn = c_br = 0
            p_div_h, p_div_n = [], []
            for ep in ep_list:
                m = ep_meta[ep]
                lbl = int(m["label"])
                g0 = int(m["grasp_start_rel"])
                lift = int(m["lift_start_rel"])
                br = int(m["branch_frame_rel"])
                div_fr = int(np.clip(lift + div_onset - 1, g0, br))
                pd_ = float(p_heavy_map[ep][div_fr])
                pb_ = float(p_heavy_map[ep][br])
                ok_d = int((1 if pd_ >= 0.5 else 0) == lbl)
                ok_b = int((1 if pb_ >= 0.5 else 0) == lbl)
                c_div += ok_d
                c_br += ok_b
                if lbl == 1:
                    nh += 1; h_div += ok_d; p_div_h.append(pd_)
                else:
                    nn += 1; n_div += ok_d; p_div_n.append(pd_)
            lo, hi = wilson_ci95(c_div, len(ep_list))
            return {
                "n": len(ep_list),
                "acc_div": c_div / len(ep_list),
                "correct_div": c_div,
                "ci95_div": [lo, hi],
                "heavy_acc_div": h_div / max(nh, 1),
                "normal_acc_div": n_div / max(nn, 1),
                "acc_branch": c_br / len(ep_list),
                "correct_branch": c_br,
                "mean_p_heavy_at_div": float(np.mean(p_div_h)),
                "mean_p_normal_at_div": float(np.mean(p_div_n)),
            }

        te_ev = eval_at(test_eps)
        tr_ev = eval_at(train_eps)
        summary["folds"][fold_name] = {
            "divergence_onset_rel_liftoff": div_onset,
            "test_estimator": te_ev,
            "train_oof_estimator": tr_ev,
        }
        print(f"\n=== {fold_name} (div_onset=+{div_onset} fr) ===")
        print(f"  TEST estimator:  acc@div={te_ev['acc_div']:.4f} ({te_ev['correct_div']}/{te_ev['n']}, CI={te_ev['ci95_div'][0]:.3f}..{te_ev['ci95_div'][1]:.3f}, H={te_ev['heavy_acc_div']:.2f}, N={te_ev['normal_acc_div']:.2f}) | acc@br={te_ev['acc_branch']:.4f} ({te_ev['correct_branch']}/{te_ev['n']})")
        print(f"                   mean p_heavy: heavy={te_ev['mean_p_heavy_at_div']:.3f}, normal={te_ev['mean_p_normal_at_div']:.3f}")
        print(f"  TRAIN OOF est.:  acc@div={tr_ev['acc_div']:.4f} ({tr_ev['correct_div']}/{tr_ev['n']}, H={tr_ev['heavy_acc_div']:.2f}, N={tr_ev['normal_acc_div']:.2f})")

        # Build local dataset processed/box_tactile_cond_<fold>
        out_dir = args.out_root / f"box_tactile_cond_{fold_name}"
        write_cond_dataset(out_dir, args.notactile_dir, ep_rows, p_heavy_map)

        # Verify bit-for-bit parity vs box_notactile
        for ep in range(len(ep_rows)):
            t1 = pq.read_table(args.notactile_dir / "data/chunk-000" / f"file-{ep:03d}.parquet")
            t2 = pq.read_table(out_dir / "data/chunk-000" / f"file-{ep:03d}.parquet")
            assert t1.num_rows == t2.num_rows
            s1 = np.asarray(t1["observation.state"].to_pylist(), dtype=np.float32)
            s2 = np.asarray(t2["observation.state"].to_pylist(), dtype=np.float32)
            a1 = np.asarray(t1["action"].to_pylist(), dtype=np.float32)
            a2 = np.asarray(t2["action"].to_pylist(), dtype=np.float32)
            assert np.array_equal(s1, s2[:, :11]) and np.array_equal(a1, a2)
        print(f"  PARITY OK: {out_dir} matches {args.notactile_dir} on all {len(ep_rows)} episodes!")

    args.stats_out.parent.mkdir(parents=True, exist_ok=True)
    args.stats_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved estimator summary to {args.stats_out}")


if __name__ == "__main__":
    main()
