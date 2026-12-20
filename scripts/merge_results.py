#!/usr/bin/env python3
"""Merge all results/*/eval_results.json files into a unified comparison table
(CSV + Markdown) and optional paired T-vs-N decision accuracy plots per family/fold.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def fmt_float(v: Any, digits: int = 3) -> str:
    if v is None:
        return "n/a"
    try:
        fv = float(v)
    except Exception:
        return "n/a"
    if fv != fv:  # NaN check
        return "n/a"
    return f"{fv:.{digits}f}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge ImiTac offline evaluation JSONs.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--out-md", type=Path, default=Path("results/summary.md"))
    parser.add_argument("--out-csv", type=Path, default=Path("results/summary.csv"))
    args = parser.parse_args()

    json_paths = sorted(args.results_dir.glob("*/eval_results.json"))
    if not json_paths:
        print(f"No eval_results.json files found under {args.results_dir}")
        return

    rows = []
    for jp in json_paths:
        d = json.loads(jp.read_text(encoding="utf-8"))
        swap = d.get("swap_test") or {}
        swap_div = d.get("swap_test_at_divergence_onset") or {}
        l1 = d.get("action_l1_by_phase") or {}
        rows.append({
            "run_name": d["run_name"],
            "family": d["family"],
            "variant": d["variant"],
            "tactile": d["tactile"],
            "fold": d["fold"],
            "owner": d.get("owner") or "",
            "horizon": d["action_horizon"],
            "n_obs_steps": d["n_obs_steps"],
            "n_test": d["n_test_episodes"],
            "div_onset_fr": d.get("divergence_onset_rel_liftoff"),
            "acc_at_div_onset": d.get("accuracy_at_divergence_onset"),
            "heavy_acc_div": d.get("heavy_accuracy_at_divergence_onset"),
            "normal_acc_div": d.get("normal_accuracy_at_divergence_onset"),
            "acc_at_branch": d["accuracy_at_branch"],
            "heavy_acc": d["heavy_accuracy_at_branch"],
            "normal_acc": d["normal_accuracy_at_branch"],
            "dec_time_mean_fr": d["decision_time_mean_fr"],
            "dec_time_median_fr": d["decision_time_median_fr"],
            "swap_flip_div": swap_div.get("swap_other_class", {}).get("flip_rate"),
            "swap_flip_rate": swap.get("swap_other_class", {}).get("flip_rate"),
            "zero_flip_rate": swap.get("zero_tactile", {}).get("flip_rate"),
            "mean_flip_rate": swap.get("class_mean_other", {}).get("flip_rate"),
            "l1_grasp_to_lift": l1.get("grasp_to_lift", {}).get("step0_l1"),
            "l1_lift_to_branch": l1.get("lift_to_branch", {}).get("step0_l1"),
            "l1_post_branch": l1.get("post_branch", {}).get("step0_l1"),
        })

    # Write CSV
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Write Markdown comparison table
    md_lines = [
        "# ImiTac Group Experiment Summary",
        "",
        "> **Note:** Compare `dec_time_mean_fr` / `dec_time_median_fr` **only within a model family** "
        "(`act_T` vs. `act_N`, `dp_T` vs. `dp_N`), because ACT (`chunk_size=100`, `n_obs_steps=1`) "
        "and Diffusion Policy (`horizon=64`, `n_action_steps=32`, `n_obs_steps=2`) differ in horizon and history.",
        "",
        "| Run | Owner | Family | Tactile | Fold | H | DivOnset | **Acc@DivOnset** | Acc@Branch | Dec. t (fr, mean / med) | Swap@Div | Swap@Br | Zero@Br | Mean@Br | L1 lift→br | L1 post |",
        "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        dt_str = f"{fmt_float(r['dec_time_mean_fr'], 1)} / {fmt_float(r['dec_time_median_fr'], 1)}"
        md_lines.append(
            f"| `{r['run_name']}` | {r['owner']} | `{r['family']}` | {r['tactile']} | `{r['fold']}` | {r['horizon']} | +{fmt_float(r['div_onset_fr'], 0)} "
            f"| **{fmt_float(r['acc_at_div_onset'], 3)}** | {fmt_float(r['acc_at_branch'], 3)} "
            f"| {dt_str} | {fmt_float(r['swap_flip_div'], 3)} | {fmt_float(r['swap_flip_rate'], 3)} | {fmt_float(r['zero_flip_rate'], 3)} | {fmt_float(r['mean_flip_rate'], 3)} "
            f"| {fmt_float(r['l1_lift_to_branch'], 4)} | {fmt_float(r['l1_post_branch'], 4)} |"
        )
    args.out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"Merged {len(rows)} run(s) -> {args.out_md} and {args.out_csv}")


if __name__ == "__main__":
    main()
