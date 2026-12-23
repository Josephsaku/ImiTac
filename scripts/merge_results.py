#!/usr/bin/env python3
"""Merge all results/*/eval_results.json files into a unified comparison table
(CSV + Markdown) including:
  - Wilson 95% confidence intervals per run
  - Pooled variant summary across both folds (78 episodes) with Wilson 95% CI
    (n = unique episodes; training seeds are averaged, not counted as extra samples)
  - Exact two-sided McNemar test comparing paired T vs. N predictions at divergence_onset
  - Noise-floor flip rates for Diffusion Policy (same input, different seed).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any


def fmt_float(v: Any, digits: int = 3) -> str:
    if v is None:
        return "n/a"
    try:
        fv = float(v)
    except Exception:
        return "n/a"
    if math.isnan(fv):
        return "n/a"
    return f"{fv:.{digits}f}"


def wilson_ci95(k: float, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def mcnemar_exact(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value from discordant counts b (T right, N wrong) and c (T wrong, N right)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Sum 2 * P(X <= k) for Binomial(n, 0.5), capped at 1.0
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0 ** n)
    return min(1.0, 2.0 * tail)


def mcnemar_pair(d_t: dict[str, Any], d_n: dict[str, Any], key: str = "correct_at_div_onset") -> dict[str, Any]:
    map_t = {int(r["episode_index"]): int(r[key]) for r in d_t["per_episode"]}
    map_n = {int(r["episode_index"]): int(r[key]) for r in d_n["per_episode"]}
    if len(map_t) != len(d_t["per_episode"]) or len(map_n) != len(d_n["per_episode"]):
        raise ValueError("McNemar needs one prediction per episode; got repeated episodes (multiple seeds?)")
    common = sorted(set(map_t) & set(map_n))
    b = sum(1 for e in common if map_t[e] == 1 and map_n[e] == 0)
    c = sum(1 for e in common if map_t[e] == 0 and map_n[e] == 1)
    both_ok = sum(1 for e in common if map_t[e] == 1 and map_n[e] == 1)
    both_bad = sum(1 for e in common if map_t[e] == 0 and map_n[e] == 0)
    return {
        "n": len(common),
        "t_acc": sum(map_t[e] for e in common) / max(len(common), 1),
        "n_acc": sum(map_n[e] for e in common) / max(len(common), 1),
        "b_t_only": b,
        "c_n_only": c,
        "both_ok": both_ok,
        "both_bad": both_bad,
        "p_exact": mcnemar_exact(b, c),
    }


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

    loaded: dict[str, dict[str, Any]] = {}
    rows = []
    for jp in json_paths:
        d = json.loads(jp.read_text(encoding="utf-8"))
        if d["run_name"] in loaded:
            raise ValueError(f"Duplicate run_name {d['run_name']!r} in {jp}; give each seed its own _s<seed> suffix")
        loaded[d["run_name"]] = d
        swap = d.get("swap_test") or {}
        swap_div = d.get("swap_test_at_divergence_onset") or {}
        l1 = d.get("action_l1_by_phase") or {}
        n_te = int(d["n_test_episodes"])
        k_div = int(d.get("correct_at_divergence_onset", 0))
        lo_d, hi_d = wilson_ci95(k_div, n_te)
        rows.append({
            "run_name": d["run_name"],
            "family": d["family"],
            "variant": d["variant"],
            "tactile": d["tactile"],
            "fold": d["fold"],
            "owner": d.get("owner") or "",
            "horizon": d["action_horizon"],
            "n_obs_steps": d["n_obs_steps"],
            "n_test": n_te,
            "div_onset_fr": d.get("divergence_onset_rel_liftoff"),
            "acc_at_div_onset": d.get("accuracy_at_divergence_onset"),
            "div_ci95_low": lo_d,
            "div_ci95_high": hi_d,
            "heavy_acc_div": d.get("heavy_accuracy_at_divergence_onset"),
            "normal_acc_div": d.get("normal_accuracy_at_divergence_onset"),
            "acc_at_branch": d["accuracy_at_branch"],
            "heavy_acc": d["heavy_accuracy_at_branch"],
            "normal_acc": d["normal_accuracy_at_branch"],
            "dec_time_mean_fr": d["decision_time_mean_fr"],
            "dec_time_median_fr": d["decision_time_median_fr"],
            "noise_flip_div": d.get("noise_floor_flip_rate_at_divergence_onset"),
            "noise_flip_br": d.get("noise_floor_flip_rate_at_branch"),
            "swap_flip_div": swap_div.get("swap_other_class", swap_div.get("flip_cond", {})).get("flip_rate"),
            "zero_flip_div": swap_div.get("zero_tactile", swap_div.get("cond_0.5", {})).get("flip_rate"),
            "swap_flip_rate": swap.get("swap_other_class", swap.get("flip_cond", {})).get("flip_rate"),
            "zero_flip_rate": swap.get("zero_tactile", swap.get("cond_0.5", {})).get("flip_rate"),
            "mean_flip_rate": swap.get("class_mean_other", swap.get("cond_oracle", {})).get("flip_rate"),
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

    # Pooled variant stats across both folds
    pooled_variants: dict[str, dict[str, Any]] = {}
    for var in ("act_C", "act_T", "act_N", "dp_T", "dp_N"):
        parts = [loaded[rn] for rn in sorted(loaded) if loaded[rn]["variant"] == var]
        if not parts:
            continue
        eps = [r for p in parts for r in p["per_episode"]]
        n = len(eps)
        k_div = sum(int(r["correct_at_div_onset"]) for r in eps)
        k_br = sum(int(r["correct_at_branch"]) for r in eps)
        h_eps = [r for r in eps if int(r["label"]) == 1]
        n_eps = [r for r in eps if int(r["label"]) == 0]
        # Seeds re-evaluate the same episodes, so the CI uses unique episodes as sample size.
        n_unique = len({int(r["episode_index"]) for r in eps})
        lo_d, hi_d = wilson_ci95(k_div / n * n_unique, n_unique)
        lo_b, hi_b = wilson_ci95(k_br / n * n_unique, n_unique)
        pooled_variants[var] = {
            "n": n, "n_unique": n_unique, "k_div": k_div, "acc_div": k_div / n, "ci_div": (lo_d, hi_d),
            "h_div": sum(int(r["correct_at_div_onset"]) for r in h_eps) / max(len(h_eps), 1),
            "n_div": sum(int(r["correct_at_div_onset"]) for r in n_eps) / max(len(n_eps), 1),
            "k_br": k_br, "acc_br": k_br / n, "ci_br": (lo_b, hi_b),
            "eps_combined": {"per_episode": eps},
        }

    # Write Markdown report
    md_lines = [
        "# ImiTac Group Experiment Summary",
        "",
        "> **Note:** Compare `dec_time_mean_fr` / `dec_time_median_fr` **only within a model family** "
        "(`act_T` vs. `act_N`, `dp_T` vs. `dp_N`), because ACT (`chunk_size=100`, `n_obs_steps=1`) "
        "and Diffusion Policy (eval-only `dp_eval_horizon=63 = horizon - n_obs_steps + 1`, `n_obs_steps=2`; "
        "training keeps `n_action_steps=32`) differ in horizon and history.",
        "",
        "## Per-Run Results",
        "",
        "| Run | Owner | Fam | Tac | Fold | H | Div | **Acc@Div [95% CI]** | H / N | Acc@Br | Dec. t (fr, μ/med) | Noise@Div | Noise@Br | Swap@Div | Zero@Div | Swap@Br | L1 lift→br | L1 post |",
        "|---|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        dt_str = f"{fmt_float(r['dec_time_mean_fr'], 1)} / {fmt_float(r['dec_time_median_fr'], 1)}"
        ci_str = f"**{fmt_float(r['acc_at_div_onset'], 3)}** [{fmt_float(r['div_ci95_low'], 2)}, {fmt_float(r['div_ci95_high'], 2)}]"
        hn_str = f"{fmt_float(r['heavy_acc_div'], 2)} / {fmt_float(r['normal_acc_div'], 2)}"
        md_lines.append(
            f"| `{r['run_name']}` | {r['owner']} | `{r['family']}` | {r['tactile']} | `{r['fold']}` | {r['horizon']} | +{fmt_float(r['div_onset_fr'], 0)} "
            f"| {ci_str} | {hn_str} | {fmt_float(r['acc_at_branch'], 3)} | {dt_str} "
            f"| {fmt_float(r['noise_flip_div'], 3)} | {fmt_float(r['noise_flip_br'], 3)} "
            f"| {fmt_float(r['swap_flip_div'], 3)} | {fmt_float(r['zero_flip_div'], 3)} | {fmt_float(r['swap_flip_rate'], 3)} "
            f"| {fmt_float(r['l1_lift_to_branch'], 4)} | {fmt_float(r['l1_post_branch'], 4)} |"
        )

    # Pooled variant table
    if pooled_variants:
        md_lines.extend([
            "",
            "## Pooled Across Both Folds (78 Episodes per Variant)",
            "",
            *([
                "> **Note:** Multiple seeds per episode. `Correct / Total` counts all evaluations; the CIs use the number "
                "of unique episodes. They do not cover seed or session variance.",
                "",
            ] if any(pv["n"] != pv["n_unique"] for pv in pooled_variants.values()) else []),
            "| Variant | Correct / Total | **Acc@Div [Wilson 95% CI]** | Heavy / Normal (@Div) | Acc@Br [Wilson 95% CI] |",
            "|---|---:|---|---:|---|",
        ])
        for var, pv in pooled_variants.items():
            lo_d, hi_d = pv["ci_div"]
            lo_b, hi_b = pv["ci_br"]
            md_lines.append(
                f"| `{var}` | {pv['k_div']}/{pv['n']} | **{pv['acc_div']:.3f}** [{lo_d:.3f}, {hi_d:.3f}] "
                f"| {pv['h_div']:.3f} / {pv['n_div']:.3f} | {pv['acc_br']:.3f} [{lo_b:.3f}, {hi_b:.3f}] |"
            )

    # Paired McNemar tests (per fold and pooled)
    pair_specs = [
        ("ACT_C vs ACT_N foldA", "act_C_foldA", "act_N_foldA"),
        ("ACT_C vs ACT_N foldB", "act_C_foldB", "act_N_foldB"),
        ("ACT_C vs ACT_T foldA", "act_C_foldA", "act_T_foldA"),
        ("ACT_C vs ACT_T foldB", "act_C_foldB", "act_T_foldB"),
        ("ACT foldA", "act_T_foldA", "act_N_foldA"),
        ("ACT foldB", "act_T_foldB", "act_N_foldB"),
        ("DP foldA", "dp_T_foldA", "dp_N_foldA"),
        ("DP foldB", "dp_T_foldB", "dp_N_foldB"),
    ]
    mc_lines = []
    for label, rt, rn in pair_specs:
        if rt in loaded and rn in loaded:
            mc = mcnemar_pair(loaded[rt], loaded[rn])
            mc_lines.append(
                f"| {label} | {mc['n']} | {mc['t_acc']:.3f} vs {mc['n_acc']:.3f} ({(mc['t_acc']-mc['n_acc'])*100:+.1f} pp) "
                f"| {mc['b_t_only']} / {mc['c_n_only']} | {mc['p_exact']:.4f} |"
            )
    for label, vt, vn in [("ACT_C vs ACT_N pooled", "act_C", "act_N"), ("ACT_C vs ACT_T pooled", "act_C", "act_T"), ("ACT pooled", "act_T", "act_N"), ("DP pooled", "dp_T", "dp_N")]:
        # With several seeds, the pooled test is reported per seed in the table below instead.
        if all(v in pooled_variants and pooled_variants[v]["n"] == pooled_variants[v]["n_unique"] for v in (vt, vn)):
            mc = mcnemar_pair(pooled_variants[vt]["eps_combined"], pooled_variants[vn]["eps_combined"])
            mc_lines.append(
                f"| **{label}** | **{mc['n']}** | **{mc['t_acc']:.3f} vs {mc['n_acc']:.3f} ({(mc['t_acc']-mc['n_acc'])*100:+.1f} pp)** "
                f"| {mc['b_t_only']} / {mc['c_n_only']} | **{mc['p_exact']:.4f}** |"
            )
    if mc_lines:
        md_lines.extend([
            "",
            "## Paired McNemar Exact Test (`T` vs. `N` at `divergence_onset - 1`)",
            "",
            "| Comparison | `n` | `T` vs `N` (Δ) | `b` (`T` only) / `c` (`N` only) | Exact two-sided `p` |",
            "|---|---:|---:|---:|---:|",
            *mc_lines,
        ])

    # Multi-seed summary (triggered when run_name contains _s<seed> or JSON has train_seed)
    seed_records: list[tuple[str, str, int, dict[str, Any]]] = []
    for rn, d in sorted(loaded.items()):
        seed = d.get("train_seed")
        m_s = re.match(r"^(.*)_s(\d+)$", rn)
        if seed is None and m_s:
            seed = int(m_s.group(2))
        if seed is not None:
            base_run = m_s.group(1) if m_s else rn
            seed_records.append((base_run, d["variant"], int(seed), d))

    if seed_records:
        # Per base_run (e.g. act_T_foldA) mean & range across seeds
        by_base: dict[str, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
        by_var_seed: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
        for base_run, var, seed, d in seed_records:
            by_base[base_run].append((seed, d))
            by_var_seed[(var, seed)].append(d)

        md_lines.extend([
            "",
            "## Multi-Seed Summary (Mean and Range Across Seeds)",
            "",
            "| Variant / Run | Seeds | `Acc@Div` Mean (Range `min–max`) | `Acc@Br` Mean (Range `min–max`) |",
            "|---|---:|---|---|",
        ])
        for base_run in sorted(by_base):
            items = sorted(by_base[base_run], key=lambda x: x[0])
            ad = [float(x[1]["accuracy_at_divergence_onset"]) for x in items]
            ab = [float(x[1]["accuracy_at_branch"]) for x in items]
            md_lines.append(
                f"| `{base_run}` | {len(items)} ({','.join(str(x[0]) for x in items)}) "
                f"| **{sum(ad)/len(ad):.3f}** ({min(ad):.3f}–{max(ad):.3f}) "
                f"| {sum(ab)/len(ab):.3f} ({min(ab):.3f}–{max(ab):.3f}) |"
            )
        # Pooled per variant across both folds for each seed, then mean & range over seeds
        for var in ("act_C", "act_T", "act_N", "dp_T", "dp_N"):
            seeds_v = sorted(s for (v, s) in by_var_seed if v == var and len(by_var_seed[(v, s)]) == 2)
            if not seeds_v:
                continue
            ad_p, ab_p = [], []
            for s in seeds_v:
                eps = [r for d in by_var_seed[(var, s)] for r in d["per_episode"]]
                ad_p.append(sum(int(r["correct_at_div_onset"]) for r in eps) / len(eps))
                ab_p.append(sum(int(r["correct_at_branch"]) for r in eps) / len(eps))
            md_lines.append(
                f"| **`{var}` (pooled 78)** | {len(seeds_v)} ({','.join(str(s) for s in seeds_v)}) "
                f"| **{sum(ad_p)/len(ad_p):.3f}** ({min(ad_p):.3f}–{max(ad_p):.3f}) "
                f"| {sum(ab_p)/len(ab_p):.3f} ({min(ab_p):.3f}–{max(ab_p):.3f}) |"
            )

        # Per-seed T vs N differences (foldA, foldB, pooled)
        all_seeds = sorted({s for _, _, s, _ in seed_records})
        diff_lines = []
        for s in all_seeds:
            lookup = {(base_run, seed): d for base_run, _, seed, d in seed_records}
            for fam, vt, vn in [("ACT_C vs ACT_N", "act_C", "act_N"), ("ACT_C vs ACT_T", "act_C", "act_T"), ("ACT", "act_T", "act_N"), ("DP", "dp_T", "dp_N")]:
                for fold in ("foldA", "foldB"):
                    dt = lookup.get((f"{vt}_{fold}", s))
                    dn = lookup.get((f"{vn}_{fold}", s))
                    if dt and dn:
                        mc = mcnemar_pair(dt, dn)
                        diff_lines.append(
                            f"| {fam} `{fold}` | `{s}` | {mc['n']} | {mc['t_acc']:.3f} vs {mc['n_acc']:.3f} (**{(mc['t_acc']-mc['n_acc'])*100:+.1f} pp**) | {mc['b_t_only']}/{mc['c_n_only']} | {mc['p_exact']:.4f} |"
                        )
                dta, dna = lookup.get((f"{vt}_foldA", s)), lookup.get((f"{vn}_foldA", s))
                dtb, dnb = lookup.get((f"{vt}_foldB", s)), lookup.get((f"{vn}_foldB", s))
                if dta and dna and dtb and dnb:
                    mc = mcnemar_pair(
                        {"per_episode": dta["per_episode"] + dtb["per_episode"]},
                        {"per_episode": dna["per_episode"] + dnb["per_episode"]},
                    )
                    diff_lines.append(
                        f"| **{fam} pooled** | **`{s}`** | {mc['n']} | **{mc['t_acc']:.3f} vs {mc['n_acc']:.3f} ({(mc['t_acc']-mc['n_acc'])*100:+.1f} pp)** | {mc['b_t_only']}/{mc['c_n_only']} | **{mc['p_exact']:.4f}** |"
                    )
        if diff_lines:
            md_lines.extend([
                "",
                "## Per-Seed `T` vs. `N` Difference (`Acc@Div`, Exact McNemar)",
                "",
                "| Comparison | Seed | `n` | `T` vs `N` (Δ) | `b`/`c` | Exact `p` |",
                "|---|---|---:|---:|---:|---:|",
                *diff_lines,
            ])

    args.out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"Merged {len(rows)} run(s) -> {args.out_md} and {args.out_csv}")


if __name__ == "__main__":
    main()
