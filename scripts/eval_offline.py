#!/usr/bin/env python3
"""Offline evaluation script for ACT and Diffusion Policy LeRobot v0.7.1 checkpoints.

Evaluates on the fold's test episodes strictly using observations up to branch_frame_rel
for decision metrics:
  - Accuracy at branch_frame_rel (overall & per class)
  - Decision time relative to lift_start_rel (first frame remaining correct until branch_frame_rel)
  - Tactile perturbation / swap tests (T models only):
      (a) swap_other_class (liftoff-aligned opposite-class test episode)
      (b) zero_tactile (tactile slice set to 0)
      (c) class_mean_other (train-only opposite-class mean aligned to liftoff)
  - Action L1 error per episode phase (step 0 and chunk mean)
  - English plot of decision accuracy vs. frames relative to lift_start_rel
  - Standardized JSON (eval_results.json) and Markdown (eval_results.md) outputs.

All labels and comments are in English.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
from lerobot.policies.factory import make_pre_post_processors


def _parse_features(raw: dict[str, Any] | None) -> dict[str, PolicyFeature] | None:
    if not raw:
        return None
    out = {}
    for k, v in raw.items():
        out[k] = PolicyFeature(type=FeatureType(v["type"]), shape=tuple(v["shape"]))
    return out


def _build_policy_config_from_dict(pol_cfg: dict[str, Any], device: str) -> ACTConfig | DiffusionConfig:
    """Construct ACTConfig/DiffusionConfig directly without draccus.

    Workaround for a draccus typing error on Python 3.14 (`Dict[...] | None is not callable`).
    Confirmed working with standard PreTrainedConfig.from_pretrained on Python 3.12.3.
    """
    ptype = pol_cfg["type"]
    cls = ACTConfig if ptype == "act" else DiffusionConfig
    valid_fields = set(cls.__dataclass_fields__.keys())
    kwargs: dict[str, Any] = {}
    for k, v in pol_cfg.items():
        if k == "type" or k not in valid_fields:
            continue
        if k in ("input_features", "output_features"):
            kwargs[k] = _parse_features(v)
        elif k == "normalization_mapping" and isinstance(v, dict):
            kwargs[k] = {mk: NormalizationMode(mv) for mk, mv in v.items()}
        elif k in ("crop_shape", "down_dims", "kernel_size", "n_groups") and isinstance(v, list):
            kwargs[k] = tuple(v)
        else:
            kwargs[k] = v
    kwargs["device"] = device
    return cls(**kwargs)


def load_policy_and_processors(ckpt_dir: Path, device: str):
    cfg_file = ckpt_dir / "config.json"
    pol_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
    ptype = pol_cfg.get("type")
    if ptype not in ("act", "diffusion"):
        raise ValueError(f"Unsupported policy type in {cfg_file}: {ptype}")
    config_obj = _build_policy_config_from_dict(pol_cfg, device=device)
    dp_eval_horizon: int | None = None
    if ptype == "diffusion":
        # Eval-only: expose the full predicted future horizon (training config untouched).
        dp_eval_horizon = int(config_obj.horizon - config_obj.n_obs_steps + 1)
        config_obj.n_action_steps = dp_eval_horizon
    policy_cls = ACTPolicy if ptype == "act" else DiffusionPolicy
    policy = policy_cls.from_pretrained(str(ckpt_dir), config=config_obj)
    if ptype == "diffusion" and dp_eval_horizon is not None:
        policy.config.n_action_steps = dp_eval_horizon
        policy.diffusion.config.n_action_steps = dp_eval_horizon
    policy.to(device)
    policy.eval()
    pre, post = make_pre_post_processors(
        policy.config,
        pretrained_path=str(ckpt_dir),
    )
    return policy, pre, post, ptype, dp_eval_horizon


def build_ep_index_map(ds: LeRobotDataset) -> dict[int, tuple[int, int]]:
    """Map episode_index -> (from_index, to_index) in the LeRobotDataset."""
    out: dict[int, tuple[int, int]] = {}
    ep_meta = ds.meta.episodes
    # LeRobot v3 stores episode metadata in a HuggingFace Dataset/Arrow table
    for i in range(len(ep_meta)):
        row = ep_meta[i]
        out[int(row["episode_index"])] = (int(row["dataset_from_index"]), int(row["dataset_to_index"]))
    return out


def compute_train_class_means(
    ds: LeRobotDataset,
    ep_ranges: dict[int, tuple[int, int]],
    ep_meta: dict[int, dict[str, Any]],
    train_eps: list[int],
    state_dim: int,
    joint_diff_thresh: float = 0.05,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], list[int], dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Compute train-only class-mean actions aligned to grasp_start_rel and
    train-only class-mean tactile vectors aligned to lift_start_rel.
    """
    act_buckets: dict[int, dict[int, list[np.ndarray]]] = {0: defaultdict(list), 1: defaultdict(list)}
    tac_buckets: dict[int, dict[int, list[np.ndarray]]] = {0: defaultdict(list), 1: defaultdict(list)}

    # Load only tabular columns directly via hf_dataset for speed (no video decoding!)
    hf = ds.hf_dataset
    for ep in train_eps:
        f0, f1 = ep_ranges[ep]
        m = ep_meta[ep]
        lbl = int(m["label"])
        g0 = int(m["grasp_start_rel"])
        lift = int(m["lift_start_rel"])
        actions = np.asarray(hf["action"][f0:f1], dtype=np.float32)
        states = np.asarray(hf["observation.state"][f0:f1], dtype=np.float32)
        for fi in range(f1 - f0):
            act_buckets[lbl][fi - g0].append(actions[fi])
            if state_dim > 11:
                tac_buckets[lbl][fi - lift].append(states[fi, 11:])

    mu_act_h = {dt: np.mean(vs, axis=0) for dt, vs in act_buckets[1].items() if len(vs) >= 3}
    mu_act_n = {dt: np.mean(vs, axis=0) for dt, vs in act_buckets[0].items() if len(vs) >= 3}
    mu_tac_h = {dt: np.mean(vs, axis=0) for dt, vs in tac_buckets[1].items() if len(vs) >= 1}
    mu_tac_n = {dt: np.mean(vs, axis=0) for dt, vs in tac_buckets[0].items() if len(vs) >= 1}

    # Select arm joints that diverge between heavy and normal after grasp_start (train only!)
    common_dts = sorted(dt for dt in set(mu_act_h) & set(mu_act_n) if dt >= 0)
    max_abs_diff = np.zeros(11, dtype=np.float32)
    for dt in common_dts:
        diff = np.abs(mu_act_h[dt] - mu_act_n[dt])
        max_abs_diff = np.maximum(max_abs_diff, diff)
    # Focus on arm joints (0..6) that show clear divergence at placement (hand joints are symmetric at release)
    joint_idx = [j for j in range(7) if max_abs_diff[j] >= joint_diff_thresh]
    if not joint_idx:
        joint_idx = list(range(7))
    return mu_act_h, mu_act_n, joint_idx, mu_tac_h, mu_tac_n


def score_action_chunk(
    chunk: np.ndarray,
    t_rel_ep: int,
    g0: int,
    mu_h: dict[int, np.ndarray],
    mu_n: dict[int, np.ndarray],
    joint_idx: list[int],
) -> float:
    """Project predicted relative action displacement (chunk[k] - chunk[0]) onto
    train-only (heavy - normal) displacement direction.

    Subtracting chunk[0] removes static grasp/session pose offsets (e.g., j4/j6)
    and improves robustness to lifting-speed differences across sessions (e.g.,
    heavy_dec18 vs. heavy_dec19). Works identically for any horizon (ACT 100, DP 32/64).

    Returns normalized score: +0.5 = heavy class mean, -0.5 = normal class mean, 0.0 = boundary.
    """
    dt0 = t_rel_ep - g0
    if dt0 not in mu_h or dt0 not in mu_n or chunk.shape[0] < 2:
        return 0.0
    num = 0.0
    den = 0.0
    mh0 = mu_h[dt0][joint_idx]
    mn0 = mu_n[dt0][joint_idx]
    c0 = chunk[0, joint_idx]
    for k in range(1, chunk.shape[0]):
        dt = dt0 + k
        if dt not in mu_h or dt not in mu_n:
            continue
        dh = mu_h[dt][joint_idx] - mh0
        dn = mu_n[dt][joint_idx] - mn0
        v = dh - dn
        mid = 0.5 * (dh + dn)
        vv = float(np.dot(v, v))
        if vv < 1e-8:
            continue
        num += float(np.dot((chunk[k, joint_idx] - c0) - mid, v))
        den += vv
    if den < 1e-8:
        return 0.0
    return num / den


def build_obs_dict(
    frames_state: list[np.ndarray],
    frames_img: list[torch.Tensor] | dict[int, torch.Tensor],
    t_idx: int,
    n_obs_steps: int,
    override_states: dict[int, np.ndarray] | None = None,
) -> dict[str, torch.Tensor]:
    """Build LeRobot observation dict with n_obs_steps history (repeating frame 0 when needed).

    When override_states is provided, any history index present in the dict uses the overridden
    state vector (allowing tactile perturbations across ALL n_obs_steps frames).
    """
    if n_obs_steps == 1:
        st = override_states[t_idx] if (override_states is not None and t_idx in override_states) else frames_state[t_idx]
        return {
            "observation.state": torch.from_numpy(st.astype(np.float32)),
            "observation.images.scene": frames_img[t_idx].clone(),
        }
    idxs = [max(0, t_idx - (n_obs_steps - 1 - k)) for k in range(n_obs_steps)]
    st_list = [
        (override_states[i] if (override_states is not None and i in override_states) else frames_state[i])
        for i in idxs
    ]
    # For n_obs_steps > 1 (DP), LeRobot's preprocessor treats (n_obs, ...) as a batch of size n_obs
    # instead of unsqueezing dim 0, so add the batch dimension explicitly here.
    return {
        "observation.state": torch.from_numpy(np.stack(st_list, axis=0).astype(np.float32)).unsqueeze(0),
        "observation.images.scene": torch.stack([frames_img[i] for i in idxs], axis=0).unsqueeze(0),
    }


def predict_chunk(policy, pre, post, obs: dict[str, torch.Tensor], device: str, seed: int | None = None) -> np.ndarray:
    if seed is not None:
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))
    batch = pre(obs)
    for k, v in list(batch.items()):
        if isinstance(v, torch.Tensor):
            batch[k] = v.to(device)
    with torch.no_grad():
        raw_chunk = policy.predict_action_chunk(batch)
    out = post(raw_chunk)
    arr = out.detach().cpu().numpy() if isinstance(out, torch.Tensor) else np.asarray(out)
    # Remove batch dimension -> (H, A)
    if arr.ndim == 3:
        arr = arr[0]
    return arr.astype(np.float32)


def nearest_dict_vec(d: dict[int, np.ndarray], key: int) -> np.ndarray:
    if key in d:
        return d[key]
    best_k = min(d.keys(), key=lambda k: abs(k - key))
    return d[best_k]


def compute_divergence_onset(
    ds: LeRobotDataset,
    ep_ranges: dict[int, tuple[int, int]],
    ep_meta: dict[int, dict[str, Any]],
    train_eps: list[int],
    std_thresh: float = 1.0,
    min_rad_diff: float = 0.03,
    min_len: int = 5,
    max_dt: int = 120,
) -> dict[str, Any]:
    """Find first frame offset dt >= 0 relative to lift_start_rel (on TRAIN episodes only)
    where any dim of (observation.state[0:11] - state[lift_start_rel]) satisfies
    |mu_h - mu_n| > std_thresh * pooled_std AND |mu_h - mu_n| >= min_rad_diff
    for at least min_len consecutive frames.

    Subtracting state[lift_start_rel] isolates post-liftoff trajectory divergence from
    the static grasp-pose offset already present at grasp onset (raw state exceeds
    1 pooled std at dt = 0 on both folds due to j4/j6/hand_logical_5).
    """
    state_names = ds.features["observation.state"]["names"][:11]
    hf = ds.hf_dataset
    buckets: dict[int, dict[int, list[np.ndarray]]] = {0: defaultdict(list), 1: defaultdict(list)}
    for ep in train_eps:
        f0, f1 = ep_ranges[ep]
        lbl = int(ep_meta[ep]["label"])
        lift = int(ep_meta[ep]["lift_start_rel"])
        st = np.asarray(hf["observation.state"][f0:f1], dtype=np.float32)[:, :11]
        s0 = st[lift]
        for fi in range(lift, min(f1 - f0, lift + max_dt)):
            buckets[lbl][fi - lift].append(st[fi] - s0)

    hits: list[tuple[bool, list[str], float, float]] = []
    for dt in range(max_dt):
        if len(buckets[0][dt]) < 3 or len(buckets[1][dt]) < 3:
            hits.append((False, [], 0.0, 0.0))
            continue
        a = np.vstack(buckets[1][dt])
        b = np.vstack(buckets[0][dt])
        va = np.var(a, axis=0, ddof=1)
        vb = np.var(b, axis=0, ddof=1)
        sp = np.sqrt(((len(a) - 1) * va + (len(b) - 1) * vb) / (len(a) + len(b) - 2))
        diff = np.abs(a.mean(axis=0) - b.mean(axis=0))
        d = np.divide(diff, np.maximum(sp, 1e-8))
        mask = (d > std_thresh) & (diff >= min_rad_diff)
        triggered = [state_names[j] for j in range(11) if mask[j]]
        tj = int(np.argmax(d))
        hits.append((bool(np.any(mask)), triggered, float(d[tj]), float(diff[tj])))

    run = 0
    onset = -1
    for dt, (flag, _, _, _) in enumerate(hits):
        run = run + 1 if flag else 0
        if run >= min_len:
            onset = dt - min_len + 1
            break
    if onset < 0:
        onset = 47
        trig_joints: list[str] = []
        d_at = 0.0
        rad_at = 0.0
    else:
        trig_joints = hits[onset][1]
        d_at = hits[onset][2]
        rad_at = hits[onset][3]

    return {
        "divergence_onset_rel_liftoff": int(onset),
        "divergence_onset_joints": trig_joints,
        "max_d_at_onset": d_at,
        "max_rad_diff_at_onset": rad_at,
        "method": (
            f"Train-only state[t]-state[lift_start_rel] on dims 0..10: "
            f"|mu_heavy - mu_normal| > {std_thresh} * pooled_std AND >= {min_rad_diff} rad "
            f"for >= {min_len} consecutive frames (dt >= 0 relative to lift_start_rel). "
            f"Note: raw state[0:11] already exceeds 1 pooled std at dt = 0 due to static grasp-pose offset."
        ),
        "std_thresh": float(std_thresh),
        "min_rad_diff": float(min_rad_diff),
        "min_len": int(min_len),
    }


def plot_decision_curve(
    curves: list[tuple[str, dict[int, float], str]],
    out_path: Path,
    title: str,
    divergence_onset: int | None = None,
) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    if divergence_onset is not None and divergence_onset > 0:
        ax.axvspan(0, divergence_onset, color="#fff2b2", alpha=0.55, zorder=0, label="Tactile-only window")
    for label, curve_map, color in curves:
        xs = sorted(curve_map.keys())
        ys = [curve_map[x] for x in xs]
        ax.plot(xs, ys, linewidth=2.0, color=color, label=label)
    ax.axvline(0, color="k", linestyle="--", linewidth=1.1, label="Liftoff (t = 0)")
    if divergence_onset is not None:
        ax.axvline(divergence_onset, color="#9467bd", linestyle="-.", linewidth=1.5, label=f"Divergence onset (+{divergence_onset} fr)")
    ax.axhline(0.5, color="gray", linestyle=":", linewidth=1.0, label="Chance (50%)")
    ax.set_xlabel("Frame relative to lift_start_rel")
    ax.set_ylabel("Fraction of correct decisions")
    ax.set_ylim(-0.02, 1.05)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.2, loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def write_markdown_report(res: dict[str, Any], out_path: Path) -> None:
    lines = [
        f"# Offline Evaluation: `{res['run_name']}`",
        "",
        f"- **Policy:** `{res['policy_type']}` · **Tactile:** `{res['tactile']}` · **Fold:** `{res['fold']}`",
        f"- **Checkpoint:** `{res['checkpoint']}`",
        f"- **Horizon / n_obs_steps:** `{res['action_horizon']}` / `{res['n_obs_steps']}`"
        + (f" (`dp_eval_horizon={res['dp_eval_horizon']}`)" if res.get("dp_eval_horizon") is not None else ""),
        f"- **Test episodes:** `{res['n_test_episodes']}` (stride `{res['eval_stride']}`)",
        f"- **Selected arm joints for projection:** `{res['projection_joint_indices']}`",
        "",
        "## Decision Metrics (strictly observations ≤ `branch_frame_rel`)",
        "",
        f"- **Divergence onset (train-only):** `+{res['divergence_onset_rel_liftoff']} fr` relative to `lift_start_rel` (triggered by `{res['divergence_onset']['divergence_onset_joints']}`)",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| **Accuracy at `divergence_onset - 1` (primary)** | **{res['accuracy_at_divergence_onset']:.4f}** ({res['correct_at_divergence_onset']}/{res['n_test_episodes']}) |",
        f"| Heavy / Normal accuracy at `divergence_onset - 1` | {res['heavy_accuracy_at_divergence_onset']:.4f} / {res['normal_accuracy_at_divergence_onset']:.4f} |",
        f"| Accuracy at `branch_frame_rel` (secondary) | {res['accuracy_at_branch']:.4f} ({res['correct_at_branch']}/{res['n_test_episodes']}) |",
        f"| Heavy / Normal accuracy at branch | {res['heavy_accuracy_at_branch']:.4f} / {res['normal_accuracy_at_branch']:.4f} |",
        f"| Decision time vs. liftoff (mean ± std, frames) | {res['decision_time_mean_fr']:.2f} ± {res['decision_time_std_fr']:.2f} (n={res['decision_time_count']}) |",
        f"| Decision time vs. liftoff (median, frames) | {res['decision_time_median_fr']:.1f} |",
        "",
        "## Action L1 Error by Phase (step 0 / chunk mean, rad)",
        "",
        "| Phase | Step-0 L1 | Chunk-Mean L1 | Count |",
        "|---|---:|---:|---:|",
    ]
    for ph, st in res["action_l1_by_phase"].items():
        lines.append(f"| `{ph}` | {st['step0_l1']:.4f} | {st['chunk_l1']:.4f} | {st['count']} |")

    if res.get("noise_floor_flip_rate_at_divergence_onset") is not None:
        lines.extend([
            f"| Noise-floor flip rate at `divergence_onset - 1` (same input, diff seed) | {res['noise_floor_flip_rate_at_divergence_onset']:.4f} |",
            f"| Noise-floor flip rate at `branch_frame_rel` (same input, diff seed) | {res['noise_floor_flip_rate_at_branch']:.4f} |",
        ])

    if res.get("swap_test_at_divergence_onset"):
        lines.extend([
            "",
            "## Tactile Perturbation / Swap Tests (at `divergence_onset - 1`)",
            "",
            "| Perturbation | Flip Rate | Flip-to-Opposite Rate | Tested |",
            "|---|---:|---:|---:|",
        ])
        for k, sv in res["swap_test_at_divergence_onset"].items():
            fto = f"{sv['flip_to_opposite_rate']:.4f}" if sv.get("flip_to_opposite_rate") is not None else "n/a"
            lines.append(f"| `{k}` | {sv['flip_rate']:.4f} | {fto} | {sv['n']} |")

    if res.get("swap_test"):
        lines.extend([
            "",
            "## Tactile Perturbation / Swap Tests (at `branch_frame_rel`)",
            "",
            "| Perturbation | Flip Rate | Flip-to-Opposite Rate | Tested |",
            "|---|---:|---:|---:|",
        ])
        for k, sv in res["swap_test"].items():
            fto = f"{sv['flip_to_opposite_rate']:.4f}" if sv.get("flip_to_opposite_rate") is not None else "n/a"
            lines.append(f"| `{k}` | {sv['flip_rate']:.4f} | {fto} | {sv['n']} |")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def resolve_episodes_csv(path: Path, repo_id: str = "Mario12355/dexh13_box_weight_tactile") -> Path:
    if path.exists():
        return path
    from huggingface_hub import hf_hub_download
    print(f"Local episodes CSV not found at {path}; downloading extras/episodes.csv from {repo_id}...")
    return Path(hf_hub_download(repo_id=repo_id, filename="extras/episodes.csv", repo_type="dataset"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline evaluation for ImiTac LeRobot checkpoints.")
    parser.add_argument("--config", type=Path, required=True, help="Run config JSON (configs/*.json)")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to pretrained_model directory")
    parser.add_argument("--episodes-csv", type=Path, default=Path("data/episodes.csv"))
    parser.add_argument("--splits-json", type=Path, default=Path("splits.json"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--local-data", action="store_true", help="Load dataset from local_path instead of HF Hub")
    parser.add_argument("--eval-stride", type=int, default=1, help="Evaluate every N-th frame for speed (1 = every frame)")
    parser.add_argument("--max-episodes", type=int, default=None, help="Limit test episodes (for smoke tests only)")
    parser.add_argument("--compare-json", type=Path, default=None, help="Optional paired eval_results.json (T vs N) to overlay in plot")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    ep_csv = resolve_episodes_csv(args.episodes_csv, repo_id=cfg["dataset"]["repo_id"])
    splits = json.loads(args.splits_json.read_text(encoding="utf-8"))
    fold_name = cfg["fold"]
    train_eps: list[int] = splits["folds"][fold_name]["train_episodes"]
    test_eps: list[int] = splits["folds"][fold_name]["test_episodes"]
    if args.max_episodes is not None:
        # Take balanced subset across classes when truncating for smoke tests
        with open(ep_csv, encoding="utf-8") as f:
            tmp_meta = {int(r["episode_index"]): int(r["label"]) for r in csv.DictReader(f)}
        h_te = [e for e in test_eps if tmp_meta[e] == 1]
        n_te = [e for e in test_eps if tmp_meta[e] == 0]
        half = max(1, args.max_episodes // 2)
        test_eps = sorted(h_te[:half] + n_te[:args.max_episodes - half])

    with open(ep_csv, encoding="utf-8") as f:
        ep_meta = {int(r["episode_index"]): r for r in csv.DictReader(f)}

    ds_kwargs: dict[str, Any] = {
        "repo_id": cfg["dataset"]["repo_id"],
        "video_backend": cfg["dataset"].get("video_backend", "pyav"),
    }
    if args.local_data:
        ds_kwargs["root"] = str(Path(cfg["dataset"]["local_path"]).resolve())
    else:
        ds_kwargs["revision"] = cfg["dataset"].get("revision", "v3.0")

    print(f"Loading dataset {ds_kwargs['repo_id']} (local={args.local_data})...")
    ds = LeRobotDataset(**ds_kwargs)
    ep_ranges = build_ep_index_map(ds)
    state_dim = ds.features["observation.state"]["shape"][0]
    is_cond = state_dim == 12
    is_tactile = state_dim > 12

    print(f"Loading policy checkpoint {args.checkpoint} on {args.device}...")
    policy, pre, post, ptype, dp_eval_horizon = load_policy_and_processors(args.checkpoint, args.device)
    n_obs_steps = int(policy.config.n_obs_steps)
    action_horizon = int(dp_eval_horizon if dp_eval_horizon is not None else getattr(policy.config, "chunk_size", None) or getattr(policy.config, "horizon"))

    print("Computing train-only class means & divergence_onset...")
    mu_act_h, mu_act_n, joint_idx, mu_tac_h, mu_tac_n = compute_train_class_means(
        ds, ep_ranges, ep_meta, train_eps, state_dim
    )
    div_info = compute_divergence_onset(ds, ep_ranges, ep_meta, train_eps)
    div_onset = int(div_info["divergence_onset_rel_liftoff"])
    print(f"  Projection arm joints (train-only diff >= 0.05 rad): {joint_idx}")
    print(f"  divergence_onset (train-only): +{div_onset} fr rel. to lift_start_rel (joints={div_info['divergence_onset_joints']})")

    # Pre-cache tabular states/actions for opposite-class liftoff-aligned swap test
    hf = ds.hf_dataset
    ep_states_tab: dict[int, np.ndarray] = {}
    ep_actions_tab: dict[int, np.ndarray] = {}
    for ep in test_eps:
        f0, f1 = ep_ranges[ep]
        ep_states_tab[ep] = np.asarray(hf["observation.state"][f0:f1], dtype=np.float32)
        ep_actions_tab[ep] = np.asarray(hf["action"][f0:f1], dtype=np.float32)

    rng = np.random.default_rng(args.seed)
    opp_partner: dict[int, int] = {}
    if is_tactile:
        h_pool = [e for e in test_eps if int(ep_meta[e]["label"]) == 1]
        n_pool = [e for e in test_eps if int(ep_meta[e]["label"]) == 0]
        for e in test_eps:
            pool = n_pool if int(ep_meta[e]["label"]) == 1 else h_pool
            if pool:
                opp_partner[e] = int(rng.choice(pool))

    # Evaluators
    correct_by_rel_lift: dict[int, list[int]] = defaultdict(list)
    ep_results: list[dict[str, Any]] = []
    phase_l1_step0: dict[str, list[float]] = defaultdict(list)
    phase_l1_chunk: dict[str, list[float]] = defaultdict(list)
    swap_counts: dict[str, dict[str, int]] = {
        "swap_other_class": {"n": 0, "flips": 0, "flips_to_opp": 0},
        "zero_tactile": {"n": 0, "flips": 0},
        "class_mean_other": {"n": 0, "flips": 0, "flips_to_opp": 0},
    }
    swap_counts_div: dict[str, dict[str, int]] = {
        "swap_other_class": {"n": 0, "flips": 0, "flips_to_opp": 0},
        "zero_tactile": {"n": 0, "flips": 0},
        "class_mean_other": {"n": 0, "flips": 0, "flips_to_opp": 0},
    }
    cond_counts_div: dict[str, dict[str, int]] = {
        "flip_cond": {"n": 0, "flips": 0, "flips_to_opp": 0},
        "cond_0.5": {"n": 0, "flips": 0},
        "cond_oracle": {"n": 0, "flips": 0, "correct": 0},
    }
    cond_counts_br: dict[str, dict[str, int]] = {
        "flip_cond": {"n": 0, "flips": 0, "flips_to_opp": 0},
        "cond_0.5": {"n": 0, "flips": 0},
        "cond_oracle": {"n": 0, "flips": 0, "correct": 0},
    }
    noise_floor_div = {"n": 0, "flips": 0}
    noise_floor_br = {"n": 0, "flips": 0}

    for ep in test_eps:
        f0, f1 = ep_ranges[ep]
        n_fr = f1 - f0
        m = ep_meta[ep]
        lbl = int(m["label"])
        g0 = int(m["grasp_start_rel"])
        lift = int(m["lift_start_rel"])
        br = int(m["branch_frame_rel"])

        # Decode images lazily only up to branch_frame_rel + needed post-branch sample frames
        frames_state = [ep_states_tab[ep][i] for i in range(n_fr)]
        frames_img: dict[int, torch.Tensor] = {}

        def get_img(fi: int) -> torch.Tensor:
            if fi not in frames_img:
                frames_img[fi] = ds[f0 + fi]["observation.images.scene"]
            return frames_img[fi]

        # Last frame strictly before divergence_onset (clamped inside [g0, br])
        div_fr = int(np.clip(lift + div_onset - 1, g0, br))
        # Build eval frame indices from grasp_start_rel up to branch_frame_rel (ALWAYS include g0, lift, div_fr, br!)
        eval_frames = sorted(set(list(range(g0, br + 1, args.eval_stride)) + [g0, lift, div_fr, br]))
        eval_frames = [t for t in eval_frames if 0 <= t <= br]

        # Evaluate decision predictions strictly up to branch_frame_rel
        preds_at_t: dict[int, int] = {}
        scores_at_t: dict[int, float] = {}
        for t in eval_frames:
            idxs = [max(0, t - (n_obs_steps - 1 - k)) for k in range(n_obs_steps)]
            for i_needed in idxs:
                get_img(i_needed)
            obs = build_obs_dict(frames_state, frames_img, t, n_obs_steps)
            step_seed = args.seed + int(ep) * 1000 + int(t) if ptype == "diffusion" else None
            chunk = predict_chunk(policy, pre, post, obs, args.device, seed=step_seed)
            sc = score_action_chunk(chunk, t, g0, mu_act_h, mu_act_n, joint_idx)
            pred = 1 if sc > 0.0 else 0
            preds_at_t[t] = pred
            scores_at_t[t] = sc
            correct_by_rel_lift[t - lift].append(int(pred == lbl))

            # Action L1 per phase (step 0 and valid chunk mean)
            gt_0 = ep_actions_tab[ep][t]
            l1_0 = float(np.mean(np.abs(chunk[0] - gt_0)))
            k_max = min(chunk.shape[0], n_fr - t)
            l1_c = float(np.mean(np.abs(chunk[:k_max] - ep_actions_tab[ep][t:t + k_max])))
            if t < g0:
                ph = "approach"
            elif t < lift:
                ph = "grasp_to_lift"
            else:
                ph = "lift_to_branch"
            phase_l1_step0[ph].append(l1_0)
            phase_l1_chunk[ph].append(l1_c)

        # Sample a few post-branch frames for post_branch Action L1 (NOT used in decision metrics!)
        post_frames = list(range(br + 1, n_fr, max(args.eval_stride, 15)))
        for t in post_frames:
            idxs = [max(0, t - (n_obs_steps - 1 - k)) for k in range(n_obs_steps)]
            for i_needed in idxs:
                get_img(i_needed)
            obs = build_obs_dict(frames_state, frames_img, t, n_obs_steps)
            step_seed = args.seed + int(ep) * 1000 + int(t) if ptype == "diffusion" else None
            chunk = predict_chunk(policy, pre, post, obs, args.device, seed=step_seed)
            l1_0 = float(np.mean(np.abs(chunk[0] - ep_actions_tab[ep][t])))
            k_max = min(chunk.shape[0], n_fr - t)
            l1_c = float(np.mean(np.abs(chunk[:k_max] - ep_actions_tab[ep][t:t + k_max])))
            phase_l1_step0["post_branch"].append(l1_0)
            phase_l1_chunk["post_branch"].append(l1_c)

        # Also sample 2 approach frames for approach L1 (NOT used in decision metrics!)
        for t in range(0, g0, max(args.eval_stride, 20)):
            idxs = [max(0, t - (n_obs_steps - 1 - k)) for k in range(n_obs_steps)]
            for i_needed in idxs:
                get_img(i_needed)
            obs = build_obs_dict(frames_state, frames_img, t, n_obs_steps)
            step_seed = args.seed + int(ep) * 1000 + int(t) if ptype == "diffusion" else None
            chunk = predict_chunk(policy, pre, post, obs, args.device, seed=step_seed)
            l1_0 = float(np.mean(np.abs(chunk[0] - ep_actions_tab[ep][t])))
            k_max = min(chunk.shape[0], n_fr - t)
            l1_c = float(np.mean(np.abs(chunk[:k_max] - ep_actions_tab[ep][t:t + k_max])))
            phase_l1_step0["approach"].append(l1_0)
            phase_l1_chunk["approach"].append(l1_c)

        # Decision time relative to lift_start_rel (earliest frame that stays correct until br)
        pred_br = preds_at_t[br]
        pred_div = preds_at_t[div_fr]
        dec_time: int | None = None
        if pred_br == lbl:
            sorted_ts = sorted(eval_frames)
            t_star = br
            for t in reversed(sorted_ts):
                if preds_at_t[t] == lbl:
                    t_star = t
                else:
                    break
            dec_time = int(t_star - lift)

        # Noise-floor check for Diffusion Policy (same unperturbed input, different seed)
        if ptype == "diffusion":
            for eval_t, base_pred, nf_map in [(div_fr, pred_div, noise_floor_div), (br, pred_br, noise_floor_br)]:
                obs_nf = build_obs_dict(frames_state, frames_img, eval_t, n_obs_steps)
                alt_seed = args.seed + int(ep) * 1000 + int(eval_t) + 99999
                sc_nf = score_action_chunk(predict_chunk(policy, pre, post, obs_nf, args.device, seed=alt_seed), eval_t, g0, mu_act_h, mu_act_n, joint_idx)
                pred_nf = 1 if sc_nf > 0.0 else 0
                nf_map["n"] += 1
                nf_map["flips"] += int(pred_nf != base_pred)

        # Tactile swap / perturbation tests at BOTH div_fr and branch_frame_rel (T models only)
        # Uses identical seed as original prediction and perturbs tactile dims across ALL n_obs_steps frames.
        if is_tactile:
            for eval_t, base_pred, sc_map in [(div_fr, pred_div, swap_counts_div), (br, pred_br, swap_counts)]:
                step_seed = args.seed + int(ep) * 1000 + int(eval_t) if ptype == "diffusion" else None
                hist_idxs = sorted(set(max(0, eval_t - (n_obs_steps - 1 - k)) for k in range(n_obs_steps)))
                # 1) swap_other_class aligned to liftoff (all n_obs_steps frames)
                if ep in opp_partner:
                    p_ep = opp_partner[ep]
                    p_lift = int(ep_meta[p_ep]["lift_start_rel"])
                    ov_sw: dict[int, np.ndarray] = {}
                    for hi in hist_idxs:
                        p_idx = int(np.clip(p_lift + (hi - lift), 0, ep_states_tab[p_ep].shape[0] - 1))
                        sv = frames_state[hi].copy()
                        sv[11:] = ep_states_tab[p_ep][p_idx, 11:]
                        ov_sw[hi] = sv
                    obs_sw = build_obs_dict(frames_state, frames_img, eval_t, n_obs_steps, override_states=ov_sw)
                    sc_sw = score_action_chunk(predict_chunk(policy, pre, post, obs_sw, args.device, seed=step_seed), eval_t, g0, mu_act_h, mu_act_n, joint_idx)
                    pred_sw = 1 if sc_sw > 0.0 else 0
                    sc_map["swap_other_class"]["n"] += 1
                    sc_map["swap_other_class"]["flips"] += int(pred_sw != base_pred)
                    sc_map["swap_other_class"]["flips_to_opp"] += int(pred_sw == (1 - lbl))
                # 2) zero_tactile (all n_obs_steps frames)
                ov_z: dict[int, np.ndarray] = {}
                for hi in hist_idxs:
                    zv = frames_state[hi].copy()
                    zv[11:] = 0.0
                    ov_z[hi] = zv
                obs_z = build_obs_dict(frames_state, frames_img, eval_t, n_obs_steps, override_states=ov_z)
                sc_z = score_action_chunk(predict_chunk(policy, pre, post, obs_z, args.device, seed=step_seed), eval_t, g0, mu_act_h, mu_act_n, joint_idx)
                pred_z = 1 if sc_z > 0.0 else 0
                sc_map["zero_tactile"]["n"] += 1
                sc_map["zero_tactile"]["flips"] += int(pred_z != base_pred)
                # 3) class_mean_other (train-only, all n_obs_steps frames)
                opp_tac_map = mu_tac_n if lbl == 1 else mu_tac_h
                ov_cm: dict[int, np.ndarray] = {}
                for hi in hist_idxs:
                    cv = frames_state[hi].copy()
                    cv[11:] = nearest_dict_vec(opp_tac_map, hi - lift)
                    ov_cm[hi] = cv
                obs_cm = build_obs_dict(frames_state, frames_img, eval_t, n_obs_steps, override_states=ov_cm)
                sc_cm = score_action_chunk(predict_chunk(policy, pre, post, obs_cm, args.device, seed=step_seed), eval_t, g0, mu_act_h, mu_act_n, joint_idx)
                pred_cm = 1 if sc_cm > 0.0 else 0
                sc_map["class_mean_other"]["n"] += 1
                sc_map["class_mean_other"]["flips"] += int(pred_cm != base_pred)
                sc_map["class_mean_other"]["flips_to_opp"] += int(pred_cm == (1 - lbl))

        # Conditioning perturbation tests for state_dim == 12 (p_heavy at dim 11)
        if is_cond:
            for eval_t, base_pred, c_map in [(div_fr, pred_div, cond_counts_div), (br, pred_br, cond_counts_br)]:
                step_seed = args.seed + int(ep) * 1000 + int(eval_t) if ptype == "diffusion" else None
                hist_idxs = sorted(set(max(0, eval_t - (n_obs_steps - 1 - k)) for k in range(n_obs_steps)))
                for cname, fn in [
                    ("flip_cond", lambda p: 1.0 - p),
                    ("cond_0.5", lambda p: 0.5),
                    ("cond_oracle", lambda p, ll=lbl: float(ll)),
                ]:
                    ov: dict[int, np.ndarray] = {}
                    for hi in hist_idxs:
                        sv = frames_state[hi].copy()
                        sv[11] = float(fn(sv[11]))
                        ov[hi] = sv
                    obs_c = build_obs_dict(frames_state, frames_img, eval_t, n_obs_steps, override_states=ov)
                    sc_c = score_action_chunk(predict_chunk(policy, pre, post, obs_c, args.device, seed=step_seed), eval_t, g0, mu_act_h, mu_act_n, joint_idx)
                    pred_c = 1 if sc_c > 0.0 else 0
                    c_map[cname]["n"] += 1
                    c_map[cname]["flips"] += int(pred_c != base_pred)
                    if cname == "flip_cond":
                        c_map[cname]["flips_to_opp"] += int(pred_c == (1 - lbl))
                    if cname == "cond_oracle":
                        c_map[cname]["correct"] += int(pred_c == lbl)

        ep_results.append({
            "episode_index": int(ep),
            "episode_uid": m["episode_uid"],
            "session_id": m["session_id"],
            "label": lbl,
            "div_frame_rel": div_fr,
            "pred_at_div_onset": int(pred_div),
            "score_at_div_onset": float(scores_at_t[div_fr]),
            "correct_at_div_onset": int(pred_div == lbl),
            "pred_at_branch": int(pred_br),
            "score_at_branch": float(scores_at_t[br]),
            "correct_at_branch": int(pred_br == lbl),
            "decision_time_rel_liftoff": dec_time,
        })
        print(f"  ep {ep:2d} ({m['episode_uid']}): label={lbl}, pred_div={pred_div} ({scores_at_t[div_fr]:+.3f}), pred_br={pred_br} ({scores_at_t[br]:+.3f}), dec_t={dec_time}")

    # Aggregate metrics
    n_te = len(ep_results)
    corr_div = sum(r["correct_at_div_onset"] for r in ep_results)
    corr_br = sum(r["correct_at_branch"] for r in ep_results)
    h_res = [r for r in ep_results if r["label"] == 1]
    n_res = [r for r in ep_results if r["label"] == 0]
    dec_times = [r["decision_time_rel_liftoff"] for r in ep_results if r["decision_time_rel_liftoff"] is not None]

    curve_map = {int(k): float(np.mean(v)) for k, v in sorted(correct_by_rel_lift.items())}
    l1_summary = {
        ph: {
            "step0_l1": float(np.mean(phase_l1_step0[ph])) if phase_l1_step0[ph] else 0.0,
            "chunk_l1": float(np.mean(phase_l1_chunk[ph])) if phase_l1_chunk[ph] else 0.0,
            "count": int(len(phase_l1_step0[ph])),
        }
        for ph in ("approach", "grasp_to_lift", "lift_to_branch", "post_branch")
    }

    def summarize_swap(smap: dict[str, dict[str, int]]) -> dict[str, Any]:
        out = {}
        for k, sc in smap.items():
            n = max(sc["n"], 1)
            entry = {"n": int(sc["n"]), "flip_rate": float(sc["flips"] / n)}
            if "flips_to_opp" in sc:
                entry["flip_to_opposite_rate"] = float(sc["flips_to_opp"] / n)
            out[k] = entry
        return out

    def summarize_cond(cmap: dict[str, dict[str, int]]) -> dict[str, Any]:
        out = {}
        for k, sc in cmap.items():
            n = max(sc["n"], 1)
            entry = {"n": int(sc["n"]), "flip_rate": float(sc["flips"] / n)}
            if "flips_to_opp" in sc:
                entry["flip_to_opposite_rate"] = float(sc["flips_to_opp"] / n)
            if "correct" in sc:
                entry["accuracy"] = float(sc["correct"] / n)
            out[k] = entry
        return out

    if is_cond:
        swap_summary_div = summarize_cond(cond_counts_div)
        swap_summary = summarize_cond(cond_counts_br)
    else:
        swap_summary = summarize_swap(swap_counts) if is_tactile else None
        swap_summary_div = summarize_swap(swap_counts_div) if is_tactile else None

    result = {
        "run_name": cfg["run_name"],
        "variant": cfg["variant"],
        "family": cfg["family"],
        "policy_type": ptype,
        "tactile": bool(is_tactile or is_cond),
        "conditioned": bool(is_cond),
        "fold": fold_name,
        "owner": cfg.get("owner"),
        "checkpoint": str(args.checkpoint),
        "n_obs_steps": n_obs_steps,
        "action_horizon": action_horizon,
        "dp_eval_horizon": dp_eval_horizon,
        "eval_stride": args.eval_stride,
        "n_test_episodes": n_te,
        "scoring_mode": "relative_displacement",
        "projection_joint_indices": joint_idx,
        "divergence_onset_rel_liftoff": div_onset,
        "divergence_onset": div_info,
        "accuracy_at_divergence_onset": float(corr_div / max(n_te, 1)),
        "correct_at_divergence_onset": int(corr_div),
        "heavy_accuracy_at_divergence_onset": float(np.mean([r["correct_at_div_onset"] for r in h_res])) if h_res else 0.0,
        "normal_accuracy_at_divergence_onset": float(np.mean([r["correct_at_div_onset"] for r in n_res])) if n_res else 0.0,
        "accuracy_at_branch": float(corr_br / max(n_te, 1)),
        "correct_at_branch": int(corr_br),
        "heavy_accuracy_at_branch": float(np.mean([r["correct_at_branch"] for r in h_res])) if h_res else 0.0,
        "normal_accuracy_at_branch": float(np.mean([r["correct_at_branch"] for r in n_res])) if n_res else 0.0,
        "decision_time_mean_fr": float(np.mean(dec_times)) if dec_times else float("nan"),
        "decision_time_std_fr": float(np.std(dec_times)) if dec_times else float("nan"),
        "decision_time_median_fr": float(np.median(dec_times)) if dec_times else float("nan"),
        "decision_time_count": len(dec_times),
        "swap_test_at_divergence_onset": swap_summary_div,
        "swap_test": swap_summary,
        "noise_floor_flip_rate_at_divergence_onset": (float(noise_floor_div["flips"] / max(noise_floor_div["n"], 1)) if ptype == "diffusion" else None),
        "noise_floor_flip_rate_at_branch": (float(noise_floor_br["flips"] / max(noise_floor_br["n"], 1)) if ptype == "diffusion" else None),
        "noise_floor_flip_rate": (float(noise_floor_div["flips"] / max(noise_floor_div["n"], 1)) if ptype == "diffusion" else None),
        "action_l1_by_phase": l1_summary,
        "decision_curve_rel_liftoff": {str(k): v for k, v in curve_map.items()},
        "per_episode": ep_results,
    }

    (args.out_dir / "eval_results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    write_markdown_report(result, args.out_dir / "eval_results.md")

    # Plot decision accuracy vs. frames relative to liftoff (optionally overlaying paired T/N run)
    curves = [(f"{cfg['run_name']} (div={result['accuracy_at_divergence_onset']:.2f}, br={result['accuracy_at_branch']:.2f})", curve_map, "#d62728" if is_tactile else "#1f77b4")]
    if args.compare_json is not None and args.compare_json.exists():
        other = json.loads(args.compare_json.read_text(encoding="utf-8"))
        oc = {int(k): float(v) for k, v in other["decision_curve_rel_liftoff"].items()}
        od = other.get("accuracy_at_divergence_onset", other["accuracy_at_branch"])
        curves.append((f"{other['run_name']} (div={od:.2f}, br={other['accuracy_at_branch']:.2f})", oc, "#1f77b4" if is_tactile else "#d62728"))
    plot_decision_curve(
        curves,
        args.out_dir / "decision_accuracy_vs_liftoff.png",
        title=f"Decision Accuracy Relative to Liftoff ({cfg['family'].upper()}, {fold_name})",
        divergence_onset=div_onset,
    )
    print(f"\nSaved {args.out_dir / 'eval_results.json'}, eval_results.md, decision_accuracy_vs_liftoff.png")
    print(f"Summary: acc@div_onset={result['accuracy_at_divergence_onset']:.3f} ({corr_div}/{n_te}), acc@branch={result['accuracy_at_branch']:.3f} ({corr_br}/{n_te}), dec_t_mean={result['decision_time_mean_fr']:.2f} fr")


if __name__ == "__main__":
    main()
