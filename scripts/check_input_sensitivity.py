#!/usr/bin/env python3
"""Check that a trained LeRobot v0.7.1 ACT/DP checkpoint responds to its inputs:
  (a) Different frames from the same episode yield different action chunks (fixed seed).
  (b) For tactile models (state_dim > 11), changing ONLY state[11:] (across all n_obs_steps)
      while keeping images and arm/hand state[0:11] identical changes the action chunk.
  (c) Reports whether DiffusionPolicy.predict_action_chunk uses the passed batch or its
      internal observation queues (inspects queue lengths and source logic).
"""

from __future__ import annotations

import argparse
import csv
import inspect
import json
import sys
from pathlib import Path

import numpy as np
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_offline as eo


def main() -> None:
    parser = argparse.ArgumentParser(description="Input sensitivity check for ACT / DP checkpoints.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--episodes-csv", type=Path, default=Path("data/episodes.csv"))
    parser.add_argument("--local-data", action="store_true")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    ep_csv = eo.resolve_episodes_csv(args.episodes_csv, repo_id=cfg["dataset"]["repo_id"])
    ep_meta = {int(r["episode_index"]): r for r in csv.DictReader(open(ep_csv, encoding="utf-8"))}

    ds_kwargs = {
        "repo_id": cfg["dataset"]["repo_id"],
        "video_backend": cfg["dataset"].get("video_backend", "pyav"),
    }
    if args.local_data:
        ds_kwargs["root"] = str(Path(cfg["dataset"]["local_path"]).resolve())
    else:
        ds_kwargs["revision"] = cfg["dataset"].get("revision", "v3.0")

    ds = LeRobotDataset(**ds_kwargs)
    ep_ranges = eo.build_ep_index_map(ds)
    policy, pre, post, ptype, dp_eval_h = eo.load_policy_and_processors(args.checkpoint, args.device)
    n_obs = int(policy.config.n_obs_steps)
    state_dim = ds.features["observation.state"]["shape"][0]
    is_tactile = state_dim > 11

    print(f"=== Input Sensitivity Check: {cfg['run_name']} ({ptype}, tactile={is_tactile}, n_obs_steps={n_obs}, dp_eval_horizon={dp_eval_h}) ===")

    # (c) Check queue vs. passed batch for DiffusionPolicy in lerobot 0.7.1
    if ptype == "diffusion":
        q_lens = {k: len(q) for k, q in policy._queues.items()}
        src = inspect.getsource(DiffusionPolicy.predict_action_chunk)
        uses_queues_only_if_populated = "queues_populated = any(len(q) > 0 for q in self._queues.values())" in src
        print(f"[c] DP internal queues before inference: {q_lens} | uses_queues_only_if_populated={uses_queues_only_if_populated}")
        print(f"    -> In offline eval (empty queues), DiffusionPolicy.predict_action_chunk uses the passed batch directly.")

    # Pick first test episode (heavy if available)
    te_eps = cfg["test_episodes"]
    ep = te_eps[0]
    f0, f1 = ep_ranges[ep]
    n_fr = f1 - f0
    m = ep_meta[ep]
    t_a = max(0, int(m["grasp_start_rel"]) - 5)
    t_b = min(n_fr - 1, int(m["branch_frame_rel"]))
    hf = ds.hf_dataset
    states_arr = np.asarray(hf["observation.state"][f0:f1], dtype=np.float32)
    frames_state = [states_arr[i] for i in range(n_fr)]
    frames_img: dict[int, torch.Tensor] = {}

    def load_window(t: int) -> None:
        for k in range(n_obs):
            idx = max(0, t - (n_obs - 1 - k))
            if idx not in frames_img:
                frames_img[idx] = ds[f0 + idx]["observation.images.scene"]

    load_window(t_a)
    load_window(t_b)

    # (a) Different frames, identical fixed seed
    obs_a = eo.build_obs_dict(frames_state, frames_img, t_a, n_obs)
    obs_b = eo.build_obs_dict(frames_state, frames_img, t_b, n_obs)
    ch_a = eo.predict_chunk(policy, pre, post, obs_a, args.device, seed=args.seed)
    ch_b = eo.predict_chunk(policy, pre, post, obs_b, args.device, seed=args.seed)
    diff_ab = np.abs(ch_a - ch_b)
    print(f"[a] Frame {t_a} vs frame {t_b} (ep {ep}, {m['episode_uid']}, fixed seed={args.seed}):")
    print(f"    chunk shape={ch_a.shape} | mean|Δ|={diff_ab.mean():.6f} rad | max|Δ|={diff_ab.max():.6f} rad | differs={bool(diff_ab.max() > 1e-6)}")

    # Determinism check: repeating same obs with same seed
    ch_b_repeat = eo.predict_chunk(policy, pre, post, obs_b, args.device, seed=args.seed)
    diff_rep = np.abs(ch_b - ch_b_repeat)
    print(f"[d] Determinism check (same obs, same seed={args.seed}): mean|Δ|={diff_rep.mean():.8f} | max|Δ|={diff_rep.max():.8f}")

    # Different seed check (noise sensitivity for DP)
    ch_b_seed2 = eo.predict_chunk(policy, pre, post, obs_b, args.device, seed=args.seed + 99999)
    diff_seed = np.abs(ch_b - ch_b_seed2)
    print(f"[n] Different seed check (same obs, seed+{99999}): mean|Δ|={diff_seed.mean():.6f} | max|Δ|={diff_seed.max():.6f}")

    # (b) Tactile-only perturbation across ALL n_obs_steps frames (keep images & state[0:11] identical)
    if is_tactile:
        # Perturbation 1: zero tactile
        zero_states = [s.copy() for s in frames_state]
        for k in range(n_obs):
            idx = max(0, t_b - (n_obs - 1 - k))
            zero_states[idx][11:] = 0.0
        obs_z = eo.build_obs_dict(zero_states, frames_img, t_b, n_obs)
        ch_z = eo.predict_chunk(policy, pre, post, obs_z, args.device, seed=args.seed)
        diff_z = np.abs(ch_b - ch_z)
        print(f"[b1] Zero tactile (all {n_obs} obs steps, same seed): mean|Δ|={diff_z.mean():.6f} rad | max|Δ|={diff_z.max():.6f} rad | differs={bool(diff_z.max() > 1e-6)}")

        # Perturbation 2: opposite-class tactile from another episode
        opp_label = 1 - int(m["label"])
        opp_ep = next(e for e in te_eps if int(ep_meta[e]["label"]) == opp_label)
        of0, of1 = ep_ranges[opp_ep]
        opp_states = np.asarray(hf["observation.state"][of0:of1], dtype=np.float32)
        opp_lift = int(ep_meta[opp_ep]["lift_start_rel"])
        my_lift = int(m["lift_start_rel"])
        sw_states = [s.copy() for s in frames_state]
        for k in range(n_obs):
            idx = max(0, t_b - (n_obs - 1 - k))
            o_idx = int(np.clip(opp_lift + (idx - my_lift), 0, opp_states.shape[0] - 1))
            sw_states[idx][11:] = opp_states[o_idx, 11:]
        obs_sw = eo.build_obs_dict(sw_states, frames_img, t_b, n_obs)
        ch_sw = eo.predict_chunk(policy, pre, post, obs_sw, args.device, seed=args.seed)
        diff_sw = np.abs(ch_b - ch_sw)
        print(f"[b2] Swap tactile with opp ep {opp_ep} (all {n_obs} obs steps, same seed): mean|Δ|={diff_sw.mean():.6f} rad | max|Δ|={diff_sw.max():.6f} rad | differs={bool(diff_sw.max() > 1e-6)}")

    if ptype == "diffusion":
        q_lens_after = {k: len(q) for k, q in policy._queues.items()}
        print(f"[c] DP internal queues after inference: {q_lens_after}")


if __name__ == "__main__":
    main()
