"""Extra analysis for the covered-image runs: which input does the model decide from?

At the benchmark's decision frame, replace one part of the input by the same part from recordings of the
OTHER class (test sessions only) and count how often the model then says "heavy".
Parts: joint 4, joint 6, finger joint 5, these three together (the grasp-pose differences documented in
AGENTS.md), the whole robot state, and (border runs) the visible image centre.

Usage (from the repository root): python analysis/no_tactile/scripts/check_cover.py <all|border> <foldA|foldB>
"""
import csv, json, sys
from pathlib import Path
import numpy as np, torch
sys.path[:0] = ["scripts", str(Path(__file__).resolve().parent)]
import cover_image
mode, fold = sys.argv[1:3]
cover_image.install(mode)
import eval_offline as ev
X = Path("outputs/cover"); run = f"act_N_{fold}_cover_{mode}"
splits = json.load(open("splits.json"))
meta = {int(r["episode_index"]): r for r in csv.DictReader(open("processed/episodes.csv", encoding="utf-8"))}
ds = ev.LeRobotDataset(repo_id="Mario12355/dexh13_box_weight_notactile", video_backend="pyav",
                       root=str(Path("processed/box_notactile").resolve()))
R = ev.build_ep_index_map(ds)
policy, pre, post, _, _ = ev.load_policy_and_processors(X / f"train/{run}/checkpoints/last/pretrained_model", "cuda")
tr = splits["folds"][fold]["train_episodes"]; te = [e for e in meta if e not in tr]
mh, mn, ji, _, _ = ev.compute_train_class_means(ds, R, meta, tr, 11)
onset = ev.compute_divergence_onset(ds, R, meta, tr)["divergence_onset_rel_liftoff"]
names = ds.features["observation.state"]["names"][:11]; J = {n: i for i, n in enumerate(names)}
fr, st, im = {}, {}, {}
for e in te:
    m = meta[e]; g, l, b = (int(m[k]) for k in ("grasp_start_rel", "lift_start_rel", "branch_frame_rel"))
    fr[e] = int(np.clip(l + onset - 1, g, b)); it = ds[R[e][0] + fr[e]]
    st[e] = it["observation.state"].numpy()[:11].astype(np.float32); im[e] = it["observation.images.scene"]

def scores(jobs, bs=16):
    v = []
    for k in range(0, len(jobs), bs):
        p = jobs[k:k + bs]
        o = pre({"observation.state": torch.from_numpy(np.stack([s for _, s, _ in p])), "observation.images.scene": torch.stack([i for *_, i in p])})
        o = {a: (x.to("cuda") if isinstance(x, torch.Tensor) else x) for a, x in o.items()}
        with torch.no_grad(): c = post(policy.predict_action_chunk(o)).cpu().numpy()
        v += [ev.score_action_chunk(c[q], fr[e], int(meta[e]["grasp_start_rel"]), mh, mn, ji) for q, (e, *_) in enumerate(p)]
    return np.array(v)

lab = {e: int(meta[e]["label"]) for e in te}; H = [e for e in te if lab[e]]; N = [e for e in te if not lab[e]]
own = scores([(e, st[e], im[e]) for e in te])
off = {r["episode_index"]: r["score_at_div_onset"] for r in json.load(open(f"analysis/no_tactile/results/{run}/eval_results.json"))["per_episode"]}
print(f"== {run}: {len(H)} heavy + {len(N)} normal test episodes, max difference to official score {max(abs(a - off[e]) for a, e in zip(own, te)):.4f}")
j4, j6, f5 = J["left_arm_joint_4"], J["left_arm_joint_6"], J["left_hand_logical_5"]
parts = {"nothing": [], "arm joint 4": [j4], "arm joint 6": [j6], "finger joint 5": [f5], "these three": [j4, j6, f5], "whole robot state": list(range(11))}
if mode == "border": parts["visible image centre"] = "img"
res = {}
print(f"{'replaced by other class':26s}{'heavy boxes: says heavy':>26s}{'normal boxes: says heavy':>26s}")
for n, idx in parts.items():
    row = {}
    for c, own_, oth in (("heavy", H, N), ("normal", N, H)):
        jobs = []
        for e in own_:
            for p in oth:
                s = st[e].copy(); i = im[e]
                if idx == "img": i = im[p]
                else: s[idx] = st[p][idx]
                jobs.append((e, s, i))
        v = scores(jobs); row[c] = [float((v > 0).mean()), float(v.mean())]
    res[n] = row; print(f"{n:26s}" + "".join(f"{row[c][0]:>16.0%} ({row[c][1]:+.2f})" for c in ("heavy", "normal")))
json.dump(res, open(f"analysis/no_tactile/data/check_cover_{mode}_{fold}.json", "w"), indent=1)
