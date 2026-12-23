"""Extra analysis (does not change the benchmark): does a model decide from the image background?

At the benchmark's decision frame (last frame before divergence onset), keep the robot state and the image
centre (arms, hands, box, carton) of one recording and replace ONLY the image border (top 22 %, left and
right 10 %) by the border of a recording from another session. Score > 0 means "heavy", < 0 "normal".
Works for ACT (1 observation frame) and Diffusion Policy (2 frames: the border of both frames is replaced
by the border of the partner's frames at the same offsets).

Diffusion Policy samples random noise, so its scores vary from call to call. --samples N averages N
predictions per input, and torch is seeded for repeatability.

Usage (from the repository root): python analysis/no_tactile/scripts/swap_background.py act_N foldA [--samples 1]
"""
import argparse, csv, json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, "scripts")
import eval_offline as ev
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("variant"); ap.add_argument("fold")
ap.add_argument("--samples", type=int, default=1)
ap.add_argument("--partners", type=int, default=5)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
run = f"{a.variant}_{a.fold}"
torch.manual_seed(a.seed)
splits = json.load(open("splits.json")); out = Path("analysis/no_tactile/data"); out.mkdir(parents=True, exist_ok=True)
meta = {int(r["episode_index"]): r for r in csv.DictReader(open("processed/episodes.csv", encoding="utf-8"))}
sess = {k: v["episode_indices"] for k, v in splits["sessions"].items()}; names = list(sess)
ds = ev.LeRobotDataset(repo_id="Mario12355/dexh13_box_weight_notactile", video_backend="pyav",
                       root=str(Path("processed/box_notactile").resolve()))
R = ev.build_ep_index_map(ds)
policy, pre, post, _, _ = ev.load_policy_and_processors(Path(f"outputs/train/{run}/checkpoints/last/pretrained_model"), "cuda")
n_obs = int(policy.config.n_obs_steps)
train = splits["folds"][a.fold]["train_episodes"]
mh, mn, ji, _, _ = ev.compute_train_class_means(ds, R, meta, train, 11)
onset = ev.compute_divergence_onset(ds, R, meta, train)["divergence_onset_rel_liftoff"]

# Frames exactly as eval_offline.py uses them: decision frame t and its n_obs history (clamped at 0)
fr, st, im = {}, {}, {}
for e, m in meta.items():
    g, l, b = (int(m[k]) for k in ("grasp_start_rel", "lift_start_rel", "branch_frame_rel"))
    t = int(np.clip(l + onset - 1, g, b)); fr[e] = t
    idxs = [max(0, t - (n_obs - 1 - k)) for k in range(n_obs)]
    items = [ds[R[e][0] + i] for i in idxs]
    st[e] = [it["observation.state"].numpy() for it in items]
    im[e] = [it["observation.images.scene"] for it in items]
H, W = im[0][0].shape[1:]
border = torch.ones(H, W, dtype=torch.bool); border[int(H * .22):, int(W * .10):int(W * .90)] = False

def score_many(jobs, bs=16):
    """jobs = [(episode, images)]; same calls as eval_offline.predict_chunk, but several inputs at once."""
    jobs = [x for x in jobs for _ in range(a.samples)]; vals = []
    for k in range(0, len(jobs), bs):
        part = jobs[k:k + bs]
        o = {"observation.state": torch.from_numpy(np.stack([np.stack(st[e]) for e, _ in part]).astype(np.float32)),
             "observation.images.scene": torch.stack([torch.stack(im_) for _, im_ in part])}
        if n_obs == 1:
            o = {key: x[:, 0] for key, x in o.items()}
        batch = {key: (x.to("cuda") if isinstance(x, torch.Tensor) else x) for key, x in pre(o).items()}
        with torch.no_grad():
            c = post(policy.predict_action_chunk(batch)).detach().cpu().numpy().astype(np.float32)
        assert c.shape[0] == len(part) and c.ndim == 3, c.shape
        vals += [ev.score_action_chunk(c[q], fr[e], int(meta[e]["grasp_start_rel"]), mh, mn, ji) for q, (e, _) in enumerate(part)]
    return np.array(vals, dtype=float).reshape(-1, a.samples).mean(1)

def mixed(e, p):  # centre of e, border of p
    return [torch.where(border, ip, ie) for ie, ip in zip(im[e], im[p])]

# Sanity check: unchanged inputs on the test episodes, compared with the official evaluation
off = {r["episode_index"]: r for r in json.load(open("results/{}_rtx3070/{}/eval_results.json".format(*run.rsplit("_", 1))))["per_episode"]}
own = dict(zip(meta, map(float, score_many([(e, im[e]) for e in meta]))))
agree = np.mean([(own[e] > 0) == bool(off[e]["pred_at_div_onset"]) for e in off])
print(f"== {run}  train={splits['folds'][a.fold]['train_sessions']}  n_obs={n_obs}  samples={a.samples}")
print(f"sanity: same decision as official eval on {agree:.0%} of test episodes, "
      f"max score diff {max(abs(own[e] - off[e]['score_at_div_onset']) for e in off):.3f}")
for s in names:
    v = np.array([own[e] for e in sess[s]])
    print(f"  unchanged {s:15s} says heavy {np.mean(v > 0):4.0%}  mean score {v.mean():+.2f}")

r = np.random.default_rng(0); res = {"own": {str(e): own[e] for e in own}, "swap": {}}
print("rows = state + image centre from, columns = border from; share 'heavy' (mean score)\n"
      + " " * 15 + "".join(f"{n:>17s}" for n in names))
for s1 in names:
    row = []
    for s2 in names:
        v = score_many([(e, mixed(e, int(p))) for e in sess[s1]
                        for p in r.choice([x for x in sess[s2] if x != e], a.partners, replace=False)])
        res["swap"][f"{s1}|{s2}"] = [float((v > 0).mean()), float(v.mean())]
        row.append(f"{(v > 0).mean():.0%} ({v.mean():+.2f})")
    print(f"{s1:15s}" + "".join(f"{x:>17s}" for x in row))
json.dump(res, open(out / f"swap_background_{run}.json", "w"), indent=1)
