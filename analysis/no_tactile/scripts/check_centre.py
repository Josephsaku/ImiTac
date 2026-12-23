"""Extra analysis for the border-covered runs: does the visible image centre still act as a session label?

Test episodes keep their own robot state (or image) and receive the image (or state) of recordings from the two
TRAINING sessions, 5 per test episode. If the answer follows the donor session, the shortcut is still there.

Usage (from the repository root): python analysis/no_tactile/scripts/check_centre.py border <foldA|foldB>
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
for e in meta:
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

r = np.random.default_rng(0); res = {}
print(f"== {run}")
for what in ("visible image centre", "robot state"):
    for s, v in splits["sessions"].items():
        if v["episode_indices"][0] not in tr: continue
        for l, c in ((1, "heavy"), (0, "normal")):
            jobs = [(e, st[e], im[int(p)]) if what[0] == "v" else (e, st[int(p)], im[e]) for e in te if int(meta[e]["label"]) == l
                    for p in r.choice(v["episode_indices"], 5, replace=False)]
            x = scores(jobs); res[f"{what}|{s}|{c}"] = [float((x > 0).mean()), float(x.mean())]
            print(f"{what:21s} from training session {s:15s} into {c:6s} test episodes: says heavy {(x > 0).mean():4.0%} ({x.mean():+.2f})")
json.dump(res, open(f"analysis/no_tactile/data/check_centre_{mode}_{fold}.json", "w"), indent=1)
