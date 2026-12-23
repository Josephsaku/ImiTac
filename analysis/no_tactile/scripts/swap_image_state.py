"""Extra analysis (does not change the benchmark): what does act_N base its choice on?
At the benchmark's decision frame, combine the arm/hand state of one recording with the
camera image of another one and look at the decision score (>0 heavy, <0 normal).
Run from the repository root."""
import csv, json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, "scripts")
import eval_offline as ev
from PIL import Image, ImageDraw

out = Path("analysis/no_tactile/data"); out.mkdir(parents=True, exist_ok=True)
splits = json.load(open("splits.json"))
meta = {int(r["episode_index"]): r for r in csv.DictReader(open("processed/episodes.csv", encoding="utf-8"))}
sess = {k: v["episode_indices"] for k, v in splits["sessions"].items()}
names = list(sess)
ds = ev.LeRobotDataset(repo_id="Mario12355/dexh13_box_weight_notactile", video_backend="pyav",
                       root=str(Path("processed/box_notactile").resolve()))
rng_ep = ev.build_ep_index_map(ds)
res = {}
for fold in ("foldA", "foldB"):
    ck = Path(f"outputs/train/act_N_{fold}/checkpoints/last/pretrained_model")
    policy, pre, post, _, _ = ev.load_policy_and_processors(ck, "cuda")
    train = splits["folds"][fold]["train_episodes"]
    mh, mn, ji, _, _ = ev.compute_train_class_means(ds, rng_ep, meta, train, 11)
    onset = ev.compute_divergence_onset(ds, rng_ep, meta, train)["divergence_onset_rel_liftoff"]
    fr, st, im = {}, {}, {}
    for e, m in meta.items():
        g, l, b = (int(m[k]) for k in ("grasp_start_rel", "lift_start_rel", "branch_frame_rel"))
        fr[e] = int(np.clip(l + onset - 1, g, b))
        it = ds[rng_ep[e][0] + fr[e]]
        st[e] = it["observation.state"].numpy(); im[e] = it["observation.images.scene"]
    def score(es, ei):
        c = ev.predict_chunk(policy, pre, post, {"observation.state": torch.from_numpy(st[es].astype(np.float32)),
                             "observation.images.scene": im[ei].clone()}, "cuda")
        return ev.score_action_chunk(c, fr[es], int(meta[es]["grasp_start_rel"]), mh, mn, ji)
    # sanity check: own image + own state must reproduce the official evaluation
    own = {e: score(e, e) for e in meta}
    off = {r["episode_index"]: r["score_at_div_onset"] for r in json.load(open(f"results/act_N_rtx3070/{fold}/eval_results.json"))["per_episode"]}
    print(f"\n== {fold} train={splits['folds'][fold]['train_sessions']}  max diff to official: {max(abs(own[e]-off[e]) for e in off):.5f}")
    for s in names:
        v = np.array([own[e] for e in sess[s]])
        print(f"  own   {s:15s} says heavy {np.mean(v>0):4.0%}  mean {v.mean():+.2f}")
    r = np.random.default_rng(0); M = {}
    print("  rows = state from, columns = image from; share 'heavy' (mean score)\n" + " "*17 + "".join(f"{n:>18s}" for n in names))
    for a in names:
        row = []
        for b in names:
            v = np.array([score(e, int(i)) for e in sess[a] for i in r.choice([x for x in sess[b] if x != e], 5, replace=False)])
            M[f"{a}|{b}"] = [float(np.mean(v > 0)), float(v.mean())]; row.append(f"{np.mean(v>0):6.0%} ({v.mean():+.2f})")
        print(f"  {a:15s}" + "".join(f"{x:>18s}" for x in row))
    res[fold] = {"own": {s: [own[e] for e in sess[s]] for s in names}, "swap_share_heavy_and_mean": M}
    # mean image differences between sessions
    mi = {s: torch.stack([im[e] for e in sess[s]]).mean(0) for s in names}
    print("  mean abs image difference x255:", {f"{a}-{b}": round(float((mi[a]-mi[b]).abs().mean()*255), 1) for i, a in enumerate(names) for b in names[i+1:]})
    if fold == "foldA":
        W, H = 320, 180; sheet = Image.new("RGB", (W*4, (H+16)*4), "white"); d = ImageDraw.Draw(sheet)
        for i, s in enumerate(names):
            for j, e in enumerate(sess[s][::5][:4]):
                sheet.paste(Image.fromarray((im[e].permute(1,2,0).numpy()*255).astype("uint8")), (j*W, i*(H+16)+16)); d.text((j*W+4, i*(H+16)+2), meta[e]["episode_uid"], fill="black")
        sheet.save(out / "sessions_at_decision_frame.png")
json.dump(res, open(out / "swap_image_state.json", "w"), indent=1)
