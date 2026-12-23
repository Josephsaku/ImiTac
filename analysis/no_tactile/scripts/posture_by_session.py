"""Extra analysis: do the joint angles BEFORE the lift already differ between heavy and normal recordings?
Nobody can know the weight before the box leaves the table, so any difference there is a hint from the way
the box was grasped or from the recording day, not from the weight. Run from the repository root (reads data only)."""
import csv, json
from pathlib import Path
import numpy as np, pyarrow.parquet as pq
splits = json.load(open("splits.json"))
meta = {int(r["episode_index"]): r for r in csv.DictReader(open("processed/episodes.csv", encoding="utf-8"))}
root = Path("processed/box_notactile"); info = json.load(open(root / "meta/info.json"))
names = info["features"]["observation.state"]["names"]; names = names if isinstance(names, list) else sum(names.values(), [])
S = {}
for f in sorted((root / "data").rglob("*.parquet")):
    t = pq.read_table(f, columns=["episode_index", "frame_index", "observation.state"]).to_pydict()
    for e, i, s in zip(t["episode_index"], t["frame_index"], t["observation.state"]): S.setdefault(e, {})[i] = s
S = {e: np.array([d[i] for i in sorted(d)]) for e, d in S.items()}
assert len(S) == 78
sess = {k: v["episode_indices"] for k, v in splits["sessions"].items()}
off = {"30 frames before lift": -30, "last frame before lift": -1, "15 frames after lift start": 15}
out = {}
for label, o in off.items():
    P = {s: np.stack([S[e][min(int(meta[e]["lift_start_rel"]) + o, len(S[e]) - 1)] for e in ep]) for s, ep in sess.items()}
    print(f"\n== {label}: mean (spread) per session, degrees"); print(" " * 24 + "".join(f"{s:>17s}" for s in P) + "   same direction in both pairs?")
    out[label] = {}
    for j, n in enumerate(names):
        m = {s: np.degrees(p[:, j].mean()) for s, p in P.items()}; d = {s: np.degrees(p[:, j].std(ddof=1)) for s, p in P.items()}
        out[label][n] = {s: [m[s], d[s]] for s in P}
        h = [m[s] for s in P if s.startswith("heavy")]; k = [m[s] for s in P if s.startswith("normal")]
        sep = "heavy higher" if min(h) > max(k) else "heavy lower" if max(h) < min(k) else "-"
        gap = max(min(h) - max(k), min(k) - max(h)) / np.mean(list(d.values()))
        print(f"{n:24s}" + "".join(f"{m[s]:9.1f} ({d[s]:4.1f}) " for s in P) + (f"   {sep}, gap {gap:.1f} x spread" if sep != "-" else "   no"))
    print("AUC heavy vs normal, unseen direction check (chosen on one fold's training sessions, tested on the other two):")
    for f, v in splits["folds"].items():
        tr = v["train_episodes"]; te = [e for e in S if e not in tr]
        g = lambda E: (np.stack([S[e][min(int(meta[e]["lift_start_rel"]) + o, len(S[e]) - 1)] for e in E]), np.array([int(meta[e]["label"]) for e in E]))
        (A, ya), (B, yb) = g(tr), g(te); auc = lambda x, y: np.mean([(a > b) + .5 * (a == b) for a in x[y == 1] for b in x[y == 0]])
        a1 = np.array([auc(A[:, j], ya) for j in range(A.shape[1])]); a2 = np.array([auc(B[:, j], yb) for j in range(B.shape[1])])
        print(f"  {f}: " + ", ".join(f"{names[j]} train {a1[j]:.2f} -> test {a2[j]:.2f}" for j in np.argsort(-abs(a1 - .5))[:5]))
json.dump(out, open("analysis/no_tactile/data/posture_by_session.json", "w"), indent=1)
