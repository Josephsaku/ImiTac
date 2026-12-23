"""Feasibility check, no training: can the weight be seen WITHOUT touch in the arm's tracking error?
Idea (Lao et al., arXiv 2104.09858, encoder discrepancies): with a heavier load the measured joint position
stays further behind the commanded one. gap(t) = action[t] - observation.state[t], 7 arm joints.

For each input a linear classifier is trained on the two training sessions of a fold and tested on the two
unseen sessions (balanced accuracy). CONTROL: the same windows BEFORE the lift. There the box stands on the
table, so anything above 50 % is a posture or session hint, not weight. Run from the repository root (reads data only)."""
import csv, json
from pathlib import Path
import numpy as np, pyarrow.parquet as pq
splits = json.load(open("splits.json"))
meta = {int(r["episode_index"]): r for r in csv.DictReader(open("processed/episodes.csv", encoding="utf-8"))}
D = {}
for f in sorted(Path("processed/box_notactile/data").rglob("*.parquet")):
    t = pq.read_table(f, columns=["episode_index", "frame_index", "observation.state", "action"]).to_pydict()
    for e, i, s, a in zip(*t.values()): D.setdefault(e, {})[i] = (s, a)
S = {e: np.degrees(np.array([d[i][0][:7] for i in sorted(d)])) for e, d in D.items()}
A = {e: np.degrees(np.array([d[i][1][:7] for i in sorted(d)])) for e, d in D.items()}
G = {e: A[e] - S[e] for e in S}; V = {e: np.gradient(S[e], axis=0) * 30 for e in S}   # deg, deg/s
L = {e: int(meta[e]["lift_start_rel"]) for e in S}; y = {e: int(meta[e]["label"]) for e in S}
sess = {k: v["episode_indices"] for k, v in splits["sessions"].items()}
win = lambda X, e, a, b: X[e][max(0, L[e] + a):L[e] + b].mean(0)
W = {"before lift (-20..-10)": (-20, -10), "just before (-10..0)": (-10, 0), "0..+15": (0, 15), "+5..+15": (5, 15), "+15..+28": (15, 28)}
np.set_printoptions(precision=2, suppress=True, linewidth=160)
print("mean gap commanded - measured, degrees, joints 1-7")
for w, (a, b) in W.items():
    print(w); [print(f"   {s:15s}", np.mean([win(G, e, a, b) for e in E], 0), " speed", np.mean([win(V, e, a, b) for e in E], 0)) for s, E in sess.items()]
# gap explained by speed (delay) on all training frames, the remainder is load/friction
def fit(X, t, lam=1.0):
    mu, sd = X.mean(0), X.std(0) + 1e-9; Z = np.c_[(X - mu) / sd, np.ones(len(X))]; w = np.where(t == 1, .5 / t.mean(), .5 / (1 - t).mean())
    b = np.linalg.solve(Z.T @ (Z * w[:, None]) + lam * np.diag([1.] * X.shape[1] + [0.]), Z.T @ (w * (2 * t - 1))); return lambda Q: np.c_[(Q - mu) / sd, np.ones(len(Q))] @ b
out = {}
print(f"\n{'input':44s}{'window':26s}{'fold A unseen (H/N)':>24s}{'fold B unseen (H/N)':>24s}")
for name in ("gap", "gap change since before lift", "gap without speed part", "gap without speed, change since before lift", "speed", "posture", "posture change since lift start"):
    for w, (a, b) in W.items():
        if "change" in name and b <= -10: continue
        cells = []
        for f, v in splits["folds"].items():
            tr = v["train_episodes"]; te = [e for e in S if e not in tr]
            R = G
            if "speed" in name and "without" in name:
                fr = [(e, np.arange(L[e] - 30, L[e] + 28)) for e in tr]; fr = [(e, i[(i >= 0) & (i < len(S[e]))]) for e, i in fr]
                X = np.concatenate([np.c_[V[e][i], np.ones(len(i))] for e, i in fr]); Y = np.concatenate([G[e][i] for e, i in fr])
                B = np.linalg.lstsq(X, Y, rcond=None)[0]; R = {e: G[e] - np.c_[V[e], np.ones(len(V[e]))] @ B for e in S}
            if name == "speed": R = V
            if name.startswith("posture"): R = S
            F = lambda E: np.stack([win(R, e, a, b) - ((win(R, e, -20, -10) if "before" in name else S[e][L[e]]) if "change" in name else 0) for e in E])
            p = fit(F(tr), np.array([y[e] for e in tr]))(F(te)) > 0; t = np.array([y[e] for e in te])
            h, n = p[t == 1].mean(), 1 - p[t == 0].mean(); cells.append((h + n) / 2); out[f"{name}|{w}|{f}"] = [h, n]
            cells[-1] = f"{(h + n) / 2:.0%} ({h:.0%}/{n:.0%})"
        print(f"{name:44s}{w:26s}" + "".join(f"{c:>24s}" for c in cells))
json.dump(out, open("analysis/no_tactile/data/probe_tracking.json", "w"), indent=1, default=float)
