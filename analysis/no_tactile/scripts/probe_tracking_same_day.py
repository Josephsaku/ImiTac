"""Second, fairer check of the tracking-error idea: only the three sessions of 19 Dec (same delay, 8 frames).
residual(t) = action[t-8] - state[t], minus its mean before the lift (-20..-10). A heavier box should pull the arm
down more AFTER the lift, so 'heavy' should differ from BOTH normal sessions by clearly more than the two normal
sessions differ from each other. d = difference of means / pooled spread between episodes. Reads data only."""
import csv, json
from pathlib import Path
import numpy as np, pyarrow.parquet as pq
splits = json.load(open("splits.json"))
meta = {int(r["episode_index"]): r for r in csv.DictReader(open("processed/episodes.csv", encoding="utf-8"))}
D = {}
for f in sorted(Path("processed/box_notactile/data").rglob("*.parquet")):
    t = pq.read_table(f, columns=["episode_index", "frame_index", "observation.state", "action"]).to_pydict()
    for e, i, s, a in zip(*t.values()): D.setdefault(e, {})[i] = (s[:7], a[:7])
ses = {k: v["episode_indices"] for k, v in splits["sessions"].items() if "dec19" in k}
def res(e, d=8):
    S, A = (np.degrees(np.array([D[e][i][k] for i in sorted(D[e])])) for k in (0, 1)); r = np.full_like(S, np.nan); r[d:] = A[:-d] - S[d:]; return r
Rz = {e: res(e) for E in ses.values() for e in E}; L = {e: int(meta[e]["lift_start_rel"]) for e in Rz}
w = lambda e, a, b: np.nanmean(Rz[e][max(0, L[e] + a):L[e] + b], 0)
def d(x, y): return (x.mean(0) - y.mean(0)) / np.sqrt((x.var(0, ddof=1) + y.var(0, ddof=1)) / 2)
np.set_printoptions(precision=2, suppress=True, linewidth=150)
for n, (a, b) in {"CONTROL before lift (-10..0)": (-10, 0), "after lift (+5..+15)": (5, 15), "after lift (+15..+28)": (15, 28)}.items():
    X = {s: np.stack([w(e, a, b) - w(e, -20, -10) for e in E]) for s, E in ses.items()}; h, na, nb = X["heavy_dec19"], X["normal_dec19_a"], X["normal_dec19_b"]
    print(n + "   (joints 1-7)"); [print(f"   {s:15s} mean deg", x.mean(0)) for s, x in X.items()]
    print("   d heavy  vs normal_a ", d(h, na)); print("   d heavy  vs normal_b ", d(h, nb)); print("   d normal_a vs normal_b", d(na, nb))
