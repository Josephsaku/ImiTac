"""Data check: how many frames does the measured arm position lag behind the commanded one, per session?
For each episode: the delay d (frames, 30 FPS) that minimises the error between action[t-d] and state[t],
arm joints 1-7, from lift start -10 to +60 frames. Also the remaining error at that delay. Reads data only."""
import csv, json
from pathlib import Path
import numpy as np, pyarrow.parquet as pq
splits = json.load(open("splits.json"))
meta = {int(r["episode_index"]): r for r in csv.DictReader(open("processed/episodes.csv", encoding="utf-8"))}
D = {}
for f in sorted(Path("processed/box_notactile/data").rglob("*.parquet")):
    t = pq.read_table(f, columns=["episode_index", "frame_index", "observation.state", "action"]).to_pydict()
    for e, i, s, a in zip(*t.values()): D.setdefault(e, {})[i] = (s[:7], a[:7])
out = {}
for s, v in splits["sessions"].items():
    best, err, rest = [], [], []
    for e in v["episode_indices"]:
        S, A = (np.degrees(np.array([D[e][i][k] for i in sorted(D[e])])) for k in (0, 1)); l = int(meta[e]["lift_start_rel"])
        t = np.arange(max(l - 10, 25), min(l + 60, len(S))); c = [np.abs(A[t - d] - S[t] - np.median(A[t - d] - S[t], 0)).mean() for d in range(26)]
        best.append(int(np.argmin(c))); err.append(min(c)); rest.append(c[0])
    out[s] = best; print(f"{s:15s} delay median {np.median(best):4.1f} frames (min {min(best)}, max {max(best)}) = {np.median(best) / 30:.2f} s; error at delay 0 {np.mean(rest):.2f} deg, at best delay {np.mean(err):.2f} deg")
json.dump(out, open("analysis/no_tactile/data/check_delay.json", "w"))
