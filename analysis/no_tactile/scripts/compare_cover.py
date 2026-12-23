"""Compare act_N (full image) with the covered-image runs on the same test episodes. Run from the repository root."""
import json
from math import comb
from pathlib import Path
X = Path("analysis/no_tactile/results")
V = {"full image": lambda f: Path(f"results/act_N_rtx3070/{f}"), "border covered": lambda f: X / f"act_N_{f}_cover_border", "no image": lambda f: X / f"act_N_{f}_cover_all"}
D = {}
for v, p in V.items():
    for f in ("foldA", "foldB"):
        q = p(f) / "eval_results.json"
        if q.exists(): D[v, f] = {r["episode_index"]: r for r in json.load(open(q))["per_episode"]}
ok = lambda r, k: int(r[k]) == int(r["label"])
out = {}
print(f"{'':16s}{'fold':7s}{'heavy':>8s}{'normal':>8s}{'total':>8s}{'at branch':>11s}{'final decision before lift':>28s}")
for v in V:
    tot = [0, 0, 0]
    for f in ("foldA", "foldB"):
        if (v, f) not in D: print(f"{v:16s}{f:7s} not finished"); continue
        r = list(D[v, f].values()); h = [x for x in r if x["label"]]; n = [x for x in r if not x["label"]]
        a, b, c = (sum(ok(x, "pred_at_div_onset") for x in s) for s in (h, n, r)); br = sum(ok(x, "pred_at_branch") for x in r)
        dk = [k for k in r[0] if "dec" in k and "frame" in k or k.startswith("decision_time")]
        dt = [x[dk[0]] for x in r if x[dk[0]] is not None] if dk else []
        print(f"{v:16s}{f:7s}{a:5d}/{len(h)}{b:5d}/{len(n)}{c:5d}/{len(r)}{br:8d}/{len(r)}{sum(t < 0 for t in dt):18d} of {len(dt)}")
        tot = [tot[0] + c, tot[1] + len(r), tot[2] + br]; out[f"{v}|{f}"] = [a, len(h), b, len(n), br]
    if tot[1] == 78: print(f"{v:16s}both   {'':16s}{tot[0]:5d}/78 = {tot[0]/78:.0%}   at branch {tot[2]}/78 = {tot[2]/78:.0%}")
print("\nSame episodes, compared with full image (exact McNemar test; treats episodes as independent, but there are only 4 sessions):")
for v in ("border covered", "no image"):
    fs = [f for f in ("foldA", "foldB") if (v, f) in D]
    if not fs: continue
    g = l = 0
    for f in fs:
        for e, r in D[v, f].items():
            x, y = ok(D["full image", f][e], "pred_at_div_onset"), ok(r, "pred_at_div_onset"); g += y and not x; l += x and not y
    m = g + l; p = min(1, 2 * sum(comb(m, i) for i in range(min(g, l) + 1)) / 2**m) if m else 1
    print(f"  {v:15s} {'+'.join(fs)}: newly correct {g}, newly wrong {l}, p = {p:.3f}"); out[f"{v}|mcnemar"] = [g, l, p]
json.dump(out, open("analysis/no_tactile/data/compare_cover.json", "w"), indent=1)
