"""Feasibility check, no policy training: would training on three sessions instead of two help?
A linear classifier (as in probe_regions.py) is trained on three sessions and tested on the fourth. Each session has
one class, so 'correct' for a session = share of its episodes given the right class; the mean of the four is
balanced accuracy. Compared with the two official folds (two training sessions). Run from the repository root."""
import csv, json, sys
from pathlib import Path
import numpy as np, torch, torchvision
sys.path.insert(0, "scripts")
import eval_offline as ev
splits = json.load(open("splits.json")); sess = {k: v["episode_indices"] for k, v in splits["sessions"].items()}
meta = {int(r["episode_index"]): r for r in csv.DictReader(open("processed/episodes.csv", encoding="utf-8"))}
ds = ev.LeRobotDataset(repo_id="Mario12355/dexh13_box_weight_notactile", video_backend="pyav", root=str(Path("processed/box_notactile").resolve()))
R = ev.build_ep_index_map(ds); E, X, S = [], [], []
for e, m in meta.items():
    g, l = int(m["grasp_start_rel"]), int(m["lift_start_rel"])
    for t in np.linspace(g, l + 15, 4).astype(int):
        it = ds[R[e][0] + int(t)]; E.append(e); X.append(it["observation.images.scene"]); S.append(it["observation.state"][:11])
E = np.array(E); X = torch.stack(X); S = torch.stack(S); y = np.array([int(meta[e]["label"]) for e in E]); H, W = X.shape[-2:]
vis = torch.zeros(H, W); vis[int(H*.22):, int(W*.10):int(W*.90)] = 1
N = (X - torch.tensor([.485,.456,.406])[:,None,None]) / torch.tensor([.229,.224,.225])[:,None,None]
net = torchvision.models.resnet18(weights="IMAGENET1K_V1"); net.fc = torch.nn.Identity(); net = net.eval().cuda()
with torch.no_grad(): F = {k: torch.cat([net(b.float().cuda()).cpu() for b in v.split(32)]) for k, v in {"full image": N, "border covered": N*vis}.items()}
F["joint angles"] = S; F["joint angles minus grasp pose"] = torch.stack([S[i] - S[np.where(E == E[i])[0][0]] for i in range(len(E))])
def fit(A, t, B):
    mu, sd = A.mean(0), A.std(0) + 1e-6; A, B = ((A-mu)/sd).double(), ((B-mu)/sd).double(); t = torch.tensor(t).double()
    w = torch.zeros(A.shape[1], dtype=torch.double, requires_grad=True); b = torch.zeros(1, dtype=torch.double, requires_grad=True)
    o = torch.optim.LBFGS([w, b], max_iter=200, line_search_fn="strong_wolfe")
    def c(): o.zero_grad(); L = torch.nn.functional.binary_cross_entropy_with_logits(A@w+b, t, pos_weight=(1-t).sum()/t.sum()) + .005*(w@w); L.backward(); return L
    o.step(c); return (B@w+b).detach().numpy()
def right(f, tr, te):
    s = fit(f[np.isin(E, tr)], y[np.isin(E, tr)], f[np.isin(E, te)]); ep = E[np.isin(E, te)]
    return {k: np.mean([(s[ep == e].mean() > 0) == bool(int(meta[e]["label"])) for e in v]) for k, v in sess.items() if v[0] in te}
out = {}; print(f"{'input':32s}{'':10s}" + "".join(f"{k:>17s}" for k in sess) + "    mean")
for n, f in F.items():
    two = {}; [two.update(right(f, v["train_episodes"], [e for e in meta if e not in v["train_episodes"]])) for v in splits["folds"].values()]
    three = {}; [three.update(right(f, [e for e in meta if e not in v], v)) for v in sess.values()]
    out[n] = {"two": two, "three": three}
    for lab, r in (("2 train", two), ("3 train", three)): print(f"{n:32s}{lab:10s}" + "".join(f"{r[k]:>17.0%}" for k in sess) + f"{np.mean(list(r.values())):8.0%}")
json.dump(out, open("analysis/no_tactile/data/probe_leave_one_out.json", "w"), indent=1, default=float)
