"""Extra analysis: which image regions give away the box type through session differences?
A simple linear classifier on ImageNet ResNet-18 features is trained to tell heavy from normal, using frames
between grasp and the decision frame (nobody can see the weight there). Two scores per fold:
 within  = 5-fold cross-validation on the two TRAINING sessions, held-out episodes (high = shortcut available)
 unseen  = trained on both training sessions, tested on the two test sessions (near 50 % = shortcut does not transfer)
Run from the repository root."""
import csv, json, sys
from pathlib import Path
import numpy as np, torch, torchvision
sys.path.insert(0, "scripts")
import eval_offline as ev
splits = json.load(open("splits.json"))
meta = {int(r["episode_index"]): r for r in csv.DictReader(open("processed/episodes.csv", encoding="utf-8"))}
ds = ev.LeRobotDataset(repo_id="Mario12355/dexh13_box_weight_notactile", video_backend="pyav", root=str(Path("processed/box_notactile").resolve()))
R = ev.build_ep_index_map(ds)
E, X, S = [], [], []
for e, m in meta.items():
    g, l = int(m["grasp_start_rel"]), int(m["lift_start_rel"])
    for t in np.linspace(g, l + 15, 4).astype(int):
        it = ds[R[e][0] + int(t)]; E.append(e); X.append(it["observation.images.scene"]); S.append(it["observation.state"][:11])
E = np.array(E); X = torch.stack(X); S = torch.stack(S); y = np.array([int(meta[e]["label"]) for e in E])
H, W = X.shape[-2:]
border = torch.ones(H, W, dtype=torch.bool); border[int(H*.22):, int(W*.10):int(W*.90)] = False
box = torch.zeros(H, W, dtype=torch.bool); box[int(H*.36):int(H*.80), int(W*.25):int(W*.68)] = True   # left hand + box
mean = torch.tensor([.485,.456,.406])[:,None,None]; std = torch.tensor([.229,.224,.225])[:,None,None]
def grey(x):  # grey + same brightness and contrast for every image
    g = x.mean(1, keepdim=True); g = (g - g.mean((2,3), keepdim=True)) / g.std((2,3), keepdim=True); return g.expand(-1,3,-1,-1)
N = (X - mean) / std
regions = {"full image": N, "border only": N*border, "middle only (border covered)": N*~border,
           "hand + box area only": N*box, "middle, grey, equal brightness": grey(X)*~border,
           "hand + box, grey, equal bright.": grey(X[..., int(H*.36):int(H*.80), int(W*.25):int(W*.68)])}
net = torchvision.models.resnet18(weights="IMAGENET1K_V1"); net.fc = torch.nn.Identity(); net = net.eval().cuda()
def feats(x):
    with torch.no_grad(): return torch.cat([net(b.float().cuda()).cpu() for b in x.split(32)])
def fit(F, y, Fte):  # L2 logistic regression
    mu, sd = F.mean(0), F.std(0) + 1e-6; A, B = ((F-mu)/sd).double(), ((Fte-mu)/sd).double(); t = torch.tensor(y).double()
    w = torch.zeros(A.shape[1], dtype=torch.double, requires_grad=True); b = torch.zeros(1, dtype=torch.double, requires_grad=True)
    pw = torch.tensor([(1-t).sum()/t.sum()])
    opt = torch.optim.LBFGS([w, b], max_iter=200, line_search_fn="strong_wolfe")
    def c():
        opt.zero_grad(); L = torch.nn.functional.binary_cross_entropy_with_logits(A@w+b, t, pos_weight=pw) + .5*(w@w)*0.01; L.backward(); return L
    opt.step(c); return (B@w+b).detach().numpy()
def bal(ep, s):  # one vote per episode, balanced accuracy
    v = {e: s[ep == e].mean() > 0 for e in np.unique(ep)}; h = [v[e] for e in v if int(meta[e]["label"])]; n = [not v[e] for e in v if not int(meta[e]["label"])]
    return (np.mean(h)+np.mean(n))/2, np.mean(h), np.mean(n)
out = {}
print(f"{'input':34s}" + "".join(f"{f+' within':>15s}{f+' unseen (heavy/normal)':>34s}" for f in ("foldA","foldB")))
for name, F in [*( (k, feats(v)) for k, v in regions.items()), ("robot state (11 joints)", S), ("state change since grasp", torch.stack([S[i]-S[np.where(E==E[i])[0][0]] for i in range(len(E))]))]:
    row = f"{name:34s}"; out[name] = {}
    for f in ("foldA","foldB"):
        tr = np.isin(E, splits["folds"][f]["train_episodes"]); te = ~tr; ids = np.unique(E[tr]); np.random.default_rng(0).shuffle(ids); s = np.zeros(len(E))
        for k in range(5):
            ho = np.isin(E, ids[k::5]); s[ho] = fit(F[tr & ~ho], y[tr & ~ho], F[ho])
        w = bal(E[tr], s[tr]); u = bal(E[te], fit(F[tr], y[tr], F[te])); out[name][f] = {"within": w, "unseen": u}
        row += f"{w[0]:15.0%}{u[0]:18.0%} ({u[1]:.0%}/{u[2]:.0%})".ljust(49)
    print(row)
json.dump(out, open("analysis/no_tactile/data/probe_regions.json", "w"), indent=1, default=float)
pv = torchvision.utils.make_grid([X[E==5][3], X[E==5][3]*~border, X[E==5][3]*box], nrow=3); torchvision.utils.save_image(pv, "analysis/no_tactile/figures/regions_example.png")
