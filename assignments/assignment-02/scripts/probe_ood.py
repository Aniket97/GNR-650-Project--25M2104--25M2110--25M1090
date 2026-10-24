"""Experiments on frozen SSL features: noisy-label probe CV, extra-noise robustness, unknown-class simulation,
and (--final) building checkpoints/final.pt. Run via sbatch (needs GPU for feature extraction)."""
import argparse, os, sys, json, itertools
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.models.resnet import build_backbone
from src.knn import extract, knn_loo_acc
from src.probe import *
from src import ood

ap = argparse.ArgumentParser()
ap.add_argument("--encoder", nargs="+", required=True, help="one or more encoder checkpoints (features are concatenated)")
ap.add_argument("--cache", default="cache")
ap.add_argument("--out", required=True)
ap.add_argument("--size", type=int, default=128)
ap.add_argument("--loss", default="gce")
ap.add_argument("--clean", default="soft")
ap.add_argument("--wd", type=float, default=1e-2)
ap.add_argument("--sweep", action="store_true")
ap.add_argument("--final", action="store_true")
ap.add_argument("--bundle_out", default="checkpoints/final.pt")
ap.add_argument("--method", default=None, help="force OOD method for --final")
ap.add_argument("--prior_unknown", type=float, default=0.5, help="assumed fraction of unknown test samples")
ap.add_argument("--q", type=float, default=None, help="force threshold quantile for --final")
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs(a.out, exist_ok=True)
C = 50

encs, fl, cache_sizes = [], [], set()
for path in a.encoder:
    ck = torch.load(path, map_location="cpu", weights_only=False); cfg = ck["cfg"]
    bb = build_backbone(cfg["backbone"]); bb.load_state_dict(ck["backbone"]); bb.to(dev).eval()
    cdir = cfg.get("cache", a.cache); size = cfg.get("size", cfg.get("global_size", a.size))
    xl = torch.from_numpy(np.load(os.path.join(cdir, "lab_x.npy"))); cache_sizes.add(xl.shape[1])
    y = torch.from_numpy(np.load(os.path.join(cdir, "lab_y.npy"))).to(dev)
    fl.append(F.normalize(extract(bb, xl, size=size, flip=True), dim=1))
    encs.append({"name": cfg["backbone"], "state": {k_: v.cpu() for k_, v in bb.state_dict().items()}, "size": size})
    print("encoder", path, cfg["backbone"], "size", size, "cache", cdir, flush=True)
assert len(cache_sizes) == 1, f"all encoders must share one cache resolution, got {cache_sizes}"
cache_size = cache_sizes.pop()
fn = F.normalize(torch.cat(fl, 1), dim=1); f = fn
res = {"knn_loo_acc": knn_loo_acc(f, y)}
print("feature dim", f.shape, "kNN LOO acc (noisy labels)", res["knn_loo_acc"], flush=True)


def folds(yy, k=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    idx = [torch.nonzero(yy.cpu() == c).squeeze(1) for c in range(C) if (yy.cpu() == c).any()]
    fold = torch.zeros(len(yy), dtype=torch.long)
    for ii in idx:
        ii = ii[torch.randperm(len(ii), generator=g)]
        fold[ii] = torch.arange(len(ii)) % k
    return fold.to(yy.device)


def train_probe(fn_tr, y_tr, loss, clean, wd, n_cls=C):
    mu, sd = standardize_stats(fn_tr)
    w, _ = clean_weights(fn_tr, y_tr, n_cls, mode=clean)
    if clean == "hard" and w.sum() < 5:
        w = torch.ones_like(w)
    W, b = fit_linear((fn_tr - mu) / sd, y_tr, n_cls, loss=loss, wd=wd, sample_w=w)
    return W, b, mu, sd


def cv_acc(fn_, y_obs, y_ref, loss, clean, wd, k=5):
    fo = folds(y_obs, k)
    correct = 0
    for i in range(k):
        tr, te = fo != i, fo == i
        W, b, mu, sd = train_probe(fn_[tr], y_obs[tr], loss, clean, wd)
        correct += (((fn_[te] - mu) / sd @ W.T + b).argmax(1) == y_ref[te]).sum().item()
    return correct / len(y_obs)


if a.sweep:
    tab = {}
    for loss, clean, wd in itertools.product(["ce", "gce", "sce"], ["none", "soft", "hard"], [1e-3, 1e-2, 1e-1]):
        acc = cv_acc(fn, y, y, loss, clean, wd)
        tab[f"{loss}|{clean}|{wd}"] = acc
        print(f"{loss:4s} {clean:5s} wd={wd:<6} CV acc (noisy-label val) {acc:.4f}", flush=True)
    res["probe_sweep"] = tab
    # robustness to EXTRA synthetic noise on the training labels (validation uses the given labels as reference)
    rob = {}
    g = torch.Generator().manual_seed(1)
    for rate in [0.0, 0.2, 0.4]:
        yn = y.clone()
        m = (torch.rand(len(y), generator=g) < rate).to(dev)
        yn[m] = torch.randint(0, C, (int(m.sum()),), generator=g).to(dev)
        rob[str(rate)] = {"ce_none": cv_acc(fn, yn, y, "ce", "none", 1e-2), "best": cv_acc(fn, yn, y, a.loss, a.clean, a.wd)}
        print("extra noise", rate, rob[str(rate)], flush=True)
    res["extra_noise"] = rob


def base_params(method, X, yy, n_cls):
    comps, p = method.split("+"), {}
    if "knn" in comps:
        p["bank"], p["k"] = X, 5
    if "maha" in comps:
        p["mu"], p["prec"] = ood.fit_maha(X, yy, n_cls)
    if "proto" in comps:
        p["mu_c"] = torch.stack([X[yy == c].mean(0) for c in range(n_cls)])
    return p


def oof_components(method, Xk, yk, n_cls, Xu=None, k=5):
    """5-fold out-of-fold raw component scores for known samples Xk (labels yk in 0..n_cls-1);
    unknown samples Xu get the mean over the fold models. Also returns per-sample correctness."""
    comps = method.split("+"); fo = folds(yk, k)
    S = {c: torch.zeros(len(Xk), device=dev) for c in comps}; U = {c: [] for c in comps}; cor = torch.zeros(len(Xk), device=dev)
    for i in range(k):
        tr, te = fo != i, fo == i
        W, b, mu, sd = train_probe(Xk[tr], yk[tr], a.loss, a.clean, a.wd, n_cls)
        pr = base_params(method, Xk[tr], yk[tr], n_cls)
        lg = ((Xk[te] - mu) / sd) @ W.T + b
        cor[te] = (lg.argmax(1) == yk[te]).float()
        for c in comps:
            S[c][te] = ood.score(c, Xk[te], lg, pr)
            if Xu is not None:
                U[c].append(ood.score(c, Xu, ((Xu - mu) / sd) @ W.T + b, pr))
    return S, ({c: torch.stack(v).mean(0) for c, v in U.items()} if Xu is not None else None), cor


def zstats(S):
    return {c: (S[c].mean().item(), S[c].std().item()) for c in S}


def combined(S, z, comps):
    return sum((S[c] - z[c][0]) / z[c][1] for c in comps) if len(comps) > 1 else S[comps[0]]


def ood_sim(method, n_groups=5, k=5, seed=0):
    """Hold out groups of C/n_groups classes as 'unknown'; returns per group (known OOF score, correct, unknown score)."""
    comps = method.split("+")
    gperm = torch.randperm(C, generator=torch.Generator().manual_seed(seed))
    out = []
    for gi in range(n_groups):
        unk_cls = gperm[gi::n_groups].to(dev)
        is_unk = torch.isin(y, unk_cls)
        kn_idx, un_idx = torch.nonzero(~is_unk).squeeze(1), torch.nonzero(is_unk).squeeze(1)
        kn_cls = torch.nonzero(~torch.isin(torch.arange(C, device=dev), unk_cls)).squeeze(1)
        remap = torch.full((C,), -1, device=dev, dtype=torch.long); remap[kn_cls] = torch.arange(len(kn_cls), device=dev)
        S, U, cor = oof_components(method, fn[kn_idx], remap[y[kn_idx]], len(kn_cls), fn[un_idx], k)
        z = zstats(S)
        out.append((combined(S, z, comps), cor, combined(U, z, comps)))
    return out


if a.sweep or a.final:
    qs = [0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    oodres = {}
    for method in ["msp", "maxlogit", "energy", "knn", "maha", "proto", "energy+proto", "msp+proto"]:
        sims = ood_sim(method)
        au = float(np.mean([auroc(sk, su) for sk, _, su in sims]))
        row = {"auroc": au, "acc51_by_q": {}, "known_acc_by_q": {}, "unk_rec_by_q": {}}
        for q in qs:
            accs, kas, urs = [], [], []
            for sk, cor, su in sims:
                tau = torch.quantile(sk, q)
                kn_acc = ((sk >= tau).float() * cor).mean().item()
                un_rec = (su < tau).float().mean().item()
                accs.append((1 - a.prior_unknown) * kn_acc + a.prior_unknown * un_rec)
                kas.append(kn_acc); urs.append(un_rec)
            row["acc51_by_q"][str(q)] = float(np.mean(accs))
            row["known_acc_by_q"][str(q)] = float(np.mean(kas)); row["unk_rec_by_q"][str(q)] = float(np.mean(urs))
        best_q = max(row["acc51_by_q"], key=row["acc51_by_q"].get)
        row["best_q"] = float(best_q)
        oodres[method] = row
        print(f"OOD {method:13s} AUROC {au:.3f}  best q={best_q} acc51(prior_unk={a.prior_unknown})={row['acc51_by_q'][best_q]:.3f}", flush=True)
    res["ood_sim"] = oodres

if a.final:
    method = a.method or max(oodres, key=lambda m: oodres[m]["auroc"])      # choose by AUROC (threshold-free)
    q = a.q if a.q is not None else oodres[method]["best_q"]
    comps = method.split("+")
    S, _, _ = oof_components(method, fn, y, C)                              # 5-fold OOF on all 50 classes
    z = zstats(S); sk = combined(S, z, comps)
    tau = torch.quantile(sk, q).item()
    W, b, mu, sd = train_probe(fn, y, a.loss, a.clean, a.wd)
    params = {k_: (v.cpu() if torch.is_tensor(v) else v) for k_, v in base_params(method, fn, y, C).items()}
    if len(comps) > 1:
        params["zmu"] = {c: z[c][0] for c in comps}; params["zsd"] = {c: z[c][1] for c in comps}
    bundle = {"encoders": encs, "cache_size": cache_size, "flip": True, "n_classes": C,
              "probe": {"W": W.cpu(), "b": b.cpu(), "mu": mu.cpu(), "sd": sd.cpu()},
              "ood": {"method": method, "tau": tau, "params": params}}
    os.makedirs(os.path.dirname(a.bundle_out) or ".", exist_ok=True)
    torch.save(bundle, a.bundle_out)
    res["oof_scores"] = sk.cpu().tolist(); res["oof_method"] = method
    res["final"] = {"method": method, "q": q, "tau": tau, "loss": a.loss, "clean": a.clean, "wd": a.wd, "encoder": a.encoder, "cache_size": cache_size}
    print("saved", a.bundle_out, res["final"], flush=True)

json.dump(res, open(os.path.join(a.out, "results.json"), "w"), indent=1)
