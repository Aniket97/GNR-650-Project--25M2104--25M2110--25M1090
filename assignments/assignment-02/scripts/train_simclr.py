"""SimCLR training on the unlabelled cache (resumable). Same monitoring as train_ssl.py."""
import argparse, os, sys, time, json, math
import numpy as np, torch, yaml
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.models.resnet import build_backbone
from src.ssl.simclr import SimCLRNet, nt_xent
from src.ssl.dino import cosine
from src.aug import ssl_view, to_float
from src.knn import extract, knn_loo_acc

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--resume", action="store_true"); ap.add_argument("--max_minutes", type=float, default=1e9)
a = ap.parse_args()
cfg = yaml.safe_load(open(a.config)); os.makedirs(a.out, exist_ok=True)
dev = "cuda"; torch.backends.cudnn.benchmark = True; torch.manual_seed(cfg.get("seed", 0))
xu = torch.from_numpy(np.load(os.path.join(cfg["cache"], "unlab_x.npy"))).to(dev)
xl = torch.from_numpy(np.load(os.path.join(cfg["cache"], "lab_x.npy")))
yl = torch.from_numpy(np.load(os.path.join(cfg["cache"], "lab_y.npy"))).to(dev)
N, bs, E = len(xu), cfg["batch_size"], cfg["epochs"]
ipe = N // bs; total = E * ipe
net = SimCLRNet(build_backbone(cfg["backbone"])).to(dev).to(memory_format=torch.channels_last)
opt = torch.optim.SGD(net.parameters(), lr=cfg["lr"], momentum=0.9, weight_decay=cfg["wd"], nesterov=True)
cj = tuple(cfg.get("cj", [0.8, 0.8, 0.8, 0.2]))
start = 0; ck = os.path.join(a.out, "last.pt")
if a.resume and os.path.exists(ck):
    s = torch.load(ck, map_location=dev); net.load_state_dict(s["net"]); opt.load_state_dict(s["opt"]); start = s["epoch"] + 1
t0 = time.time(); log = open(os.path.join(a.out, "log.jsonl"), "a")
for ep in range(start, E):
    net.train(); perm = torch.randperm(N, device=dev); tot = 0.0; te = time.time()
    for i in range(ipe):
        it = ep * ipe + i
        lr = cosine(cfg["lr"], 1e-5, it, total, cfg["warmup_epochs"] * ipe)
        for g in opt.param_groups: g["lr"] = lr
        x = to_float(xu[perm[i * bs:(i + 1) * bs]])
        with torch.no_grad():
            v = [ssl_view(x, cfg["size"], tuple(cfg["scale"]), 0.5, 0.0, cj).contiguous(memory_format=torch.channels_last) for _ in range(2)]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = net(torch.cat(v))
        loss = nt_xent(z[:bs], z[bs:], cfg["temp"])
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        tot += loss.item() if i % 10 == 0 else 0.0
    rec = {"epoch": ep, "loss": tot / math.ceil(ipe / 10), "ep_sec": time.time() - te}
    if (ep + 1) % cfg["eval_every"] == 0 or ep == E - 1:
        net.eval(); f = extract(net.backbone, xl, size=cfg["size"]); rec["knn_teacher"] = knn_loo_acc(f, yl)
    print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
    if (ep + 1) % cfg["save_every"] == 0 or ep == E - 1 or (time.time() - t0) / 60 > a.max_minutes:
        torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "epoch": ep}, ck + ".tmp"); os.replace(ck + ".tmp", ck)
        torch.save({"backbone": net.backbone.state_dict(), "cfg": cfg, "epoch": ep}, os.path.join(a.out, "encoder_teacher.pt"))
    if (time.time() - t0) / 60 > a.max_minutes: break
