"""Self-supervised DINO training on the unlabelled cache. Resumable. Run through sbatch."""
import argparse, os, sys, time, json, copy
import numpy as np, torch, yaml
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.models.resnet import build_backbone
from src.ssl.dino import DINONet, DINOLoss, cosine
from src.aug import ssl_view, to_float
from src.knn import extract, knn_loo_acc

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--resume", action="store_true")
ap.add_argument("--max_minutes", type=float, default=1e9, help="stop gracefully (after saving) when exceeded")
a = ap.parse_args()
cfg = yaml.safe_load(open(a.config))
os.makedirs(a.out, exist_ok=True)
dev = "cuda"
torch.backends.cudnn.benchmark = True
torch.manual_seed(cfg.get("seed", 0))

xu = torch.from_numpy(np.load(os.path.join(cfg["cache"], "unlab_x.npy"))).to(dev)   # uint8 on GPU
xl = torch.from_numpy(np.load(os.path.join(cfg["cache"], "lab_x.npy")))
yl = torch.from_numpy(np.load(os.path.join(cfg["cache"], "lab_y.npy"))).to(dev)
N = len(xu)

student = DINONet(build_backbone(cfg["backbone"]), cfg["out_dim"]).to(dev).to(memory_format=torch.channels_last)
teacher = copy.deepcopy(student)
for p in teacher.parameters():
    p.requires_grad = False
n_local = cfg["n_local"]
crit = DINOLoss(cfg["out_dim"], 2 + n_local, cfg["t_temp_warm"], cfg["t_temp"], cfg["t_temp_warm_epochs"]).to(dev)

reg, noreg = [], []
for n, p in student.named_parameters():
    (noreg if (p.ndim <= 1 or n.endswith("last")) else reg).append(p)
opt = torch.optim.AdamW([{"params": reg}, {"params": noreg, "weight_decay": 0.0}], lr=cfg["lr"])

bs, E = cfg["batch_size"], cfg["epochs"]
ipe = N // bs
total_it = E * ipe
lr_base = cfg["lr"] * bs / 256
start_ep = 0
ck = os.path.join(a.out, "last.pt")
if a.resume and os.path.exists(ck):
    s = torch.load(ck, map_location=dev)
    student.load_state_dict(s["student"]); teacher.load_state_dict(s["teacher"]); opt.load_state_dict(s["opt"])
    crit.load_state_dict(s["crit"]); start_ep = s["epoch"] + 1
    print("resumed from epoch", start_ep, flush=True)

t0 = time.time()
log = open(os.path.join(a.out, "log.jsonl"), "a")
for ep in range(start_ep, E):
    student.train(); teacher.train()
    perm = torch.randperm(N, device=dev)
    tot, te = 0.0, time.time()
    for i in range(ipe):
        it = ep * ipe + i
        lr = cosine(lr_base, cfg["min_lr"], it, total_it, cfg["warmup_epochs"] * ipe)
        wd = cosine(cfg["wd"], cfg["wd_end"], it, total_it)
        for gi, g in enumerate(opt.param_groups):
            g["lr"] = lr
            if gi == 0:
                g["weight_decay"] = wd
        mom = cosine(cfg["ema"], 1.0, it, total_it)
        x = to_float(xu[perm[i * bs:(i + 1) * bs]])
        with torch.no_grad():
            g1 = ssl_view(x, cfg["global_size"], tuple(cfg["global_scale"]), 1.0, 0.0)
            g2 = ssl_view(x, cfg["global_size"], tuple(cfg["global_scale"]), 0.1, 0.2)
            loc = [ssl_view(x, cfg["local_size"], tuple(cfg["local_scale"]), 0.5) for _ in range(n_local)]
            crops = [c.contiguous(memory_format=torch.channels_last) for c in [g1, g2] + loc]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            with torch.no_grad():
                t_out = teacher(crops[:2]).float()
            s_out = student(crops).float()
            loss = crit(s_out, t_out, ep)
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite loss")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 3.0)
        if ep < cfg["freeze_last_epochs"]:
            student.head.last.grad = None
        opt.step()
        with torch.no_grad():
            for ps, pt in zip(student.parameters(), teacher.parameters()):
                pt.mul_(mom).add_(ps.detach(), alpha=1 - mom)
        tot += loss.item() if i % 20 == 0 else 0.0
    rec = {"epoch": ep, "loss": tot / (ipe / 20), "lr": lr, "ep_sec": time.time() - te}
    if (ep + 1) % cfg["eval_every"] == 0 or ep == E - 1:
        teacher.eval()
        f = extract(teacher.backbone, xl, size=cfg["global_size"])
        rec["knn_teacher"] = knn_loo_acc(f, yl)
        with torch.no_grad():  # collapse diagnostic: std of normalised features (should be ~1/sqrt(d))
            fn = torch.nn.functional.normalize(f, dim=1)
            rec["feat_std"] = fn.std(0).mean().item() * fn.shape[1] ** 0.5
    print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
    if (ep + 1) % cfg["save_every"] == 0 or ep == E - 1 or (time.time() - t0) / 60 > a.max_minutes:
        torch.save({"student": student.state_dict(), "teacher": teacher.state_dict(), "opt": opt.state_dict(),
                    "crit": crit.state_dict(), "epoch": ep, "cfg": cfg}, ck + ".tmp")
        os.replace(ck + ".tmp", ck)
        torch.save({"backbone": teacher.backbone.state_dict(), "cfg": cfg, "epoch": ep},
                   os.path.join(a.out, "encoder_teacher.pt"))
    if (time.time() - t0) / 60 > a.max_minutes:
        print("time budget reached, stopping", flush=True); break
