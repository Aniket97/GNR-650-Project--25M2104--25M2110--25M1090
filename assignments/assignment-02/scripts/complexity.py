"""Parameter / MAC / FLOP count of a submission bundle (inference model). usage: complexity.py <bundle.pt>"""
import sys, os, json, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fvcore.nn import FlopCountAnalysis
from src.models.resnet import build_backbone
b = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
encs = b.get("encoders") or [{"name": b["backbone_name"], "state": b["backbone"], "size": b["size"]}]
out = {"encoders": [], "flip_tta": b["flip"]}
tot_p = tot_mac = 0
for e in encs:
    m = build_backbone(e["name"]); m.load_state_dict(e["state"]); m.eval()
    p = sum(x.numel() for x in m.parameters() if x.requires_grad)
    fa = FlopCountAnalysis(m, torch.zeros(1, 3, e["size"], e["size"])); fa.unsupported_ops_warnings(False); fa.uncalled_modules_warnings(False)
    mac = fa.total()                                   # fvcore counts one fused multiply-add as one "flop" = 1 MAC
    out["encoders"].append({"name": e["name"], "input": e["size"], "params": p, "MACs_per_forward": mac})
    tot_p += p; tot_mac += mac * (2 if b["flip"] else 1)
pr = b["probe"]; probe_p = pr["W"].numel() + pr["b"].numel()
out["probe_params(linear layer 512*K+K)"] = probe_p
out["total_trainable_params_at_inference"] = tot_p + probe_p
out["MACs_per_image(incl. flip-TTA)"] = tot_mac + probe_p
out["FLOPs_per_image(=2*MACs)"] = 2 * (tot_mac + probe_p)
out["ood_method"] = b["ood"]["method"]
print(json.dumps(out, indent=1))
