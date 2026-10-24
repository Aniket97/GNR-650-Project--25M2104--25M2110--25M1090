"""Inference pipeline: images -> frozen encoder feature(s) -> linear probe -> unknown detection."""
import torch
import torch.nn.functional as F
from .models.resnet import build_backbone
from .knn import extract
from . import ood


class Predictor:
    """Bundle (torch.save): encoders=[{name,state,size}], cache_size, flip, n_classes,
    probe {W,b,mu,sd}, ood {method,tau,params}. Old single-encoder bundles (backbone/backbone_name/size) still load."""

    def __init__(self, bundle_path, device):
        b = torch.load(bundle_path, map_location="cpu", weights_only=False)
        self.dev = device
        self.n_classes = b["n_classes"]
        self.flip = b["flip"]
        encs = b.get("encoders") or [{"name": b["backbone_name"], "state": b["backbone"], "size": b["size"]}]
        self.cache_size = b.get("cache_size", 160)          # resolution at which test.py must load the images
        self.encoders = []
        for e in encs:
            bb = build_backbone(e["name"])
            bb.load_state_dict(e["state"])
            self.encoders.append((bb.to(device).eval(), e["size"]))
        self.probe = {k: v.to(device).float() for k, v in b["probe"].items()}
        self.ood = b["ood"]
        self.ood_params = {k: (v.to(device).float() if torch.is_tensor(v) else v) for k, v in self.ood["params"].items()}

    @torch.no_grad()
    def features(self, xu8):
        fs = [F.normalize(extract(bb, xu8, bs=len(xu8), size=s, flip=self.flip), dim=1) for bb, s in self.encoders]
        return F.normalize(torch.cat(fs, 1), dim=1)

    @torch.no_grad()
    def logits_from_feats(self, f):
        fn = F.normalize(f, dim=1)
        z = (fn - self.probe["mu"]) / self.probe["sd"]
        return z @ self.probe["W"].T + self.probe["b"], fn

    @torch.no_grad()
    def predict(self, xu8):
        f = self.features(xu8)
        logits, fn = self.logits_from_feats(f)
        s = ood.score(self.ood["method"], fn, logits, self.ood_params)
        pred = logits.argmax(1)
        pred[s < self.ood["tau"]] = self.n_classes   # label K = Unknown
        return pred.cpu()
