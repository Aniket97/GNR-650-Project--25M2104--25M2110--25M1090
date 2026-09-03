"""Collect the training history from all `checkpoints/*_history.json` files and create summary tables for the report.

The script generates:

* `report/results_all.csv` — contains the results from every run
* `report/results_regstudy.md` — compares the baseline with reg64, reg96, and reg128 for the CC1 regularization study
* `report/results_cc2.md` — contains the CC2 model-capacity experiments along with reg96 as the reference point
* `report/results_cc3.md` — contains the CC3 data-size experiments along with reg96 as the 100% uniform-data reference

Information such as the number of parameters, MACs, FLOPs, number of training samples, dataset fraction, and sampling method is taken directly from the history JSON file when available.

For older runs where this information is not stored in the history file, the script calculates it again using the corresponding `configs/<name>.json` configuration file.
"""

import csv
import glob
import json
import os
import sys

_THIS = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_THIS)
sys.path.insert(0, os.path.join(_ROOT, "src"))

from vit import VisionTransformer, flops  # noqa: E402

CKPT_DIR = os.path.join(_ROOT, "checkpoints")
REPORT_DIR = os.path.join(_ROOT, "report")


def _guess_config(name):
    base = name
    for pre in ("vit_",):
        if base.startswith(pre):
            base = base[len(pre):]
    cand = os.path.join(_ROOT, "configs", f"{base}.json")
    if os.path.exists(cand):
        with open(cand) as f:
            mc = dict(json.load(f)["model"])
        mc.setdefault("num_classes", 100)
        return mc
    return None


def analytic(hist, name):
    cfg = hist.get("model_config") or _guess_config(name)
    params = hist.get("params")
    macs = hist.get("macs_per_sample")
    flps = hist.get("flops_per_sample")
    if cfg and (params is None or macs is None):
        m = flops.count_macs(cfg, batch_size=1)
        macs = macs or m["macs_per_sample"]
        flps = flps or m["flops_per_sample"]
        if params is None:
            params = VisionTransformer(**cfg).num_parameters()
    return cfg or {}, params, macs, flps


def load_runs():
    runs = []
    for path in sorted(glob.glob(os.path.join(CKPT_DIR, "*_history.json"))):
        with open(path) as f:
            h = json.load(f)
        name = os.path.basename(path).replace("_history.json", "")
        cfg, params, macs, flps = analytic(h, name)
        va = h.get("val_acc", [])
        ta = h.get("train_acc", [])
        runs.append({
            "name": name,
            "image_size": cfg.get("image_size"),
            "patch_size": cfg.get("patch_size"),
            "depth": cfg.get("depth"),
            "embed_dim": cfg.get("embed_dim"),
            "num_heads": cfg.get("num_heads"),
            "params": params,
            "macs_per_img": macs,
            "flops_per_img": flps,
            "epochs_run": len(va),
            "best_epoch": h.get("best_epoch"),
            "best_val_acc": h.get("best_val_acc", max(va) if va else None),
            "final_train_acc": ta[-1] if ta else None,
            "final_val_acc": va[-1] if va else None,
            "train_time_s": h.get("total_train_time_s"),
            "n_train": h.get("n_train"),
            "fraction": h.get("fraction", 1.0),
            "sampling": h.get("sampling", "uniform"),
        })
    return runs


def _fmt(v, spec=""):
    if v is None:
        return "-"
    if spec:
        return format(v, spec)
    return str(v)


def md_table(rows, cols):
    head = "| " + " | ".join(c[0] for c in cols) + " |"
    sep = "|" + "|".join("---" for _ in cols) + "|"
    lines = [head, sep]
    for r in rows:
        lines.append("| " + " | ".join(_fmt(r.get(k), s) for _, k, s in cols) + " |")
    return "\n".join(lines) + "\n"


def main():
    os.makedirs(REPORT_DIR, exist_ok=True)
    runs = load_runs()
    by = {r["name"]: r for r in runs}

    with open(os.path.join(REPORT_DIR, "results_all.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(runs[0].keys()))
        w.writeheader()
        w.writerows(runs)

    cols_model = [
        ("run", "name", ""), ("in", "image_size", ""), ("patch", "patch_size", ""),
        ("depth", "depth", ""), ("dim", "embed_dim", ""), ("heads", "num_heads", ""),
        ("params", "params", ","), ("MACs/img", "macs_per_img", ","),
        ("FLOPs/img", "flops_per_img", ","),
        ("epochs", "epochs_run", ""), ("best@", "best_epoch", ""),
        ("best val", "best_val_acc", ".4f"), ("final train", "final_train_acc", ".4f"),
        ("train time (s)", "train_time_s", ".0f"),
    ]
    cols_data = [
        ("run", "name", ""), ("fraction", "fraction", ""), ("sampling", "sampling", ""),
        ("n_train", "n_train", ","), ("epochs", "epochs_run", ""),
        ("best val", "best_val_acc", ".4f"), ("final train", "final_train_acc", ".4f"),
        ("train time (s)", "train_time_s", ".0f"),
    ]

    reg = [by[n] for n in ("vit_baseline", "vit_reg64", "vit_reg96", "vit_reg128") if n in by]
    cc2 = sorted((r for r in runs if r["name"].startswith("cc2_")), key=lambda r: (r["params"] or 0))
    if "vit_reg96" in by:
        cc2 = cc2 + [dict(by["vit_reg96"], name="reg96 (centre)")]
        cc2.sort(key=lambda r: (r["params"] or 0))
    cc3 = sorted((r for r in runs if r["name"].startswith("cc3_")),
                 key=lambda r: (r["fraction"], r["sampling"]))
    if "vit_reg96" in by:
        cc3 = cc3 + [dict(by["vit_reg96"], name="reg96 (100%)", fraction=1.0, sampling="uniform")]

    # bonus B2 (compute-efficient design): bonus_* runs + the budget-matched
    # centre (cc2_centre) and the submitted model, ranked by accuracy per GFLOP.
    bonus = [r for r in runs if r["name"].startswith("bonus_")]
    for extra in ("cc2_centre", "vit_reg96"):
        if extra in by:
            bonus.append(dict(by[extra], name=extra))
    for r in bonus:
        f = r.get("flops_per_img")
        r["acc_per_gflop"] = (r["best_val_acc"] / (f / 1e9)) if (f and r.get("best_val_acc")) else None
    bonus.sort(key=lambda r: -(r["acc_per_gflop"] or 0))
    cols_bonus = cols_model + [("acc / GFLOP", "acc_per_gflop", ".3f")]

    with open(os.path.join(REPORT_DIR, "results_regstudy.md"), "w") as f:
        f.write("# CC1 regularisation / resolution study\n\n")
        f.write(md_table(reg, cols_model))

    with open(os.path.join(REPORT_DIR, "results_cc2.md"), "w") as f:
        f.write("# CC2 -- model-capacity sweep (reg96 recipe fixed)\n\n")
        f.write(md_table(cc2, cols_model) if cc2 else "_no cc2_* runs yet_\n")

    with open(os.path.join(REPORT_DIR, "results_cc3.md"), "w") as f:
        f.write("# CC3 -- data-scaling sweep (reg96 architecture fixed)\n\n")
        f.write(md_table(cc3, cols_data) if cc3 else "_no cc3_* runs yet_\n")

    with open(os.path.join(REPORT_DIR, "results_bonus.md"), "w") as f:
        f.write("# Bonus B2 -- compute-efficient design (30-epoch budget, ranked by acc/GFLOP)\n\n")
        f.write(md_table(bonus, cols_bonus) if bonus else "_no bonus_* runs yet_\n")

    print(f"{len(runs)} runs -> results_all.csv, results_regstudy.md, "
          f"results_cc2.md ({len(cc2)}), results_cc3.md ({len(cc3)}), results_bonus.md ({len(bonus)})")


if __name__ == "__main__":
    main()
