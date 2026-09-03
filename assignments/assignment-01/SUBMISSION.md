# Submission — GNR650 Assignment 1 (Vision Transformer from scratch)

## What to submit

1. **GitHub (private):** the whole contents of this folder.
2. **Moodle:** the technical report — build it from [`report/report.md`](report/report.md)
   (it references the figures in `report/figures/` and the tables in
   `report/results_*.md`; convert to PDF in your editor / Google Docs / LaTeX).

## Push to GitHub

```bash
cd part1_submission
git init
git add -A
git commit -m "GNR650 Assignment 1 — Vision Transformer from scratch"
git branch -M main
git remote add origin git@github.com:<you>/<private-repo>.git
git push -u origin main
```

`.gitignore` already excludes the dataset (`data/`) and SLURM run logs. Committed
under `checkpoints/`: **`vit_reg96.npz`** (11 MB — the model `test.py` scores) and
every **`*_history.json`** (the per-epoch train/val curves behind every plot and
table in the report; `scripts/collect_results.py` + `scripts/make_plots.py`
regenerate `report/results_*.md` and `report/figures/` from them). The other
training runs' `.npz` weights are not committed — they are fully reproducible from
`configs/` + the commands in `report/report.md` §11.

## Grader's procedure (verified)

```bash
bash setup.bash
python test.py --test-path <absolute-path-to-the-hidden-test-ImageFolder>
```

`test.py` loads `checkpoints/vit_reg96.npz` with no arguments and prints test
accuracy, total inference time, per-image latency, inference throughput, MACs,
FLOPs and the trainable-parameter count. Full test-set inference is ~1.7 min on an
A40 GPU and an estimated ~10–15 min on CPU alone — inside the 1-hour limit either
way. `setup.bash` installs the small dependency set and, if a GPU is present, a
matching `cupy-cudaXXx` wheel; the code falls back to NumPy (CPU) automatically,
or set `VIT_DISABLE_CUPY=1` to force it.

## Layout

| path | what |
|---|---|
| `src/vit/` | the from-scratch ViT — every `forward()`/`backward()` hand-derived |
| `src/data/` | ImageFolder loader, augmentation, batching, stratified split |
| `train.py`, `test.py` | training entry point / required evaluation entry point |
| `setup.bash`, `requirements.txt` | environment |
| `configs/` | `baseline`, `reg64`, `reg96` (submitted), `reg128` |
| `checkpoints/` | `vit_reg96.npz` + CC1-study checkpoints + all `*_history.json` |
| `scripts/` | `gradcheck.py`, `smoke_test.py`, `benchmark.py`, `profile_forward.py`, `analyze_model.py`, `collect_results.py`, `make_plots.py`, SLURM launchers |
| `report/` | `report.md`, `experiments_log.md`, `analysis.md`, `results_*.md`, `figures/` |
| `SOURCES.md` | all references + AI-tool disclosure (rubric item 6) |

Re-download the dataset into `data/train/` before running `train.py` or any of
the sweep scripts (not needed for `test.py`, which takes the test path as an
argument).
