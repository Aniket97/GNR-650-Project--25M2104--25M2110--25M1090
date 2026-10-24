# GNR650 Assignment 2 – Self-supervised learning, noisy-label linear probing, unknown-class detection

Pipeline: **SimCLR (from scratch, ResNet-18, 25 k unlabelled images)** → **frozen encoder + single linear layer trained on the 1 300 noisy-labelled images (GCE loss + kNN label-reliability weights)** → **unknown-class detection** (energy + class-prototype score, threshold from out-of-fold known scores) → label `50` = Unknown.

## Run (as the evaluation does)
```bash
bash setup.bash
python test.py --test-csv <abs path to csv with id,file_path> --output-path <abs dir>      # writes <dir>/predictions.csv
python grade.py --output-path <abs dir>                                                  # course grader (not in this repo)
```
`setup.bash` creates `./.venv`, picks the PyTorch wheel matching the machine's NVIDIA driver (CUDA 13.x → `cu130`; falls back to other
CUDA builds / CPU), and installs `numpy`, `pillow`. The trained weights are in the repo (`checkpoints/final.pt`, ≈45 MB), nothing is downloaded.
`test.py` re-launches itself inside `./.venv`, uses the GPU if it works (self-tested) and otherwise the CPU, and always writes
`predictions.csv` (`id,file_path,label`, same row order as the input; `label ∈ {0..49}` known class, `50` Unknown).

## Repository layout
| path | content |
|---|---|
| `setup.bash`, `test.py`, `requirements.txt` | environment setup and inference entry point |
| `checkpoints/final.pt` | submission bundle: encoder weights, linear probe, unknown-class detector parameters |
| `src/models/resnet.py` | ResNet-18/34 written from scratch |
| `src/aug.py` | batched GPU augmentations (random-resized-crop, colour jitter, grayscale, blur, solarize) |
| `src/ssl/simclr.py`, `src/ssl/dino.py` | SimCLR (final) and DINO (compared) |
| `src/probe.py`, `src/ood.py`, `src/knn.py`, `src/infer.py`, `src/data.py` | noisy-label probe, unknown scores, kNN evaluation, inference, image loading |
| `scripts/` | cache building (`prep_cache.py`), SSL training (`train_simclr.py`, `train_ssl.py` = DINO), probe / unknown-class experiments and bundle builder (`probe_ood.py`), supervised baseline (`baseline_supervised.py`), parameter / MAC counter (`complexity.py`) |
| `configs/` | hyper-parameters of the SSL runs reported in `REPORT.md` |
| `SOURCES.md`, `REPORT.md` | sources / honour statement, technical report |

## Reproduce the final model
```bash
pip install -r requirements-train.txt
python scripts/prep_cache.py --data <dataset dir> --out cache                       # 160x160 uint8 caches
python scripts/train_simclr.py --config configs/sc_T0.5_e600.yaml --out runs/sc_T0.5_e600 --max_minutes 125
python scripts/probe_ood.py --encoder runs/sc_T0.5_e600/encoder_teacher.pt --out runs/final --final \
       --loss gce --clean soft --wd 0.01 --q 0.4 --bundle_out checkpoints/final.pt
python scripts/baseline_supervised.py --out runs/baseline                           # required supervised-from-scratch baseline
python scripts/complexity.py checkpoints/final.pt                                   # parameters / MACs / FLOPs
```
(The submitted encoder is the checkpoint of this run at epoch 447 of a planned 600, where a wall-clock guard stopped it.)
Only the provided dataset is used; no pretrained weights or external data.
