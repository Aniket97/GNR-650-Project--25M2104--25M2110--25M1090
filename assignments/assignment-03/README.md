# GNR650 Assignment 3: text-to-image generation from scratch

**Visual domain: flowers** (photographs in which flowers are the main subject). Dataset: 31,832 curated images
with captions (30,832 train / 1,000 held-out test).

## Run (as the evaluation does)

    bash setup.bash
    python test.py --test-prompts <abs path to csv with id,prompt> --output-dir <abs dir>   # -> image_<id>.png, 256x256

`test.py` needs `checkpoints/final.pt` (78 MB). It re-runs itself inside `./.venv`, uses the GPU if available
(CPU fallback), generates in batches of 8 (`--batch-size`), and reports the mean time per image after loading the
model and one warm-up call.

## Results (1,000 held-out test captions, default sampler: guidance 7, 30 base + 16 upsampler Euler steps)

| FID | KID x1e3 | Inception Score | CLIP score (ViT-L/14) | parameters | time / image (RTX 3050 8 GB) |
|---|---|---|---|---|---|
| 64.2 | 18.8 | 5.00 | 25.9 (real photos: 26.8) | 39.1M | 0.69 s at batch 1, 0.56 s at batch 8 |

For reference, 1,000 real training photos against the same test set: FID 38.1, KID 0.1, IS 5.54.
Sampling ablations: `python scripts/sweep.py` (results in `runs/flowers/sweep/results.jsonl`).
Report figures: `scripts/report_figures.py` (data) and `scripts/results_figures.py` (results).

## Model (`src/`, trained from scratch, < 50M parameters)

Two-stage cascade trained with flow matching (rectified flow, logit-normal timesteps), all weights trained by us:

| part | file | parameters (approx.) |
|---|---|---|
| word tokenizer (vocabulary from our captions) + 6-layer Transformer text encoder, d=256 | `src/text.py` | ~6M |
| base UNet, 64x64, cross-attention to text at 16x16 / 8x8, classifier-free guidance | `src/unet.py`, `src/model.py` | ~28M |
| upsampler UNet, 64 -> 256, conditioned on the noise-augmented bicubic upscale | `src/unet.py`, `src/model.py` | ~6M |

`scripts/export_bundle.py` packs both EMA models into `checkpoints/final.pt` (fp16) and refuses to write it at 50M+ parameters.

To retrain (inside `.venv-data`, after the data pipeline below has written `data/flowers/final`):

    bash scripts/train_all.bash flowers 600 240     # base 10 h, upsampler 4 h, then export, generate and score

which runs these steps (the flags are the ones we used; the `train.py` default batch of 64 does not fit in 8 GB):

    python train.py --stage base --data data/flowers/final --out runs/flowers/base --bs 32 --lr 1e-4 --min-count 2 --max-minutes 600
    python train.py --stage sr   --data data/flowers/final --out runs/flowers/sr   --bs 32 --lr 2e-4 --patch 128 --max-minutes 240
    python scripts/export_bundle.py --base runs/flowers/base/last.pt --sr runs/flowers/sr/last.pt --out checkpoints/final.pt
    python test.py --test-prompts $PWD/data/flowers/final/test_prompts.csv --output-dir $PWD/runs/flowers/eval/gen --batch-size 1
    python scripts/evaluate.py --gen-dir runs/flowers/eval/gen --data data/flowers/final --out runs/flowers/eval/metrics.json

# Data curation pipeline

The pipeline supports two domains, **flowers** (the submitted one) and **landscapes** (configured but not run),
using the same code. Domain-specific settings live in `data_pipeline/domains.py`: written scope, search terms,
source quotas, CLIP prompts and caption style.

## Run on the GPU server

    bash setup_data_env.bash                      # creates ./.venv-data (torch, open_clip, transformers ...)
    source .venv-data/bin/activate
    export T2I_DATA=/path/on/a/big/disk/t2i_data  # default ./data; budget ~10 GB per domain
    export T2I_CONTACT=<repo URL>                 # identifies us to the Wikimedia / iNaturalist APIs
    export HF_HOME=/path/on/a/big/disk/hf_cache   # model downloads (~6 GB: CLIP ViT-L/14 + 2B captioner)

    bash run_pipeline.bash flowers                # all stages; or start later: run_pipeline.bash flowers clip_filter
    bash run_pipeline.bash landscapes

If the system Python already has a CUDA build of torch, `python3 -m venv --system-site-packages .venv-data` followed by
`pip install -r requirements-data.txt` reuses it instead of downloading a new one.

Options: the default captioner `Qwen/Qwen3-VL-2B-Instruct` fits an 8 GB GPU (~2 img/s on an RTX 3050, so ~3-4 h for 25k images);
`CAPTION_MODEL=Qwen/Qwen3-VL-8B-Instruct` gives better captions on a GPU with 24 GB or more
(`Qwen/Qwen2.5-VL-3B-Instruct` needs ~9 GB and runs out of memory on 8 GB cards); `GPU_MEM_FRAC=0.4` caps memory on a shared GPU.

All stages were smoke-tested end to end on a few dozen flower images (collect -> export, RTX 3050 8 GB).
**Before the full caption run**, check the captioner on a few images:

    python -m data_pipeline.caption --domain flowers --limit 16 && tail -n 16 $T2I_DATA/flowers/captions.jsonl

Each output line should hold sensible `short` and `long` captions with no `raw` field (a `raw` field means the JSON could not be parsed).
Delete `captions.jsonl` afterwards if you change the prompt.

## Stages (each resumable; outputs in `$T2I_DATA/<domain>/`)

| # | stage | device | what it does | output |
|---|---|---|---|---|
| 1 | `collect` | CPU | queries iNaturalist (flowers), Wikimedia Commons, Unsplash Lite, Open Images | `candidates/<source>.jsonl` |
| 2 | `download` | CPU | fetch, EXIF-rotate, reject small (<384 px) / extreme aspect (>2:1) / blank images, store short side 512 px | `images/`, `downloaded.jsonl` |
| 3 | `dedup` | CPU | 64-bit pHash, Hamming <= 6 = duplicate (catches the same photo across sources) | `dedup.jsonl` |
| 4 | `clip_filter` | GPU | CLIP ViT-L/14: in-domain vs negative prompts; LAION aesthetic score; embedding near-duplicates (cos >= 0.95) | `clip/`, `curated.jsonl` |
| 5 | `caption` | GPU | Qwen3-VL-2B writes a short (prompt-style) and a long caption; iNaturalist IDs passed as hints | `captions.jsonl` |
| 6 | `caption_check` | GPU/CPU | CLIP image-caption cosine, length checks | `dataset.jsonl` |
| 7 | `export` | CPU | 1,000-image held-out test split, centre-cropped uint8 arrays (64/128/256), `test_prompts.csv`, funnel table | `final/` |

Thresholds (`--min-domain`, `--min-aesthetic`, `--min-cos`) are flags; the CLIP stage caches embeddings, so re-running it with
new thresholds takes seconds. Check them visually before captioning:

    python -m data_pipeline.sheet --domain flowers --what off_domain     # also: kept, low_aesthetic, borderline, captions

## Expected sizes

| | landscapes | flowers |
|---|---|---|
| candidates | ~28k Wikimedia + 12.8k Unsplash + 30k Open Images | ~25k iNat + 16k Wikimedia + 3.5k Unsplash + 25k Open Images |
| stored images | ~6-7 GB | ~6-7 GB |
| target after filtering | 20-30k (assignment minimum: 10k) | 20-30k |

The Open Images step streams two 2.7 GB CSV files once and caches the filtered rows in `$T2I_DATA/_sources/openimages/`
for both domains. Run `landscapes` first or `flowers` first; whichever is second reuses the cache.

## Notes for the report

- Funnel per source and stage: `final/funnel.md`; caption statistics, licences: `final/stats.json`.
- Every image keeps its source URL, licence and author (`final/*.jsonl`) for attribution.
- Pretrained models are used only for curation (CLIP ViT-L/14, LAION aesthetic head, Qwen3-VL-2B), which the assignment allows.
  The text-to-image model itself is trained from scratch.
