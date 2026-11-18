"""Stage 5 (GPU): caption curated images with an open vision-language model.

    python -m data_pipeline.caption --domain flowers [--model Qwen/Qwen3-VL-2B-Instruct --batch 8]

Each image gets two captions in one call:
  short - 6-14 plain words, phrased like the prompts the evaluators will type ("a dog running down the street")
  long  - 1-2 sentences (<= 40 words) with colours, setting, lighting, viewpoint
Training samples one of them at random, which also teaches the model both prompt lengths.
Verified source metadata is passed as a hint where it exists (iNaturalist flower identifications),
because VLMs often misname flower species.
Output: data/<domain>/captions.jsonl (appended; the stage resumes where it stopped).
Qwen3-VL-2B (default) fits an 8 GB card at batch 8 (~2 img/s on an RTX 3050); Qwen2.5-VL-3B needs ~9 GB
and does not fit an 8 GB card; Qwen3-VL-8B (~18 GB) gives somewhat better captions on a bigger GPU.
"""
import argparse
import json
import re
import time

from .common import JsonlAppender, domain_dir, read_jsonl
from .domains import get_domain

PROMPT = """You write training captions for a text-to-image model that generates {subject}.
{hint}Look at the photo and answer with JSON only, in this form: {{"short": "...", "long": "..."}}
- "short": 6 to 14 everyday words, written like a prompt a person would type, starting with "a" or "an". Example: "{example}".
- "long": one or two sentences, at most 40 words, describing the main subject, colours, setting, background, time of day or weather, and the viewpoint.
Describe only what is visible. Name a flower species only if it is a well-known one (rose, tulip, sunflower, daisy, lotus, orchid, lily and so on); otherwise describe its colour and shape. Never mention the photo, the camera, image quality, watermarks or text."""


def hint_for(rec):
    meta = rec.get("meta") or {}
    if rec.get("source") == "inat" and meta.get("group"):
        return (f"Botanist identification from the photo's source: {meta['group']} "
                f"({meta.get('common_name') or meta.get('taxon')}).\n")
    return ""


def parse(text):
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            d = json.loads(m.group(0))
            short, long = str(d.get("short", "")).strip(), str(d.get("long", "")).strip()
            if short:
                return short.rstrip("."), long
        except json.JSONDecodeError:
            pass
    ms = re.search(r'"short"\s*:\s*"([^"]+)"', text)
    ml = re.search(r'"long"\s*:\s*"([^"]+)"', text)
    if ms:
        return ms.group(1).strip().rstrip("."), (ml.group(1).strip() if ml else "")
    return None, None


def load_image(path, max_side):
    from PIL import Image
    im = Image.open(path).convert("RGB")
    s = max_side / max(im.size)
    if s < 1:
        im = im.resize((max(28, round(im.width * s)), max(28, round(im.height * s))), Image.BICUBIC)
    return im


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--domain", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-VL-2B-Instruct")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-side", type=int, default=448, help="image side fed to the VLM (sets token count)")
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--limit", type=int, default=0, help="caption only the first N images (smoke test)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--gpu-mem-frac", type=float, default=0)
    a = ap.parse_args()

    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if a.gpu_mem_frac and device.startswith("cuda"):
        torch.cuda.set_per_process_memory_fraction(a.gpu_mem_frac)
    dom = get_domain(a.domain)
    base = domain_dir(a.domain)
    rows = read_jsonl(base / "curated.jsonl")
    out_path = base / "captions.jsonl"
    done = {r["uid"] for r in read_jsonl(out_path)}
    todo = [r for r in rows if r["uid"] not in done]
    if a.limit:
        todo = todo[: a.limit]
    print(f"{len(rows)} curated, {len(done)} captioned, {len(todo)} to do with {a.model} on {device}", flush=True)
    if not todo:
        return

    import transformers
    from packaging.version import Version

    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    proc = AutoProcessor.from_pretrained(a.model)
    proc.tokenizer.padding_side = "left"
    # `torch_dtype` was renamed `dtype` in transformers 4.56; an unknown keyword would be silently ignored
    # (loading the model in fp32 at twice the memory), so pick the right name for the installed version.
    dkey = "dtype" if Version(transformers.__version__) >= Version("4.56") else "torch_dtype"
    model = AutoModelForImageTextToText.from_pretrained(a.model, **{dkey: dtype}).to(device).eval()

    out = JsonlAppender(out_path)
    t0, n_bad = time.time(), 0
    for b in range(0, len(todo), a.batch):
        chunk = todo[b: b + a.batch]
        convs = [[{"role": "user", "content": [
            {"type": "image", "image": load_image(base / r["path"], a.max_side)},
            {"type": "text", "text": PROMPT.format(hint=hint_for(r), **dom["caption"])},
        ]}] for r in chunk]
        inputs = proc.apply_chat_template(convs, add_generation_prompt=True, tokenize=True, return_dict=True,
                                          return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            gen = model.generate(**inputs, max_new_tokens=a.max_new_tokens, do_sample=False)
        texts = proc.batch_decode(gen[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        for r, t in zip(chunk, texts):
            short, long = parse(t)
            n_bad += short is None
            out.write({"uid": r["uid"], "short": short, "long": long, "model": a.model,
                       **({"raw": t} if short is None else {})})
        done_n = b + len(chunk)
        rate = done_n / (time.time() - t0)
        print(f"  {done_n}/{len(todo)}  {rate:.2f} img/s  eta {(len(todo) - done_n) / rate / 60:.0f} min  "
              f"unparsed {n_bad}", flush=True)
    out.close()


if __name__ == "__main__":
    main()
