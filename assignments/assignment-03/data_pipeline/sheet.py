"""Contact sheets for eyeballing a stage (choosing thresholds, report figures).

    python -m data_pipeline.sheet --domain flowers --what kept          # random curated images
    python -m data_pipeline.sheet --domain flowers --what off_domain    # CLIP rejections (closest negative shown)
    python -m data_pipeline.sheet --domain flowers --what low_aesthetic
    python -m data_pipeline.sheet --domain flowers --what borderline    # p_domain within 0.1 of --cut
    python -m data_pipeline.sheet --domain flowers --what captions      # final pairs with short captions
Writes data/<domain>/sheets/<what>.jpg
"""
import argparse
import random
import textwrap

from PIL import Image, ImageDraw

from .common import domain_dir, read_jsonl


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--domain", required=True)
    ap.add_argument("--what", default="kept")
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--cols", type=int, default=8)
    ap.add_argument("--cut", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    base = domain_dir(a.domain)

    if a.what == "captions":
        rows = read_jsonl(base / "dataset.jsonl")
        label = lambda r: f"{r['clip_short']:.2f} {r['short']}"  # noqa: E731
    else:
        rows = read_jsonl(base / "clip" / "scores.jsonl")
        if a.what == "borderline":
            rows = [r for r in rows if abs(r["p_domain"] - a.cut) < 0.1]
        else:
            rows = [r for r in rows if r["reason"] == a.what]
        label = lambda r: f"d={r['p_domain']:.2f} a={r['aesthetic']:.1f} {r['top_negative']}"  # noqa: E731
    random.Random(a.seed).shuffle(rows)
    rows = rows[: a.n]
    if not rows:
        raise SystemExit(f"nothing to show for {a.what!r}")

    tile, text_h = 192, 46
    cols = min(a.cols, len(rows))
    nrows = (len(rows) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tile, nrows * (tile + text_h)), "white")
    draw = ImageDraw.Draw(sheet)
    for k, r in enumerate(rows):
        im = Image.open(base / r["path"]).convert("RGB")
        im.thumbnail((tile, tile))
        x, y = (k % cols) * tile, (k // cols) * (tile + text_h)
        sheet.paste(im, (x + (tile - im.width) // 2, y + (tile - im.height) // 2))
        for j, line in enumerate(textwrap.wrap(label(r), 34)[:3]):
            draw.text((x + 3, y + tile + 2 + 14 * j), line, fill="black")
    out = base / "sheets" / f"{a.what}.jpg"
    out.parent.mkdir(exist_ok=True)
    sheet.save(out, quality=88)
    print(f"{len(rows)} images -> {out}")


if __name__ == "__main__":
    main()
