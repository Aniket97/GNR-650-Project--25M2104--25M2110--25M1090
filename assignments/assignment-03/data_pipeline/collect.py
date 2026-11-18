"""Stage 1: collect candidate image URLs + metadata from public sources (no images downloaded yet).

    python -m data_pipeline.collect --domain flowers --sources inat,wikimedia,unsplash,openimages
    python -m data_pipeline.collect --domain landscapes --sources wikimedia,unsplash,openimages

Writes data/<domain>/candidates/<source>.jsonl, one candidate per line with a common schema:
    uid, source, url, license, author, page_url, width, height, title, text, query, meta
`--limit N` caps every query/taxon/label at N results and `--max-queries N` uses only the first N
queries/taxa (smoke tests; the Open Images cache is not written in that mode).
"""
import argparse
import csv
import io
import json
import random
import re
import zipfile
from collections import defaultdict

from .common import domain_dir, get_json, http_session, sources_dir, write_jsonl
from .domains import get_domain

OPEN_LICENSES = "cc0,cc-by,cc-by-sa,cc-by-nc,cc-by-nc-sa"  # no "no-derivatives" licences
MIN_SIDE = 512  # original resolution floor when the source reports it


def strip_html(s):
    s = re.sub(r"<[^>]+>", " ", s or "")
    return re.sub(r"\s+", " ", s).strip()


# ----------------------------------------------------------------------------------- iNaturalist
INAT_API = "https://api.inaturalist.org/v1"


def inat_resolve(session, name):
    d = get_json(session, f"{INAT_API}/taxa", {"q": name, "per_page": 30, "is_active": "true"},
                 min_interval=1.0)
    exact = [t for t in d["results"] if t["name"].lower() == name.lower()]
    if not exact:
        print(f"  [inat] no exact taxon match for {name!r}; skipped")
        return None
    return exact[0]


def inat_observations(session, params, n):
    out, page = [], 1
    while len(out) < n and page <= 50:
        p = dict(params, photos="true", photo_license=OPEN_LICENSES, per_page=min(200, n),
                 order_by="votes", order="desc", page=page)
        d = get_json(session, f"{INAT_API}/observations", p, min_interval=1.0)
        out.extend(d["results"])
        if page * p["per_page"] >= d["total_results"] or not d["results"]:
            break
        page += 1
    return out[:n]


def inat_record(obs, query, group):
    for ph in obs.get("photos", []):
        lic = ph.get("license_code") or ""
        if not lic or "nd" in lic.split("-"):
            continue
        dims = ph.get("original_dimensions") or {}
        w, h = dims.get("width"), dims.get("height")
        if w and h and min(w, h) < MIN_SIDE:
            return None
        taxon = obs.get("taxon") or {}
        return {
            "uid": f"inat:{ph['id']}", "source": "inat",
            "url": ph["url"].replace("/square.", "/large."),
            "license": lic, "author": (obs.get("user") or {}).get("login"),
            "page_url": obs.get("uri"), "width": w, "height": h,
            "title": taxon.get("preferred_common_name") or taxon.get("name"), "text": "",
            "query": query,
            "meta": {"taxon": taxon.get("name"), "rank": taxon.get("rank"),
                     "common_name": taxon.get("preferred_common_name"), "group": group,
                     "captive": obs.get("captive"), "observed_on": obs.get("observed_on"),
                     "quality_grade": obs.get("quality_grade")},
        }
    return None


def collect_inat(cfg, limit):
    s = http_session()
    rows, seen = [], set()

    def add(obs_list, query, group):
        n = 0
        for o in obs_list:
            r = inat_record(o, query, group)
            if r and r["uid"] not in seen:
                seen.add(r["uid"])
                rows.append(r)
                n += 1
        return n

    per_taxon = limit or cfg["per_taxon"]
    for name, group in cfg["taxa"]:
        t = inat_resolve(s, name)
        if not t:
            continue
        # Prefer observations annotated "Flowering" (iNat term 12 = plant phenology, value 13 = flowering);
        # top up from un-annotated observations of the same taxon if there are too few.
        got = add(inat_observations(s, {"taxon_id": t["id"], "term_id": 12, "term_value_id": 13},
                                    per_taxon), name, group)
        if got < per_taxon:
            got += add(inat_observations(s, {"taxon_id": t["id"]}, per_taxon - got), name, group)
        print(f"  [inat] {name:<20} ({group}): {got}", flush=True)

    per_month = limit or cfg["wild_per_month"]
    for month in range(1, 1 + cfg.get("months", 12)):  # wild flowering plants (Angiospermae, taxon 47125), spread over the year
        got = add(inat_observations(s, {"taxon_id": 47125, "term_id": 12, "term_value_id": 13,
                                        "month": month}, per_month), f"angiosperms-month{month}", None)
        print(f"  [inat] wild flowering, month {month:>2}: {got}", flush=True)
    return rows


# ------------------------------------------------------------------------------ Wikimedia Commons
WIKI_API = "https://commons.wikimedia.org/w/api.php"
WIKI_MIMES = {"image/jpeg", "image/png", "image/webp", "image/tiff"}


def collect_wikimedia(cfg, limit):
    s = http_session()
    rows, seen = [], set()
    per_query = limit or cfg["per_query"]
    for q in cfg["queries"]:
        params = {
            "action": "query", "format": "json", "formatversion": 2, "maxlag": 5,
            "generator": "search", "gsrsearch": f"{q} filetype:bitmap filew:>800",
            "gsrnamespace": 6, "gsrlimit": min(50, per_query),
            "prop": "imageinfo", "iiprop": "url|size|mime|extmetadata", "iiurlwidth": 960,
            "iiextmetadatafilter": "LicenseShortName|Artist|ImageDescription|ObjectName",
        }
        got, cont = 0, {}
        while got < per_query:
            d = get_json(s, WIKI_API, {**params, **cont}, min_interval=1.0)
            pages = (d.get("query") or {}).get("pages", [])
            for p in sorted(pages, key=lambda p: p.get("index", 0)):
                ii = (p.get("imageinfo") or [{}])[0]
                if ii.get("mime") not in WIKI_MIMES or not ii.get("thumburl"):
                    continue
                w, h = ii.get("width") or 0, ii.get("height") or 0
                if min(w, h) < MIN_SIDE:
                    continue
                uid = f"wikimedia:{p['pageid']}"
                if uid in seen:
                    continue
                em = ii.get("extmetadata") or {}
                val = lambda k: strip_html((em.get(k) or {}).get("value", ""))  # noqa: E731
                seen.add(uid)
                rows.append({
                    "uid": uid, "source": "wikimedia", "url": ii["thumburl"],
                    "license": val("LicenseShortName"), "author": val("Artist")[:200],
                    "page_url": ii.get("descriptionurl"), "width": w, "height": h,
                    "title": re.sub(r"^File:|\.[A-Za-z]+$", "", p["title"]),
                    "text": val("ImageDescription")[:400], "query": q, "meta": {},
                })
                got += 1
                if got >= per_query:
                    break
            if "continue" not in d:
                break
            cont = d["continue"]
        print(f"  [wikimedia] {q:<32}: {got}", flush=True)
    return rows


# ---------------------------------------------------------------------------------- Unsplash Lite
# unsplash.com/data/lite/latest redirects here (and refuses some non-browser clients)
UNSPLASH_ZIP_URL = "https://unsplash-datasets.s3.amazonaws.com/lite/latest/unsplash-research-dataset-lite-latest.zip"


def unsplash_zip():
    path = sources_dir("unsplash", "unsplash-lite.zip")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"  [unsplash] downloading the Lite dataset metadata (~320 MB) -> {path}", flush=True)
        with http_session().get(UNSPLASH_ZIP_URL, stream=True, timeout=120) as r:
            r.raise_for_status()
            tmp = path.with_suffix(".part")
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
            tmp.replace(path)
    return path


def zip_tsv(z, prefix):
    csv.field_size_limit(1 << 30)
    for name in sorted(z.namelist()):
        if name.split("/")[-1].startswith(prefix):
            with z.open(name) as f:
                yield from csv.DictReader(io.TextIOWrapper(f, encoding="utf-8"), delimiter="\t",
                                          quoting=csv.QUOTE_NONE)


def collect_unsplash(cfg, limit):
    want = {k.lower() for k in cfg["keywords"]}
    z = zipfile.ZipFile(unsplash_zip())
    matched = defaultdict(set)
    for r in zip_tsv(z, "keywords.tsv"):
        kw = (r.get("keyword") or "").lower()
        if kw not in want:
            continue
        conf = max(float(r.get("ai_service_1_confidence") or 0), float(r.get("ai_service_2_confidence") or 0))
        if r.get("suggested_by_user") == "t" or conf >= 50:
            matched[r["photo_id"]].add(kw)
    rows = []
    for r in zip_tsv(z, "photos.tsv"):
        pid = r.get("photo_id")
        if pid not in matched:
            continue
        w, h = int(float(r.get("photo_width") or 0)), int(float(r.get("photo_height") or 0))
        if min(w, h) < MIN_SIDE:
            continue
        rows.append({
            "uid": f"unsplash:{pid}", "source": "unsplash",
            "url": r["photo_image_url"] + "?w=1024&q=85&fm=jpg",
            "license": "Unsplash License", "author": r.get("photographer_username"),
            "page_url": r.get("photo_url"), "width": w, "height": h,
            "title": "", "text": (r.get("photo_description") or r.get("ai_description") or "")[:400],
            "query": ",".join(sorted(matched[pid])), "meta": {"ai_description": r.get("ai_description")},
        })
    if limit:
        rows = rows[:limit]
    print(f"  [unsplash] {len(rows)} photos matched {len(want)} keywords", flush=True)
    return rows


# ------------------------------------------------------------------------------------ Open Images
OI = "https://storage.googleapis.com/openimages"
OI_CLASSES = f"{OI}/v7/oidv7-class-descriptions.csv"
OI_LABELS = f"{OI}/v7/oidv7-train-annotations-human-imagelabels.csv"          # ~2.7 GB, streamed
OI_INFO = f"{OI}/v6/oidv6-train-images-with-labels-with-rotation.csv"        # ~2.7 GB, streamed
OI_IMAGE = "https://open-images-dataset.s3.amazonaws.com/train/{}.jpg"


def oi_all_label_names():
    from .domains import DOMAINS
    names = set()
    for d in DOMAINS.values():
        names.update(d["sources"].get("openimages", {}).get("labels", []))
    return names


def oi_class_ids(session):
    text = session.get(OI_CLASSES, timeout=60).text
    return {name: mid for mid, name in csv.reader(io.StringIO(text))}


def stream_lines(session, url):
    with session.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        for line in r.iter_lines(chunk_size=1 << 20):
            yield line.decode("utf-8")


def oi_subsets(session, limit):
    """Filter the two big CSVs once for the labels of *all* domains and cache the subsets."""
    cache = sources_dir("openimages")
    lab_path, info_path, meta_path = cache / "labels_subset.csv", cache / "info_subset.csv", cache / "subset.json"
    names = oi_all_label_names()
    if not limit and meta_path.exists() and set(json.loads(meta_path.read_text())["labels"]) >= names:
        return lab_path, info_path
    name2mid = oi_class_ids(session)
    missing = sorted(n for n in names if n not in name2mid)
    if missing:
        print(f"  [openimages] unknown label names ignored: {missing}")
    mids = {name2mid[n] for n in names if n in name2mid}
    cache.mkdir(parents=True, exist_ok=True)
    suffix = ".smoke" if limit else ""
    lab_path, info_path = lab_path.with_suffix(".csv" + suffix), info_path.with_suffix(".csv" + suffix)

    print("  [openimages] streaming the human-verified label file (~2.7 GB) ...", flush=True)
    ids, n = set(), 0
    with open(lab_path, "w") as f:
        for i, line in enumerate(stream_lines(session, OI_LABELS)):
            parts = line.strip().split(",")
            if i == 0 or len(parts) != 4:  # header, or an empty piece of a CRLF split across chunks
                continue
            img, _src, mid, conf = parts
            if mid in mids and float(conf) >= 1.0:  # "1.0" = human-verified present
                f.write(f"{img},{mid}\n")
                ids.add(img)
                n += 1
                if limit and n >= limit * 40:
                    break
    print(f"  [openimages] {n} positive labels on {len(ids)} images", flush=True)

    print("  [openimages] streaming the image-info file (~2.7 GB) for licences/rotation ...", flush=True)
    keep = ["ImageID", "License", "Author", "Title", "OriginalLandingURL", "Rotation"]
    with open(info_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(keep)
        for k, r in enumerate(csv.DictReader(line for line in stream_lines(session, OI_INFO) if line.strip())):
            if r["ImageID"] in ids:
                w.writerow([r.get(c, "") for c in keep])
            if limit and k >= 100_000:  # file is not sorted by ID; smoke tests just read the start
                break
    if not limit:
        meta_path.write_text(json.dumps({"labels": sorted(names)}))
    return lab_path, info_path


def collect_openimages(cfg, limit):
    s = http_session()
    lab_path, info_path = oi_subsets(s, limit)
    name2mid = oi_class_ids(s)
    mid2name = {name2mid[n]: n for n in cfg["labels"] if n in name2mid}
    labels_of, by_label = defaultdict(list), defaultdict(list)
    with open(lab_path) as f:
        for line in f:
            img, mid = line.strip().split(",")
            if mid in mid2name:
                labels_of[img].append(mid2name[mid])
                by_label[mid2name[mid]].append(img)
    info = {}
    with open(info_path, newline="") as f:
        for r in csv.DictReader(f):
            info[r["ImageID"]] = r
    # Round-robin over labels, rarest first, so a huge label ("Flower", "Forest") cannot crowd out rare ones.
    rng = random.Random(0)
    queues = []
    for lab in sorted(by_label, key=lambda k: len(by_label[k])):
        lst = by_label[lab][:]
        rng.shuffle(lst)
        queues.append(lst)
    cap = limit or cfg["max"]
    chosen, seen = [], set()
    while len(chosen) < cap and any(queues):
        for q in queues:
            while q:
                img = q.pop()
                if img in seen:
                    continue
                seen.add(img)
                r = info.get(img, {} if limit else None)  # smoke tests tolerate missing info
                if r is None or (r.get("Rotation") or "0").strip() not in ("", "0", "0.0"):
                    continue  # unknown licence, or needs rotating: skip rather than guess the direction
                info[img] = r
                chosen.append(img)
                break
            if len(chosen) >= cap:
                break
    rows = []
    for img in chosen:
        r = info[img]
        rows.append({
            "uid": f"openimages:{img}", "source": "openimages", "url": OI_IMAGE.format(img),
            "license": r.get("License"), "author": r.get("Author"),
            "page_url": r.get("OriginalLandingURL"), "width": None, "height": None,
            "title": r.get("Title") or "", "text": "", "query": ",".join(sorted(set(labels_of[img]))),
            "meta": {"labels": sorted(set(labels_of[img]))},
        })
    print(f"  [openimages] chose {len(rows)} of {len(labels_of)} labelled images", flush=True)
    return rows


COLLECTORS = {"inat": collect_inat, "wikimedia": collect_wikimedia,
              "unsplash": collect_unsplash, "openimages": collect_openimages}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--domain", required=True)
    ap.add_argument("--sources", help="comma list; default = every source configured for the domain")
    ap.add_argument("--limit", type=int, default=0, help="cap per query/taxon/label (smoke tests)")
    ap.add_argument("--max-queries", type=int, default=0, help="use only the first N queries/taxa/months (smoke tests)")
    a = ap.parse_args()
    dom = get_domain(a.domain)
    sources = a.sources.split(",") if a.sources else list(dom["sources"])
    for src in sources:
        if src not in dom["sources"]:
            print(f"[{src}] not configured for {a.domain}; skipped")
            continue
        print(f"[{src}] collecting for {a.domain}", flush=True)
        cfg = dict(dom["sources"][src])
        if a.max_queries:
            for key in ("queries", "taxa"):
                if key in cfg:
                    cfg[key] = cfg[key][: a.max_queries]
            cfg["months"] = min(12, a.max_queries)
        rows = COLLECTORS[src](cfg, a.limit)
        out = domain_dir(a.domain, "candidates", f"{src}.jsonl")
        write_jsonl(out, rows)
        print(f"[{src}] {len(rows)} candidates -> {out}", flush=True)


if __name__ == "__main__":
    main()
