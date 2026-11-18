"""Manual audit of random final image-caption pairs (for the Limitations paragraph of the report).

    python scripts/audit.py make  [--domain flowers --n 200 --seed 0] [--resume audit_results.json]
                                  # writes <data>/audit/index.html; --resume bakes earlier labels into the page
    # open that file in a browser, label every pair, click "Download results" -> audit_results.json
    python scripts/audit.py score path/to/audit_results.json            # prints error rates

Each pair gets two labels: scope (in / borderline / out) and short-caption quality (correct / minor error /
wrong), plus optional notes. Labels are also kept in the browser's localStorage, so the page can be closed
and reopened without losing work.
"""
import argparse
import html
import json
import os
import random
import sys
from collections import Counter

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from data_pipeline.common import domain_dir, read_jsonl  # noqa: E402

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Caption audit</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
body{font-family:system-ui,sans-serif;margin:0;background:#f4f4f4;color:#222}
header a{color:#ffd479;margin-left:6px}
header{flex-wrap:wrap;position:sticky;top:0;background:#222;color:#fff;padding:10px 16px;display:flex;gap:16px;align-items:center;z-index:2}
header button{font-size:15px;padding:6px 12px}
.item{display:flex;gap:16px;background:#fff;margin:12px 16px;padding:12px;border-radius:6px;border-left:6px solid #ccc}
.item.done{border-left-color:#3a9a5b}
.item img{width:320px;height:320px;object-fit:contain;background:#000;flex:none}
.cap{font-size:17px;margin:4px 0 8px}.long{color:#555;font-size:14px;margin-bottom:10px}
.meta{color:#888;font-size:12px;margin-bottom:8px}
fieldset{border:1px solid #ddd;margin:6px 0;padding:6px 10px}label{margin-right:14px;cursor:pointer;font-size:15px}
textarea{width:100%;height:40px}
.help{background:#fff8dc;margin:12px 16px;padding:10px 14px;border-radius:6px;font-size:14px;line-height:1.5}
</style></head><body>
<header><b>Caption audit</b><span id="count"></span><span id="todo"></span>
<button onclick="dl()">Download results</button>
<button onclick="document.getElementById('imp').click()">Import results</button>
<input type="file" id="imp" accept=".json" style="display:none"></header>
<div class="help"><b>Scope</b>: <i>in</i> = a photograph whose main subject is flowers;
<i>out</i> = painting/illustration, people or objects dominate, foliage/fruit only, heavy watermark or text;
<i>borderline</i> = unsure.<br><b>Caption</b> (judge the large short caption):
<i>correct</i> = everything stated is right; <i>minor</i> = one detail wrong (a colour, count, background);
<i>wrong</i> = wrong flower type or largely wrong. Species names you cannot verify: judge what is visible.</div>
__ITEMS__
<script>
const KEY='audit_labels_v1';const BAKED=__BAKED__;let L={};try{L=JSON.parse(localStorage.getItem(KEY)||'{}')}catch(e){}
function merge(src){for(const u in src){L[u]=Object.assign({},src[u],L[u]||{});
 for(const k in src[u]){if(!L[u][k])L[u][k]=src[u][k]}}}
merge(BAKED);
function save(){try{localStorage.setItem(KEY,JSON.stringify(L))}catch(e){};upd()}
const ITEMS=[...document.querySelectorAll('.item')];
function ok(d){const x=L[d.dataset.uid]||{};return !!(x.scope&&x.caption)}
function lastDone(){let k=-1;ITEMS.forEach((d,i)=>{if(ok(d))k=i});return k}
function upd(){let n=0;ITEMS.forEach(d=>{const o=ok(d);d.classList.toggle('done',o);if(o)n++});
 document.getElementById('count').textContent=n+' / '+ITEMS.length+' labelled';
 const k=lastDone(),miss=ITEMS.slice(0,k).map((d,i)=>[d,i]).filter(([d])=>!ok(d));
 document.getElementById('todo').innerHTML=miss.length?'incomplete earlier:'+miss.map(([d,i])=>
  '<a href="#i'+(i+1)+'">#'+(i+1)+'</a>').join(''):''}
function fill(){ITEMS.forEach(d=>{const x=L[d.dataset.uid]||{};
 d.querySelectorAll('input').forEach(i=>{i.checked=x[i.name.split('|')[0]]===i.value});
 d.querySelector('textarea').value=x.notes||''})}
ITEMS.forEach(d=>{const u=d.dataset.uid;
 d.querySelectorAll('input').forEach(i=>{i.onchange=()=>{L[u]=L[u]||{};L[u][i.name.split('|')[0]]=i.value;save()}});
 const t=d.querySelector('textarea');t.oninput=()=>{L[u]=L[u]||{};L[u].notes=t.value;save()}});
document.getElementById('imp').onchange=e=>{const f=e.target.files[0];if(!f)return;f.text().then(t=>{
 try{merge(JSON.parse(t));fill();save();alert('Imported.')}catch(err){alert('Could not read that file: '+err)}})};
function dl(){const a=document.createElement('a');
 a.href=URL.createObjectURL(new Blob([JSON.stringify(L,null,1)],{type:'application/json'}));
 a.download='audit_results.json';a.click()}
fill();save();
const nx=ITEMS[Math.min(lastDone()+1,ITEMS.length-1)];
if(nx&&lastDone()>=0&&!location.hash)setTimeout(()=>nx.scrollIntoView({block:'start'}),50);
</script></body></html>"""


def make(a):
    base = domain_dir(a.domain)
    rows = read_jsonl(base / "dataset.jsonl")
    pick = random.Random(a.seed).sample(rows, a.n)
    out = base / "audit"
    os.makedirs(out, exist_ok=True)
    items = []
    for k, r in enumerate(pick):
        u = html.escape(r["uid"])
        radios = lambda name, opts: "".join(  # noqa: E731
            f'<label><input type="radio" name="{name}|{u}" value="{v}"> {t}</label>' for v, t in opts)
        items.append(
            f'<div class="item" id="i{k + 1}" data-uid="{u}"><img loading="lazy" src="../{html.escape(r["path"])}">'
            f'<div style="flex:1"><div class="meta">#{k + 1} &middot; {html.escape(r["source"])}'
            f'{" &middot; iNat: " + html.escape(r["meta"].get("taxon", "")) if r.get("meta", {}).get("taxon") else ""}</div>'
            f'<div class="cap">{html.escape(r["short"])}</div><div class="long">{html.escape(r["long"])}</div>'
            f'<fieldset><legend>Scope</legend>{radios("scope", [("in", "in"), ("borderline", "borderline"), ("out", "out")])}</fieldset>'
            f'<fieldset><legend>Short caption</legend>{radios("caption", [("correct", "correct"), ("minor", "minor error"), ("wrong", "wrong")])}</fieldset>'
            f'<textarea placeholder="notes (optional): what is wrong?"></textarea></div></div>')
    baked = {}
    if a.resume:
        prev = json.load(open(a.resume))
        keep = {r["uid"] for r in pick}
        baked = {u: {k: v for k, v in x.items() if v} for u, x in prev.items() if u in keep}
        baked = {u: x for u, x in baked.items() if x}
        print(f"baked {sum(1 for x in baked.values() if x.get('scope') and x.get('caption'))} complete labels "
              f"from {a.resume}")
    page = PAGE.replace("__ITEMS__", "\n".join(items)).replace("__BAKED__", json.dumps(baked).replace("</", "<\\/"))
    (out / "index.html").write_text(page, encoding="utf-8")
    json.dump([r["uid"] for r in pick], open(out / "sample.json", "w"))
    print(f"open {out / 'index.html'} in a browser ({a.n} pairs, seed {a.seed})")


def score(a):
    L = json.load(open(a.results))
    done = {u: x for u, x in L.items() if x.get("scope") and x.get("caption")}
    n = len(done)
    if not n:
        raise SystemExit("no fully labelled pairs")
    sc, cap = Counter(x["scope"] for x in done.values()), Counter(x["caption"] for x in done.values())
    pct = lambda c: f"{100 * c / n:.1f}%"  # noqa: E731
    print(f"{n} labelled pairs")
    print("scope:   " + ", ".join(f"{k} {sc[k]} ({pct(sc[k])})" for k in ("in", "borderline", "out")))
    print("caption: " + ", ".join(f"{k} {cap[k]} ({pct(cap[k])})" for k in ("correct", "minor", "wrong")))
    notes = [x["notes"].strip() for x in done.values() if x.get("notes", "").strip()]
    if notes:
        print("\nnotes:\n  " + "\n  ".join(notes))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--domain", default="flowers")
    m.add_argument("--n", type=int, default=200)
    m.add_argument("--seed", type=int, default=0)
    m.add_argument("--resume", help="audit_results.json downloaded earlier; its labels are built into the page")
    s = sub.add_parser("score")
    s.add_argument("results")
    a = ap.parse_args()
    make(a) if a.cmd == "make" else score(a)


if __name__ == "__main__":
    main()
