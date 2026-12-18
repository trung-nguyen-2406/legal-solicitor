"""Fetches the full-text HTML of the plan.jsonl documents marked "fetch" (no text in the dataset) from their vbpl.vn
page: /van-ban/chi-tiet/ pages are allowed by vbpl.vn's robots.txt (its /api/ is not used). One request per
second; pages found through the central sitemaps. Saves <v4>/fetched/<vbpl id>.html; resumable.
usage: python experiments/v4/fetch_text.py --v4 ~/trung/v4 [--max-minutes N]"""
import argparse
import json
import os
import re
import time
import urllib.request

UA = {"User-Agent": "Mozilla/5.0 (research corpus build)"}


def get(url, timeout=60):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
        return r.read().decode("utf-8", "replace")


def page_html(page):
    """The document's HTML body, embedded in the page's React Server Components payload."""
    chunks = re.findall(r'self\.__next_f\.push\(\[1,"((?:[^"\\]|\\.)*)"\]\)', page)
    payload = "".join(json.loads('"' + c + '"') for c in chunks)
    docs = [d for d in re.findall(r"(?s)<html.*?</html>", payload) if "Điều" in d or "prov-" in d]
    return max(docs, key=len) if docs else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v4", required=True)
    ap.add_argument("--max-minutes", type=float, default=60)
    args = ap.parse_args()
    out, smap = f"{args.v4}/fetched", f"{args.v4}/sitemap"
    os.makedirs(out, exist_ok=True)
    os.makedirs(smap, exist_ok=True)
    urls = {}
    for i in range(1, 13):
        path = f"{smap}/{i}.xml"
        if not os.path.exists(path):
            open(path, "w", encoding="utf-8").write(get(f"https://vbpl.vn/sitemap/{i}.xml", 120))
            time.sleep(1)
        for u in re.findall(r"<loc>([^<]+)</loc>", open(path, encoding="utf-8").read()):
            m = re.search(r"--([0-9a-f-]+)$", u)
            if m:
                urls[m.group(1)] = u
    todo = [json.loads(l) for l in open(f"{args.v4}/plan.jsonl", encoding="utf-8")]
    todo = [p for p in todo if p.get("fetch") and not os.path.exists(f"{out}/{p['vbpl_id']}.html")]
    stats = {"todo": len(todo), "saved": 0, "no_url": 0, "no_text": 0, "error": 0}
    start = time.time()
    for p in todo:
        if time.time() - start > args.max_minutes * 60:
            break
        url = urls.get(p["vbpl_id"])
        if not url:
            stats["no_url"] += 1
            continue
        try:
            h = page_html(get(url))
        except Exception as e:  # noqa: BLE001 - logged and counted, the next run retries
            print("error", p["doc_number"], e, flush=True)
            stats["error"] += 1
            time.sleep(5)
            continue
        if h:
            open(f"{out}/{p['vbpl_id']}.html", "w", encoding="utf-8").write(h)
            stats["saved"] += 1
        else:
            stats["no_text"] += 1
        time.sleep(1)
    print(json.dumps(stats), flush=True)
    json.dump(stats, open(f"{args.v4}/fetch.json", "w"), indent=1)


if __name__ == "__main__":
    main()
