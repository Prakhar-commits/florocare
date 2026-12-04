"""Fetch CC-licensed arm photos from Wikimedia Commons (stdlib only), recording attribution."""
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

UA = {"User-Agent": "wound-bandaid-eval/0.1 (research prototype)"}
OK = re.compile(r"^(cc0|cc[- ]by|cc[- ]by[- ]sa|public domain|pd)", re.I)
API = "https://commons.wikimedia.org/w/api.php"


def search(q: str, limit: int = 40) -> list[dict]:
    p = {"action": "query", "generator": "search", "gsrsearch": q + " filetype:bitmap", "gsrnamespace": 6,
         "gsrlimit": limit, "prop": "imageinfo", "iiprop": "url|extmetadata|size|mime",
         "iiurlwidth": 900, "format": "json"}
    req = urllib.request.Request(API + "?" + urllib.parse.urlencode(p), headers=UA)
    pages = json.load(urllib.request.urlopen(req, timeout=60)).get("query", {}).get("pages", {})
    out = []
    for pg in pages.values():
        ii = (pg.get("imageinfo") or [{}])[0]
        meta = ii.get("extmetadata", {})
        lic = meta.get("LicenseShortName", {}).get("value", "")
        if not OK.match(lic) or ii.get("mime") not in ("image/jpeg", "image/png"):
            continue
        out.append({"title": pg["title"], "url": ii.get("thumburl") or ii["url"], "license": lic,
                    "author": re.sub("<[^>]+>", "", meta.get("Artist", {}).get("value", ""))[:80],
                    "page": ii.get("descriptionurl", "")})
    return out


def main(group: str, out_dir: str, *queries: str) -> None:
    out = Path(out_dir) / group
    out.mkdir(parents=True, exist_ok=True)
    man_p = Path(out_dir) / "manifest.json"
    man = json.loads(man_p.read_text()) if man_p.exists() else {}
    for q in queries:
        for r in search(q):
            stem = re.sub(r"\W+", "_", r["title"].replace("File:", "").rsplit(".", 1)[0])[:50]
            dst = out / f"{stem}.jpg"
            if dst.exists():
                continue
            try:
                data = urllib.request.urlopen(urllib.request.Request(r["url"], headers=UA), timeout=60).read()
            except Exception as e:  # noqa: BLE001
                print("skip", stem, e)
                continue
            dst.write_bytes(data)
            time.sleep(1.5)  # be polite to the API
            man[f"{group}/{dst.name}"] = {**r, "query": q}
    man_p.write_text(json.dumps(man, indent=1))
    print(group, len(list(out.glob("*.jpg"))), "images")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], *sys.argv[3:])
