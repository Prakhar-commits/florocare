"""Download rupeshsah/wound (Apache-2.0) from Hugging Face using only the stdlib."""
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = "rupeshsah/wound"
BASE = f"https://huggingface.co/datasets/{REPO}/resolve/main/"


def fetch(rel: str, out: Path) -> None:
    dst = out / rel
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(BASE + rel, dst)


def main(out_dir: str) -> None:
    out = Path(out_dir)
    api = f"https://huggingface.co/api/datasets/{REPO}"
    files = [s["rfilename"] for s in json.load(urllib.request.urlopen(api))["siblings"]]
    files = [f for f in files if f.startswith("images/") or f in ("metadata.csv", "README.md")]
    with ThreadPoolExecutor(16) as ex:
        list(ex.map(lambda f: fetch(f, out), files))
    print(f"downloaded {len(files)} files to {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/raw/hf_wound")
