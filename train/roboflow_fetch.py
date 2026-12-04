"""Download a Roboflow Universe dataset export (stdlib only). Key comes from env ROBOFLOW_API_KEY - never stored.

python train/roboflow_fetch.py capstone-unqay/wound-assessment 8 data/raw/rf_capstone
"""
import json
import os
import sys
import time
import urllib.request
import zipfile
from pathlib import Path


def main(project: str, version: str, out: str, fmt: str = "yolov8") -> None:
    key = os.environ["ROBOFLOW_API_KEY"]
    url = f"https://api.roboflow.com/{project}/{version}/{fmt}?api_key={key}"
    for _ in range(30):  # export may need generating first
        d = json.load(urllib.request.urlopen(url, timeout=120))
        link = d.get("export", {}).get("link")
        if link:
            break
        time.sleep(5)
    else:
        raise SystemExit("export not ready")
    out_p = Path(out)
    out_p.mkdir(parents=True, exist_ok=True)
    zp = out_p / "export.zip"
    urllib.request.urlretrieve(link, zp)
    with zipfile.ZipFile(zp) as z:
        z.extractall(out_p)
    print("downloaded", project, version, "->", out_p, f"({zp.stat().st_size // 1_000_000} MB)")


if __name__ == "__main__":
    main(*sys.argv[1:])
