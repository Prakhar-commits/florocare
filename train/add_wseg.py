"""Add real human masks from subbareddyoota/wseg_dataset (AZH chronic wounds, CC BY-NC 4.0) to data/yolo.

Subsampled (train 500 / val 60 / test 60) to bound training time; near-duplicates removed by dHash.
"""
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from prepare_data import dhash, to_label  # noqa: E402

N = {"train": 500, "val": 60, "test": 60}


def instances(mask: np.ndarray, min_frac: float = 0.003) -> list[np.ndarray]:
    n, lbl, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    return [lbl == i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= min_frac * mask.size]


def main(raw: str = "data/raw/wseg_ex/wseg_dataset", cfg_path: str = "config.yaml") -> None:
    cfg = yaml.safe_load(open(cfg_path))
    out = Path(cfg["prep"]["out_dir"])
    raw = Path(raw)
    names = sorted(p.name for p in (raw / "sample").glob("*.jpg"))
    random.Random(0).shuffle(names)
    seen, picked = [], []
    for nm in names:
        img = cv2.imread(str(raw / "sample" / nm))
        m = cv2.imread(str(raw / "mask" / nm), 0)
        if img is None or m is None:
            continue
        ins = instances(m > 127)
        if not ins or (m > 127).mean() > 0.6:
            continue
        h = dhash(img)
        if any(bin(h ^ s).count("1") <= 6 for s in seen):
            continue
        seen.append(h)
        picked.append((nm, img, ins))
        if len(picked) >= sum(N.values()):
            break
    manifest = json.loads((out / "manifest.json").read_text())
    manifest["items"] = [i for i in manifest["items"] if not i["stem"].startswith("wseg_")]
    i0 = 0
    for sp, n in N.items():
        for nm, img, ins in picked[i0:i0 + n]:
            stem = "wseg_" + Path(nm).stem
            for d in ("images", "labels"):
                (out / d / sp).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out / "images" / sp / f"{stem}.jpg"), img)
            (out / "labels" / sp / f"{stem}.txt").write_text(to_label(ins))
            manifest["items"].append({"stem": stem, "type": "ulcer", "split": sp, "n_wounds": len(ins)})
        i0 += n
    manifest["stats"]["wseg_added"] = len(picked)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print("added", len(picked), "wseg images")


if __name__ == "__main__":
    main(*sys.argv[1:])
