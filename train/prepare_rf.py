"""Roboflow `capstone-unqay/wound-assessment` v7 (CC BY 4.0, real polygons) -> single-class YOLO-seg.

Wound classes -> `wound`; body-part/bandage region labels dropped; images without wounds become negatives.
Images matching the golden / negative eval photos (dHash <= 8) are removed from every split.
"""
import glob
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import cv2
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from prepare_data import dhash  # noqa: E402

ACUTE = {"Abrasion", "Avulsion", "Bite", "Bruise", "Burn", "Cuts", "Incision", "Laceration", "Puncture"}
CHRONIC = {"Pressure", "Venous"}
SPLITS = {"train": "train", "valid": "val", "test": "test"}


def main(raw: str = "data/raw/rf_v7", cfg_path: str = "config.yaml") -> None:
    cfg = yaml.safe_load(open(cfg_path))
    out = Path(cfg["prep"]["out_dir"])
    names = yaml.safe_load(open(Path(raw) / "data.yaml"))["names"]
    banned = [dhash(cv2.imread(f)) for f in glob.glob("evals/golden/images/*.jpg") + glob.glob("evals/golden/negatives/*.jpg")]
    items, stats = [], Counter()
    for src, sp in SPLITS.items():
        for d in ("images", "labels"):
            (out / d / sp).mkdir(parents=True, exist_ok=True)
        for lab in sorted((Path(raw) / src / "labels").glob("*.txt")):
            img_p = lab.parent.parent / "images" / (lab.stem + ".jpg")
            img = cv2.imread(str(img_p))
            if img is None:
                continue
            h = dhash(img)
            if any(bin(h ^ b).count("1") <= 8 for b in banned):
                stats["dropped_matches_golden"] += 1
                continue
            rows = [r.split() for r in lab.read_text().splitlines() if r.strip()]
            wounds = [r for r in rows if names[int(r[0])] in ACUTE | CHRONIC]
            kinds = Counter(names[int(r[0])] for r in wounds)
            chronic = bool(kinds) and all(k in CHRONIC for k in kinds)
            stem = ("rfC_" if chronic else "rfA_") + str(stats["n"])
            stats["n"] += 1
            stats[f"{sp}_{'neg' if not wounds else 'chronic' if chronic else 'acute'}"] += 1
            shutil.copy(img_p, out / "images" / sp / f"{stem}.jpg")
            (out / "labels" / sp / f"{stem}.txt").write_text("\n".join("0 " + " ".join(r[1:]) for r in wounds))
            typ = kinds.most_common(1)[0][0].lower() if kinds else "none"
            items.append({"stem": stem, "type": typ, "split": sp, "n_wounds": len(wounds), "source": lab.stem.split(".rf.")[0]})
    ds = {"path": str(out.resolve()), "train": "images/train", "val": "images/val", "test": "images/test", "names": {0: "wound"}}
    (out / "dataset.yaml").write_text(yaml.safe_dump(ds))
    (out / "manifest.json").write_text(json.dumps({"stats": dict(stats), "items": items}, indent=1))
    print(dict(stats))


if __name__ == "__main__":
    main(*sys.argv[1:])
