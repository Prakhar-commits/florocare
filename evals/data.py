"""Load golden / negatives / held-out test split into Samples."""
import json
from pathlib import Path

import cv2
import numpy as np

from .make_variants import Sample

G = Path("evals/golden")


def golden() -> list[Sample]:
    lab = json.loads((G / "labels.json").read_text())
    out = []
    for gid, L in lab.items():
        img = cv2.imread(str(G / "images" / f"{gid}.jpg"))
        gt = cv2.imread(str(G / "masks" / f"{gid}.png"), 0) > 0
        tags = {"V1": L["type"], "V2": L["size"], "V5": L["part"], "V7": L["tone"], "V8": L["dist"],
                "V10": "multi" if L.get("multi") else "single"}
        out.append(Sample(gid, img, gt, L["expected_angle"], tags, "golden"))
    return out


def negatives() -> list[Sample]:
    tags = {"V11": "tattoo/distractor", "V12": "no_wound"}
    return [Sample(p.stem, cv2.imread(str(p)), None, None, tags, "negative") for p in sorted((G / "negatives").glob("*.jpg"))]


def test_split(cfg: dict) -> tuple[list[Sample], list[Sample]]:
    """(wound samples with pseudo-GT, normal-skin negatives) from the held-out split."""
    root = Path(cfg["prep"]["out_dir"])
    man = {m["stem"]: m for m in json.loads((root / "manifest.json").read_text())["items"] if m["split"] == "test"}
    pos, neg = [], []
    for stem, m in man.items():
        img = cv2.imread(str(root / "images/test" / f"{stem}.jpg"))
        h, w = img.shape[:2]
        gt = np.zeros((h, w), np.uint8)
        for ln in (root / "labels/test" / f"{stem}.txt").read_text().split("\n"):
            if ln.strip():
                cv2.fillPoly(gt, [(np.array(ln.split()[1:], float).reshape(-1, 2) * [w, h]).astype(np.int32)], 1)
        if m["n_wounds"] == 0:
            neg.append(Sample(stem, img, None, None, {"V12": "no_wound"}, "test_neg"))
            continue
        frac = gt.mean()
        size = "tiny" if frac < 0.01 else "large" if frac > 0.10 else "medium"
        cls = {"laseration": "laceration", "abrasions": "abrasion", "bruises": "bruise", "burns": "burn", "cuts": "cut"}.get(m["type"], m["type"])
        pos.append(Sample(stem, img, gt > 0, None, {"V1": cls, "V2": size}, "test"))
    return pos, neg
