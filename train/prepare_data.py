"""Convert the classification-only HF wound set to YOLO-seg using pseudo-masks.

Pipeline per acute-wound image: colour-outlier candidates -> SAM 2 box prompt ->
keep the SAM mask only if IoU(SAM, candidate) >= cfg.prep.min_iou (R2 fallback).
Near-duplicates (dHash) are removed BEFORE the split so no test leakage occurs.
"""
import csv
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

ACUTE = {"abrasions", "bruises", "burns", "cut", "laseration"}  # sic: dataset spelling
NEG = "normal"


def dhash(img: np.ndarray, n: int = 8) -> int:
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (n + 1, n), interpolation=cv2.INTER_AREA)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def candidates(img: np.ndarray, min_frac: float) -> list[np.ndarray]:
    """Colour-outlier blobs vs the image's median skin colour (bool masks)."""
    blur = cv2.GaussianBlur(img, (0, 0), 2)
    ycc = cv2.cvtColor(blur, cv2.COLOR_BGR2YCrCb)
    valid = ((ycc[..., 1] >= 130) & (ycc[..., 1] <= 200) & (ycc[..., 2] >= 70)
             & (ycc[..., 2] <= 135) & (ycc[..., 0] > 35) & (ycc[..., 0] < 235))
    if valid.sum() < 0.05 * valid.size:
        return []
    lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB).astype(np.float32)
    d = (lab - np.median(lab[valid], axis=0)) * np.array([0.7, 1.5, 1.0], np.float32)
    de = np.linalg.norm(d, axis=2) * valid
    de8 = np.clip(de / max(de.max(), 1e-6) * 255, 0, 255).astype(np.uint8)
    t, _ = cv2.threshold(de8[valid].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = ((de8 > t) & valid).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)
    n, lbl, st, cen = cv2.connectedComponentsWithStats(m)
    h, w = m.shape
    frame = np.zeros_like(m, bool)
    frame[:3], frame[-3:], frame[:, :3], frame[:, -3:] = True, True, True, True
    scored = []
    for i in range(1, n):
        area = st[i, cv2.CC_STAT_AREA]
        if area < min_frac * m.size or (frame & (lbl == i)).sum() > 0.15 * area:
            continue
        r2 = ((cen[i][0] / w - 0.5) ** 2 + (cen[i][1] / h - 0.5) ** 2) / 0.35**2
        scored.append((area * np.exp(-r2), i))
    scored.sort(reverse=True)
    return [lbl == i for s, i in scored[:2] if s >= 0.7 * scored[0][0]]


def box_of(mask: np.ndarray) -> list[float]:
    ys, xs = np.where(mask)
    return [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]


def iou(a: np.ndarray, b: np.ndarray) -> float:
    return float((a & b).sum() / max((a | b).sum(), 1))


def refine(sam, img: np.ndarray, cands: list[np.ndarray], min_iou: float) -> list[np.ndarray]:
    out = []
    res = sam(img, bboxes=[box_of(c) for c in cands], verbose=False)[0]
    for c, m in zip(cands, res.masks.data.cpu().numpy().astype(bool)):
        edge = np.concatenate([m[:3].ravel(), m[-3:].ravel(), m[:, :3].ravel(), m[:, -3:].ravel()]).sum()
        if iou(c, m) >= min_iou and 0.002 < m.mean() < 0.6 and edge < 0.02 * m.sum():
            out.append(m)
    return out


def to_label(masks: list[np.ndarray]) -> str:
    lines = []
    for m in masks:
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        c = max(cs, key=cv2.contourArea)
        c = cv2.approxPolyDP(c, 0.003 * cv2.arcLength(c, True), True).reshape(-1, 2)
        if len(c) < 3:
            continue
        h, w = m.shape
        pts = " ".join(f"{x / w:.5f} {y / h:.5f}" for x, y in c)
        lines.append(f"0 {pts}")
    return "\n".join(lines)


def main(cfg_path: str = "config.yaml") -> None:
    from ultralytics import SAM

    cfg = yaml.safe_load(open(cfg_path))
    p = cfg["prep"]
    raw, out = Path(p["raw_dir"]), Path(p["out_dir"])
    sam = SAM(cfg["paths"]["sam_weights"])
    rows = list(csv.DictReader(open(raw / "metadata.csv", encoding="utf-8")))
    seen: list[int] = []
    items = []
    stats = {"total": 0, "dupes": 0, "no_cand": 0, "low_iou": 0, "kept": 0, "neg": 0}
    for r in rows:
        name = r["img_path"]
        cls = name.rsplit("_", 1)[0]
        if cls not in ACUTE and cls != NEG:
            continue
        stats["total"] += 1
        img = cv2.imread(str(raw / "images" / name))
        h = dhash(img)
        if any(bin(h ^ s).count("1") <= p["dup_hamming"] for s in seen):
            stats["dupes"] += 1
            continue
        seen.append(h)
        if cls == NEG:
            items.append((name, cls, img, [])); stats["neg"] += 1
            continue
        cands = candidates(img, p["min_frac"])
        if not cands:
            stats["no_cand"] += 1
            continue
        masks = refine(sam, img, cands, p["min_iou"])
        if not masks:
            stats["low_iou"] += 1
            continue
        items.append((name, cls, img, masks)); stats["kept"] += 1
    write_split(items, out, p, stats)


def write_split(items: list, out: Path, p: dict, stats: dict) -> None:
    random.Random(p["seed"]).shuffle(items)
    n = len(items)
    cut = {"train": int(n * p["split"][0]), "val": int(n * (p["split"][0] + p["split"][1]))}
    manifest = []
    for i, (name, cls, img, masks) in enumerate(items):
        sp = "train" if i < cut["train"] else "val" if i < cut["val"] else "test"
        stem = Path(name).stem
        (out / "images" / sp).mkdir(parents=True, exist_ok=True)
        (out / "labels" / sp).mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out / "images" / sp / f"{stem}.jpg"), img)
        (out / "labels" / sp / f"{stem}.txt").write_text(to_label(masks))
        manifest.append({"stem": stem, "type": cls, "split": sp, "n_wounds": len(masks)})
    ds = {"path": str(out.resolve()), "train": "images/train", "val": "images/val",
          "test": "images/test", "names": {0: "wound"}}
    (out / "dataset.yaml").write_text(yaml.safe_dump(ds))
    (out / "manifest.json").write_text(json.dumps({"stats": stats, "items": manifest}, indent=1))
    print(json.dumps(stats))


if __name__ == "__main__":
    main(*sys.argv[1:])
