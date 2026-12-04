"""Domain-gap fix: composite zoomed-out training scenes + hard negatives (TRAIN split only).

A) reflect-pad the (wound-inpainted) photo so the wound becomes small, with skin context.
B) seamless-clone the wound region onto real arm/tattoo/other backgrounds.
Hard negatives: tattoo-arm photos and non-arm scenes, deduplicated against the eval negatives.
"""
import glob
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml
from prepare_data import dhash, to_label

S = 640
SKIP_WOUND_IDX = {2, 9, 10, 11, 13, 14, 15, 25, 29, 37, 40, 44, 46, 56, 64, 65, 60}


def read_mask(lbl: Path, shape) -> np.ndarray:
    h, w = shape[:2]
    m = np.zeros((h, w), np.uint8)
    for ln in lbl.read_text().split("\n"):
        if ln.strip():
            p = (np.array(ln.split()[1:], float).reshape(-1, 2) * [w, h]).astype(np.int32)
            cv2.fillPoly(m, [p], 1)
    return m.astype(bool)


def letterbox(img: np.ndarray, rng: random.Random) -> np.ndarray:
    s = S / min(img.shape[:2])
    img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    y = rng.randint(0, img.shape[0] - S); x = rng.randint(0, img.shape[1] - S)
    return img[y:y + S, x:x + S]


def variant_a(img, m, rng):
    h, w = m.shape
    inp = cv2.inpaint(img, cv2.dilate(m.astype(np.uint8), np.ones((9, 9), np.uint8)), 5, cv2.INPAINT_TELEA)
    k = rng.uniform(1.8, 3.5)
    ph, pw = int(h * (k - 1)), int(w * (k - 1))
    t, l = rng.randint(0, ph), rng.randint(0, pw)
    big = cv2.copyMakeBorder(inp, t, ph - t, l, pw - l, cv2.BORDER_REFLECT_101)
    big[t:t + h, l:l + w] = img
    mm = np.zeros(big.shape[:2], bool); mm[t:t + h, l:l + w] = m
    s = S / max(big.shape[:2])
    return cv2.resize(big, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), cv2.resize(
        mm.astype(np.uint8), None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST).astype(bool)


def variant_b(img, m, bg, rng):
    ext = max(np.ptp(np.nonzero(m)[0]), np.ptp(np.nonzero(m)[1]), 1)
    s = rng.uniform(0.04, 0.35) * S / ext  # wound extent = 4-35% of the frame (real arm photos)
    im = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    mm = cv2.resize(m.astype(np.uint8), (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST)
    k = rng.randint(0, 3)
    im, mm = np.rot90(im, k).copy(), np.rot90(mm, k).copy()
    if rng.random() < 0.5:
        im, mm = im[:, ::-1].copy(), mm[:, ::-1].copy()
    ys, xs = np.nonzero(mm)
    x0, y0, x1, y1 = max(xs.min() - 12, 0), max(ys.min() - 12, 0), xs.max() + 12, ys.max() + 12
    im, mm = im[y0:y1, x0:x1], mm[y0:y1, x0:x1]
    h, w = mm.shape
    if h < 12 or w < 12 or h >= S - 4 or w >= S - 4:
        return None
    reg = cv2.dilate(mm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
    reg[0], reg[-1], reg[:, 0], reg[:, -1] = 0, 0, 0, 0
    cx, cy = rng.randint(w // 2 + 2, S - w // 2 - 2), rng.randint(h // 2 + 2, S - h // 2 - 2)
    try:
        out = cv2.seamlessClone(im, bg, reg * 255, (cx, cy), cv2.NORMAL_CLONE)
    except cv2.error:
        return None
    full = np.zeros((S, S), bool)
    top, left = cy - h // 2, cx - w // 2
    full[top:top + h, left:left + w] = mm.astype(bool)
    return out, full


def degrade(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """Robustness: sometimes add sensor noise and/or heavy JPEG (eval V9 showed 0/8 detected under noise)."""
    if rng.random() < 0.3:
        noise = np.random.default_rng(rng.randint(0, 1 << 30)).normal(0, rng.uniform(5, 20), img.shape)
        img = np.clip(img + noise, 0, 255).astype(np.uint8)
    if rng.random() < 0.2:
        img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(25, 60)])[1], 1)
    return img


def main(cfg_path: str = "config.yaml") -> None:
    cfg = yaml.safe_load(open(cfg_path))
    out = Path(cfg["prep"]["out_dir"]); rng = random.Random(1)
    banned = [dhash(cv2.imread(f)) for f in glob.glob("evals/golden/negatives/*.jpg") + glob.glob("evals/golden/images/*.jpg")]
    def ok(im): h = dhash(im); return all(bin(h ^ b).count("1") > 8 for b in banned)
    W = sorted(glob.glob("data/raw/commons/wound/*.jpg"))
    pools = {"nonarm": [W[i] for i in range(len(W)) if i not in SKIP_WOUND_IDX], "tattoo": glob.glob("data/raw/commons/tattoo/*.jpg")}
    bgs = []
    for k, fs in pools.items():
        for f in fs:
            im = cv2.imread(f)
            if im is not None and min(im.shape[:2]) >= 200 and ok(im):
                bgs.append((k, im))
    print("bg/neg pool", len(bgs), {k: sum(1 for a, _ in bgs if a == k) for k in pools})
    (out / "images/train").mkdir(parents=True, exist_ok=True)
    n = {"A": 0, "B": 0, "neg": 0}
    def save(name, img, masks):
        cv2.imwrite(str(out / "images/train" / f"{name}.jpg"), img)
        (out / "labels/train" / f"{name}.txt").write_text(to_label(masks))
    for lbl in sorted((out / "labels/train").glob("*.txt")):
        if not lbl.read_text().strip() or lbl.stem.startswith("syn_"):
            continue
        img = cv2.imread(str(out / "images/train" / f"{lbl.stem}.jpg")); m = read_mask(lbl, img.shape)
        arm_bgs = [b for k, b in bgs if k == "tattoo"]
        for j in range(0 if lbl.stem.startswith("rfC_") else 1 if lbl.stem.startswith(("rfA_", "wseg_")) else 5):
            r = variant_b(img, m, letterbox(rng.choice(arm_bgs), rng), rng)
            if r:
                save(f"syn_B{j}_{lbl.stem}", degrade(r[0], rng), [r[1]]); n["B"] += 1
    for i, (k, im) in enumerate(bgs):
        for j in range(2 if k == "tattoo" else 1):
            save(f"syn_neg_{k}_{i}_{j}", letterbox(im, rng), []); n["neg"] += 1
    print(n)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent))
    main(*sys.argv[1:])
