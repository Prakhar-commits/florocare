"""Skin region: grown from the colour of the ring around the wound (robust to shirts/couches)."""
import cv2
import numpy as np


def _clean(m: np.ndarray) -> np.ndarray:
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    return cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)


def _component(m: np.ndarray, seed: np.ndarray | None) -> np.ndarray:
    n, lbl, st, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return np.zeros(m.shape, bool)
    if seed is not None and seed.any():
        ids = lbl[seed]
        ids = ids[ids > 0]
        if len(ids):
            return lbl == np.bincount(ids).argmax()
    return lbl == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))


def skin_mask(img: np.ndarray, cfg: dict, extra: np.ndarray | None = None) -> np.ndarray:
    """With `extra` (wound mask): region-grow from the ring's median colour. Else YCrCb range."""
    g = cfg["geometry"]
    ycc = cv2.cvtColor(cv2.GaussianBlur(img, (0, 0), 1.5), cv2.COLOR_BGR2YCrCb)
    rng = cv2.inRange(ycc, (0, g["skin_cr"][0], g["skin_cb"][0]), (255, g["skin_cr"][1], g["skin_cb"][1])) > 0
    if extra is None or not extra.any():
        return _component(_clean(rng.astype(np.uint8) * 255), None)
    e = extra.astype(np.uint8)
    r = max(9, int(0.5 * np.sqrt(e.sum())))
    ring = (cv2.dilate(e, np.ones((2 * r + 1,) * 2, np.uint8)) > 0) & ~(cv2.dilate(e, np.ones((9, 9), np.uint8)) > 0)
    pick = ring & rng if (ring & rng).sum() >= 30 else ring
    if pick.sum() < 30:
        return _component(_clean(rng.astype(np.uint8) * 255) | e * 255, extra)
    ref = np.median(ycc[pick].reshape(-1, 3), axis=0)
    d = np.abs(ycc.astype(np.float32) - ref)
    ok = (np.maximum(d[..., 1], d[..., 2]) <= g["skin_chroma_tol"]) & (d[..., 0] <= g["skin_luma_tol"])
    m = _clean((ok | extra).astype(np.uint8) * 255)
    return _component(m, extra)


def arm_width(center, arm_angle: float, skin: np.ndarray) -> float | None:
    """Skin run length through `center` perpendicular to the arm axis."""
    p = np.radians(arm_angle + 90.0)
    d = np.array([np.cos(p), np.sin(p)])
    h, w = skin.shape
    total = 0
    for sgn in (1, -1):
        for t in range(1, max(h, w)):
            x, y = (np.asarray(center) + sgn * t * d).round().astype(int)
            if not (0 <= x < w and 0 <= y < h) or not skin[y, x]:
                break
            total += 1
    return float(total) if total > 8 else None




def ring_skin_frac(mask: np.ndarray, img: np.ndarray, cfg: dict) -> float:
    """Fraction of a thin ring around `mask` that is skin-coloured (YCrCb range). Wounds sit on skin."""
    g = cfg["geometry"]
    m = mask.astype(np.uint8)
    r = max(5, int(0.25 * np.sqrt(m.sum())))
    ring = (cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)) > 0) & ~mask
    if not ring.any():
        return 0.0
    ycc = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)[ring]
    ok = (ycc[:, 1] >= g["skin_cr"][0]) & (ycc[:, 1] <= g["skin_cr"][1]) & (ycc[:, 2] >= g["skin_cb"][0]) & (ycc[:, 2] <= g["skin_cb"][1])
    return float(ok.mean())


def silhouette(skin: np.ndarray) -> np.ndarray:
    """Outer outline of the limb: closed and hole-filled, so veins/shadows don't cut the strip."""
    m = skin.astype(np.uint8)
    k = max(5, int(0.02 * max(m.shape))) | 1
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(m)
    cv2.drawContours(out, cs, -1, 1, -1)
    return out.astype(bool)
