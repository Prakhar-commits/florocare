"""Wound rect, arm axis (3-level fallback) and band-aid placement with coverage rule."""
from dataclasses import dataclass

import cv2
import numpy as np

from .skin import arm_width, skin_mask  # noqa: F401 (re-exported)

PAD_W_FRAC = 0.8  # pad width as a fraction of strip height (matches asset.pad_extent)


@dataclass
class Placement:
    cx: float
    cy: float
    angle: float      # long-axis direction, degrees in [0,180), image coords (y down)
    length: float
    width: float
    pad_len: float
    pad_w: float


def wound_rect(mask: np.ndarray) -> tuple[tuple[float, float], float, tuple[float, float]]:
    """Largest blob -> (center, long-axis angle in [0,180), (long, short)). The axis is the principal axis
    of the blob's second moments: minAreaRect snapped blobby bruises to 0/90deg, so the angle did not
    follow a rotated image (E8)."""
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cs, key=cv2.contourArea)
    m = cv2.moments(c)
    if m["m00"] <= 0:  # degenerate (line / point) contour
        (cx, cy), (w, h), ang = cv2.minAreaRect(c)
        return (cx, cy), (ang + 90.0 if w < h else ang) % 180.0, (max(w, h), min(w, h))
    a = 0.5 * np.arctan2(2 * m["mu11"], m["mu20"] - m["mu02"])
    u, v = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    pts = c.reshape(-1, 2).astype(np.float64)
    pu, pv = pts @ u, pts @ v
    ctr = (pu.max() + pu.min()) / 2 * u + (pv.max() + pv.min()) / 2 * v
    return (float(ctr[0]), float(ctr[1])), float(np.degrees(a) % 180.0), (float(np.ptp(pu)), float(np.ptp(pv)))


def _pca_angle(skin: np.ndarray, center=None) -> float | None:
    """Principal axis of the skin region, Gaussian-weighted around the wound (local arm axis)."""
    if skin.mean() > 0.85 or skin.sum() < 50:
        return None  # skin fills the frame: no usable limb shape
    ys, xs = np.nonzero(skin)
    pts = np.stack([xs, ys], 1).astype(np.float32)[:: max(len(xs) // 20000, 1)]
    w = np.ones(len(pts), np.float32)
    if center is not None:
        sig = 0.25 * max(skin.shape)
        w = np.exp(-((pts - np.asarray(center, np.float32)) ** 2).sum(1) / (2 * sig**2))
    mu = (pts * w[:, None]).sum(0) / w.sum()
    d = pts - mu
    vals, vecs = np.linalg.eigh((d * w[:, None]).T @ d / w.sum())
    if np.sqrt(vals[1] / max(vals[0], 1e-6)) < 1.3:
        return None  # blob, not elongated
    return float(np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1])) % 180.0)


def arm_axis(center, wound_angle, skin, segments) -> tuple[float, str]:
    """First method that works: (a) pose elbow->wrist, (b) skin PCA, (c) wound's own axis."""
    if segments:
        c = np.asarray(center)
        def dist(s):
            a, b = s
            t = np.clip(np.dot(c - a, b - a) / max(np.dot(b - a, b - a), 1e-6), 0, 1)
            return np.linalg.norm(c - (a + t * (b - a)))
        a, b = min(segments, key=dist)
        return float(np.degrees(np.arctan2(*(b - a)[::-1])) % 180.0), "pose"
    ang = _pca_angle(skin, center)
    if ang is not None:
        return ang, "skin_pca"
    return wound_angle, "wound_axis"


def fit(pts: np.ndarray, angle: float, cfg: dict, cap: float | None, min_len: float) -> Placement:
    """Smallest strip at `angle` whose pad covers `pts` with margin, capped at `cap`."""
    g, r = cfg["geometry"], cfg["render"]
    a = np.radians(angle)
    u, v = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    ref = pts.mean(0)
    pu, pv = (pts - ref) @ u, (pts - ref) @ v
    mu, mv = (pu.max() + pu.min()) / 2, (pv.max() + pv.min()) / 2
    eu, ev = pu.max() - pu.min() + 1, pv.max() - pv.min() + 1
    c = ref + mu * u + mv * v
    amax = g["max_aspect"]
    need = max(g["margin"] * eu / r["pad_frac"], g["margin"] * ev / (PAD_W_FRAC * amax))
    length = max(need, min_len)
    if cap:
        length = min(length, max(cap, min_len))
    aspect = float(np.clip(g["margin"] * ev / (PAD_W_FRAC * length), r["strip_aspect"], amax))
    width = length * aspect
    return Placement(float(c[0]), float(c[1]), angle % 180.0, length, width,
                     length * r["pad_frac"], width * PAD_W_FRAC)


def coverage(pts: np.ndarray, placements: list[Placement]) -> float:
    inside = np.zeros(len(pts), bool)
    for p in placements:
        a = np.radians(p.angle)
        rel = pts - [p.cx, p.cy]
        pu, pv = rel @ [np.cos(a), np.sin(a)], rel @ [-np.sin(a), np.cos(a)]
        inside |= (np.abs(pu) <= p.pad_len / 2) & (np.abs(pv) <= p.pad_w / 2)
    return float(inside.mean())


def _tiles(pts, along: float, n: int, cfg, cap, min_len) -> list[Placement]:
    """n strips perpendicular to `along`, stacked along it (each covers one slice of the wound)."""
    u = np.array([np.cos(np.radians(along)), np.sin(np.radians(along))])
    return [fit(q, along + 90, cfg, cap, min_len) for q in np.array_split(pts[np.argsort(pts @ u)], n)]


def plan(pts, wound_angle, arm_angle, cap, shape, cfg, arm_known: bool = True) -> tuple[list[Placement], str, float]:
    """Perpendicular-to-arm first; then aligned with wound; then tiles across the arm, stacked along it
    (N<=max_tiles); then tiles across the wound. Arm-relative tiles keep the angle stable when the wound
    is too big for one strip. With no arm axis, aligned goes first: "across the arm" would then just mean
    "across the wound", which blew long wounds up into frame-sized patches."""
    g = cfg["geometry"]
    min_len = g["min_len_frac"] * max(shape[:2])
    top = g["max_len_frac"] * max(shape[:2])
    cap = min(cap, top) if cap else top
    options = [("perpendicular", [fit(pts, arm_angle + 90, cfg, cap, min_len)]),
               ("aligned", [fit(pts, wound_angle, cfg, cap, min_len)])]
    if not arm_known:
        options.reverse()
    for n in range(2, g["max_tiles"] + 1):
        options.append((f"tile_{n}", _tiles(pts, arm_angle, n, cfg, cap, min_len)))
    if abs((wound_angle - arm_angle + 90) % 180 - 90) > 1:  # wound-relative tiles only if they differ
        for n in range(2, g["max_tiles"] + 1):
            options.append((f"tile_wound_{n}", _tiles(pts, wound_angle, n, cfg, cap, min_len)))
    best = max(((r, p, coverage(pts, p)) for r, p in options), key=lambda x: x[2])
    for rule, pl in options:
        cov = coverage(pts, pl)
        if cov >= g["min_coverage"]:
            return pl, rule, cov
    return best[1], best[0] + "_best_effort", best[2]
