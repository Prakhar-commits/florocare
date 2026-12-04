"""Warp + lighting match + soft shadow + feathered alpha blend. Touches only the footprint."""
import math

import cv2
import numpy as np

from .asset import make_bandaid
from .geometry import Placement


def shadow_px(cfg: dict, shape: tuple) -> float:
    return cfg["render"]["shadow_offset"] * max(1.0, max(shape[:2]) / 640.0)


def effect_radius(cfg: dict, shape: tuple) -> int:
    """Max distance from the strip outline that render() may modify (used by E7)."""
    s = shadow_px(cfg, shape)
    return int(math.ceil(s + 3 * s + 3 * cfg["render"]["feather"] + 3))


def _corners(p: Placement) -> np.ndarray:
    a = math.radians(p.angle)
    u, v = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    c = np.array([p.cx, p.cy])
    return np.array([c + sx * p.length / 2 * u + sy * p.width / 2 * v
                     for sx in (-1, 1) for sy in (-1, 1)])


def _warp_asset(p: Placement, cfg: dict, roi: tuple) -> tuple[np.ndarray, np.ndarray]:
    """Premultiplied warp of the asset into the ROI -> (bgr float32, alpha float32)."""
    x0, y0, x1, y1 = roi
    r = cfg["render"]
    asset = make_bandaid(int(round(p.length)), p.width / p.length, r["pad_frac"])
    h, w = asset.shape[:2]
    a = asset[..., 3:4].astype(np.float32) / 255.0
    pre = np.concatenate([asset[..., :3].astype(np.float32) * a, a], 2)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), -p.angle, 1.0)
    M[:, 2] += (p.cx - x0 - w / 2, p.cy - y0 - h / 2)
    wr = cv2.warpAffine(pre, M, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR)
    al = np.clip(wr[..., 3], 0, 1)
    return wr[..., :3] / np.maximum(al[..., None], 1e-4), al


def _light(img: np.ndarray, wound: np.ndarray | None, roi: tuple, al: np.ndarray, cfg: dict):
    """(ratio map under strip, unit vector toward the light), computed on a <=192px copy for speed."""
    x0, y0, x1, y1 = roi
    H, W = img.shape[:2]
    f = min(1.0, 192.0 / max(H, W))
    sm = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    sh, sw = sm.shape
    if wound is not None and wound.any():
        wm = cv2.resize(wound.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST)
        k = max(3, int(0.04 * max(sh, sw))) | 1
        sm = cv2.inpaint(sm, cv2.dilate(wm, np.ones((k, k), np.uint8)), 3, cv2.INPAINT_TELEA)
    blur = cv2.GaussianBlur(sm.astype(np.float32), (0, 0), max(1.5, 0.08 * max(sh, sw)))
    lum = cv2.resize(blur, (W, H))[y0:y1, x0:x1]
    sel = al > 0.5
    ratio = np.ones(al.shape, np.float32)
    if sel.any():
        ratio = np.clip(1 + 0.8 * (lum / max(float(lum[sel].mean()), 1.0) - 1), 0.75, 1.25)
    big = cv2.GaussianBlur(sm.astype(np.float32), (0, 0), 0.15 * max(sh, sw))
    cy, cx = min(int((y0 + y1) / 2 * f), sh - 1), min(int((x0 + x1) / 2 * f), sw - 1)
    gx = float(cv2.Sobel(big, cv2.CV_32F, 1, 0, ksize=5)[cy, cx])
    gy = float(cv2.Sobel(big, cv2.CV_32F, 0, 1, ksize=5)[cy, cx])
    n = math.hypot(gx, gy)
    return ratio, (np.array([gx, gy]) / n if n > 1e-3 else np.array([-0.7, -0.7]))


def render(img: np.ndarray, placements: list[Placement], cfg: dict, wound: np.ndarray | None = None,
           clip: np.ndarray | None = None, return_alpha: bool = False):
    """Composite the strips. `clip` (arm silhouette): the strip wraps round the limb, so the part
    beyond the silhouette is hidden. Returns out, or (out, alpha) when return_alpha."""
    H, W = img.shape[:2]
    out = img.copy()
    alpha = np.zeros((H, W), np.float32)
    r = cfg["render"]
    rad = effect_radius(cfg, img.shape)
    s_off = shadow_px(cfg, img.shape)
    for p in placements:
        c = _corners(p)
        x0, y0 = np.maximum(np.floor(c.min(0)) - rad, 0).astype(int)
        x1, y1 = np.minimum(np.ceil(c.max(0)) + rad, [W, H]).astype(int)
        if x1 <= x0 or y1 <= y0:
            continue
        roi = (x0, y0, x1, y1)
        color, al = _warp_asset(p, cfg, roi)
        if clip is not None:
            al = al * clip[y0:y1, x0:x1].astype(np.float32)
        al = cv2.GaussianBlur(al, (0, 0), r["feather"]) if r["feather"] > 0 else al
        alpha[y0:y1, x0:x1] = np.maximum(alpha[y0:y1, x0:x1], al)
        ratio, to_light = _light(out, wound, roi, al, cfg)
        shift = -to_light * s_off  # shadow falls away from the light
        T = np.float32([[1, 0, shift[0]], [0, 1, shift[1]]])
        sh = cv2.warpAffine(al, T, (x1 - x0, y1 - y0))
        sh = cv2.GaussianBlur(sh, (0, 0), s_off)
        base = out[y0:y1, x0:x1].astype(np.float32)
        base *= (1 - r["shadow_strength"] * sh * (1 - al))[..., None]
        new = base * (1 - al[..., None]) + np.clip(color * ratio[..., None], 0, 255) * al[..., None]
        changed = (al > 0) | (sh > 1e-3)
        crop = out[y0:y1, x0:x1]
        crop[changed] = np.clip(new[changed] + 0.5, 0, 255).astype(np.uint8)
    return (out, alpha) if return_alpha else out
