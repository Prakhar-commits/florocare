"""Per-sample scoring. Everything is computed from the pipeline OUTPUT, independent of its internals."""
import cv2
import numpy as np

from bandaid import geometry as G
from bandaid.render import effect_radius


def poly(p: dict, which: str = "strip") -> np.ndarray:
    a = np.radians(p["angle"])
    u, v = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    L, W = (p["length"], p["width"]) if which == "strip" else (p["pad_len"], p["pad_w"])
    c = np.array([p["cx"], p["cy"]])
    return np.round([c + sx * L / 2 * u + sy * W / 2 * v for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]).astype(np.int32)


def raster(placements: list[dict], shape: tuple, which: str = "strip") -> np.ndarray:
    m = np.zeros(shape[:2], np.uint8)
    for p in placements:
        cv2.fillPoly(m, [poly(p, which)], 1)
    return m.astype(bool)


def dice_iou(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    i, s = (pred & gt).sum(), pred.sum() + gt.sum()
    return (2 * i / s if s else 1.0), (i / max((pred | gt).sum(), 1))


def e7_identical(img: np.ndarray, result: np.ndarray, placements: list[dict], cfg: dict) -> bool:
    """Pixels outside strip footprint dilated by the documented effect radius must be bit-identical."""
    if not placements:
        return bool(np.array_equal(img, result))
    r = effect_radius(cfg, img.shape)
    allowed = cv2.dilate(raster(placements, img.shape).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    return not bool(np.any(img != result, axis=2)[allowed == 0].any())


def angle_err(placements: list[dict], gt: np.ndarray, exp: float) -> float:
    """Error (deg) of the placement whose pad overlaps the GT most (nearest centre if none overlap)."""
    ys, xs = np.nonzero(gt)
    c = np.array([xs.mean(), ys.mean()])
    best = max(placements, key=lambda p: (raster([p], gt.shape, "pad") & gt).sum() - 1e-6 * np.hypot(p["cx"] - c[0], p["cy"] - c[1]))
    return float(abs((best["angle"] - exp + 90) % 180 - 90))


def score(sample, result, rep, cfg) -> dict:
    img, gt, pl = sample.img, sample.gt, rep.placements
    placed = rep.status == "PLACED"
    r = {"name": sample.name, "source": sample.source, "tags": sample.tags, "placed": placed,
         "e7_ok": e7_identical(img, result, pl, cfg), "timings_ms": rep.timings_ms, "n_placements": len(pl),
         "axis_source": rep.axis_source, "rule": rep.rule}
    if gt is not None:
        pred = np.any(rep.masks, axis=0) if placed else np.zeros(gt.shape, bool)
        r["dice"], r["iou"] = dice_iou(pred, gt)
        r["coverage_gt"] = float((raster(pl, gt.shape, "pad") & gt).sum() / max(gt.sum(), 1)) if placed else 0.0
        if placed and sample.exp_angle is not None:
            r["angle_err"] = angle_err(pl, gt, sample.exp_angle)
    if placed:
        strip = rep.alpha > 0.5 if rep.alpha is not None else raster(pl, img.shape)
        skin = G.skin_mask(img, cfg, gt)
        r["outside_skin"] = float((strip & ~skin).sum() / max(strip.sum(), 1))
    return r
