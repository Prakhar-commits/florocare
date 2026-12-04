"""Synthetic variance generator (plan section 5). Transforms are known, so ground truth follows."""
from dataclasses import dataclass, field, replace

import cv2
import numpy as np


@dataclass
class Sample:
    name: str
    img: np.ndarray
    gt: np.ndarray | None = None          # union wound mask (bool) or None
    exp_angle: float | None = None        # expected band-aid angle (deg, [0,180))
    tags: dict = field(default_factory=dict)   # {"V3": "45deg", ...}
    source: str = "golden"                # golden | test | negative | variant
    meta: dict = field(default_factory=dict)


def _geo(s: Sample, M: np.ndarray, size: tuple, dang: float, tag: tuple, fill=(128, 128, 128)) -> Sample:
    img = cv2.warpAffine(s.img, M, size, flags=cv2.INTER_AREA if M[0, 0] < 1 else cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=fill)
    gt = None if s.gt is None else cv2.warpAffine(s.gt.astype(np.uint8), M, size, flags=cv2.INTER_NEAREST).astype(bool)
    exp = None if s.exp_angle is None else (s.exp_angle + dang) % 180
    return replace(s, name=f"{s.name}_{tag[0]}_{tag[1]}", img=img, gt=gt, exp_angle=exp,
                   tags={tag[0]: tag[1]}, source="variant", meta={**s.meta, "base": s.name, "op": tag})


def rotate(s: Sample, deg: float, vid: str = "V3") -> Sample:
    h, w = s.img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), -deg, 1.0)  # +deg = clockwise (matches image-coord angles)
    c, sn = abs(M[0, 0]), abs(M[0, 1])
    W, H = int(h * sn + w * c), int(h * c + w * sn)
    M[:, 2] += (W / 2 - w / 2, H / 2 - h / 2)
    out = _geo(s, M, (W, H), deg, (vid, f"{int(deg)}deg"))
    out.meta["rot"] = deg
    if vid == "V3":
        out.tags["V4"] = out.tags["V3"]  # same transform also varies arm direction in frame
    return out


def scale(s: Sample, f: float, vid: str = "V8") -> Sample:
    h, w = s.img.shape[:2]
    out = _geo(s, np.float32([[f, 0, 0], [0, f, 0]]), (int(round(w * f)), int(round(h * f))), 0, (vid, f"x{f}"))
    out.meta["scale"] = f
    return out


def crop_close(s: Sample, margin: float = 3.0) -> Sample | None:
    if s.gt is None or not s.gt.any():
        return None
    ys, xs = np.nonzero(s.gt)
    cx, cy, half = xs.mean(), ys.mean(), margin * max(np.ptp(xs), np.ptp(ys), 20) / 2
    h, w = s.img.shape[:2]
    x0, y0, x1, y1 = [int(v) for v in (max(cx - half, 0), max(cy - half, 0), min(cx + half, w), min(cy + half, h))]
    return replace(s, name=f"{s.name}_V8_close", img=s.img[y0:y1, x0:x1], gt=s.gt[y0:y1, x0:x1],
                   tags={"V8": "close"}, source="variant", meta={**s.meta, "base": s.name})


def occlude(s: Sample, frac: float = 0.4) -> Sample | None:
    """V13: a fabric-coloured patch (soft edge) hides `frac` of the largest wound along its longer image axis,
    like a sleeve edge or a finger resting on it. GT becomes the still-visible part."""
    if s.gt is None or not s.gt.any():
        return None
    _, lbl, st, _ = cv2.connectedComponentsWithStats(s.gt.astype(np.uint8))
    ys, xs = np.nonzero(lbl == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])))  # largest wound only
    (a0, a1), (b0, b1) = ((xs.min(), xs.max()), (ys.min(), ys.max()))
    if np.ptp(ys) > np.ptp(xs):
        (a0, a1), (b0, b1) = (b0, b1), (a0, a1)
    m0, m1 = 0.3 * (a1 - a0 + 1), 0.3 * (b1 - b0 + 1)  # patch overhangs the wound by 30%
    box = [int(a0 - m0), int(a0 + frac * (a1 - a0)), int(b0 - m1), int(b1 + m1)]  # (along) start, cut, (across) lo, hi
    h, w = s.gt.shape
    hide = np.zeros((h, w), np.float32)
    lo_a, hi_a, lo_b, hi_b = max(box[0], 0), box[1], max(box[2], 0), box[3]
    if np.ptp(ys) > np.ptp(xs):
        hide[lo_a:hi_a, lo_b:hi_b] = 1.0
    else:
        hide[lo_b:hi_b, lo_a:hi_a] = 1.0
    hide = cv2.GaussianBlur(hide, (0, 0), 2.0)[..., None]
    fabric = np.full_like(s.img, (90, 50, 25))  # dark-blue fabric (BGR)
    img = (s.img * (1 - hide) + fabric * hide).astype(np.uint8)
    return replace(s, name=f"{s.name}_V13_cover40", img=img, gt=s.gt & (hide[..., 0] < 0.5),
                   tags={"V13": "cover40"}, source="variant", meta={**s.meta, "base": s.name})


def photometric(s: Sample, vid: str, level: str, fn) -> Sample:
    return replace(s, name=f"{s.name}_{vid}_{level}", img=np.clip(fn(s.img.astype(np.float32)), 0, 255).astype(np.uint8),
                   tags={vid: level}, source="variant", meta={**s.meta, "base": s.name})


def _gain(g):  # BGR gains
    return lambda x: x * np.array(g, np.float32)


def _side_shadow(x):
    w = x.shape[1]
    return x * np.linspace(1.0, 0.35, w, dtype=np.float32)[None, :, None]


def _motion(x, k=9):
    ker = np.zeros((k, k), np.float32); ker[k // 2] = 1.0 / k
    return cv2.filter2D(x, -1, ker)


def _jpeg(x, q=30):
    _, b = cv2.imencode(".jpg", x.astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(b, 1).astype(np.float32)


def photometric_variants(s: Sample) -> list[Sample]:
    rng = np.random.default_rng(0)
    L = [("V6", "dim", lambda x: x * 0.5), ("V6", "bright", lambda x: x * 1.4 + 10), ("V6", "side_shadow", _side_shadow),
         ("V6", "warm", _gain((0.85, 1.0, 1.15))), ("V6", "cool", _gain((1.15, 1.0, 0.85))),
         ("V9", "motion_k9", _motion), ("V9", "gauss_s10", lambda x: cv2.GaussianBlur(x, (0, 0), 10)),
         ("V9", "noise_s15", lambda x: x + rng.normal(0, 15, x.shape).astype(np.float32)), ("V9", "jpeg_q30", _jpeg)]
    return [photometric(s, *a) for a in L]


def resolution_variants(s: Sample) -> list[Sample]:
    out = []
    for name, side in (("480p", 480), ("1080p", 1080), ("4K", 2160)):
        f = side / max(s.img.shape[:2])
        v = scale(s, f, "V14")
        out.append(replace(v, name=f"{s.name}_V14_{name}", tags={"V14": name}))
    return out


def all_variants(s: Sample) -> list[Sample]:
    out = [rotate(s, d, "V3") for d in (15, 45, 90)] + [scale(s, f, "V8") for f in (0.5, 2.0)]
    out += photometric_variants(s) + resolution_variants(s)
    extra = [crop_close(s), occlude(s)]
    return out + [v for v in extra if v is not None]


def resize_long(img: np.ndarray, side: int) -> np.ndarray:
    f = side / max(img.shape[:2])
    return cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_LINEAR)
