"""Side-by-side comparison image: original | detection overlay | result, with caption bars."""
import cv2
import numpy as np

from . import DISCLAIMER
from .pipeline import PlacementReport

BAR = (30, 30, 30)


def overlay(img: np.ndarray, rep: PlacementReport) -> np.ndarray:
    out = img.copy()
    for m, w in zip(rep.masks, rep.wounds):
        tint = np.zeros_like(out); tint[m] = (0, 0, 255)
        out = cv2.addWeighted(out, 1.0, tint, 0.45, 0)
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cs, -1, (0, 255, 0), max(1, img.shape[1] // 300))
        x, y = w["box"][:2]
        cv2.putText(out, f"{w['conf']:.2f}", (x, max(y - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX,
                    max(0.4, img.shape[1] / 1200), (0, 255, 0), 1, cv2.LINE_AA)
    return out


def bar(width: int, text: str, scale: float = 0.55, h: int = 30) -> np.ndarray:
    b = np.full((h, width, 3), BAR, np.uint8)
    cv2.putText(b, text, (8, h - 10), cv2.FONT_HERSHEY_SIMPLEX, scale, (235, 235, 235), 1, cv2.LINE_AA)
    return b


def caption_text(rep: PlacementReport, name: str = "") -> str:
    if rep.status == "NO_WOUND":
        return f"{name} NO_WOUND - image unchanged | {rep.timings_ms.get('total', 0):.0f} ms"
    conf = max(w["conf"] for w in rep.wounds)
    return (f"{name} PLACED | conf {conf:.2f} | axis {rep.axis_source} | rule {rep.rule} | "
            f"coverage {rep.coverage:.2f} | {rep.timings_ms['total']:.0f} ms")


def with_disclaimer(img: np.ndarray) -> np.ndarray:
    return np.vstack([img, bar(img.shape[1], DISCLAIMER, 0.45, 24)])


def compare(img: np.ndarray, result: np.ndarray, rep: PlacementReport, name: str = "",
            height: int = 480) -> np.ndarray:
    s = height / img.shape[0]
    size = (max(int(img.shape[1] * s), 1), height)
    panels = [cv2.resize(p, size, interpolation=cv2.INTER_AREA) for p in (img, overlay(img, rep), result)]
    row = np.hstack(panels)
    return with_disclaimer(np.vstack([bar(row.shape[1], caption_text(rep, name)), row]))
