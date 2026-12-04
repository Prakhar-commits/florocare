"""Procedurally drawn band-aid (RGBA). No downloaded artwork, so no licensing issues."""
import cv2
import numpy as np

SS = 4  # supersampling factor
STRIP_RGB = (222, 186, 148)
PAD_RGB = (243, 238, 228)
EDGE_RGB = (196, 160, 122)


def _rounded(canvas: np.ndarray, x0: int, y0: int, x1: int, y1: int, r: int, val) -> None:
    cv2.rectangle(canvas, (x0 + r, y0), (x1 - r, y1), val, -1)
    cv2.rectangle(canvas, (x0, y0 + r), (x1, y1 - r), val, -1)
    for cx, cy in ((x0 + r, y0 + r), (x1 - r, y0 + r), (x0 + r, y1 - r), (x1 - r, y1 - r)):
        cv2.circle(canvas, (cx, cy), r, val, -1)


def make_bandaid(length: int, aspect: float = 0.32, pad_frac: float = 0.45) -> np.ndarray:
    """RGBA uint8 (H, W, 4), W=length, H=round(length*aspect). Long axis is horizontal."""
    w, h = max(int(length), 8), max(int(round(length * aspect)), 4)
    W, H = w * SS, h * SS
    img = np.zeros((H, W, 3), np.uint8)
    alpha = np.zeros((H, W), np.uint8)
    r = H // 2 - 1
    _rounded(alpha, 0, 0, W - 1, H - 1, r, 255)
    _rounded(img, 0, 0, W - 1, H - 1, r, EDGE_RGB)
    edge = max(SS, int(0.04 * H))
    _rounded(img, edge, edge, W - 1 - edge, H - 1 - edge, max(r - edge, 1), STRIP_RGB)
    pw, ph = int(W * pad_frac), int(H * 0.8)
    x0, y0 = (W - pw) // 2, (H - ph) // 2
    cv2.rectangle(img, (x0, y0), (x0 + pw, y0 + ph), PAD_RGB, -1)
    # breathing holes on the adhesive wings only (transparent), spaced on a grid
    step = max(int(H * 0.2), 2 * SS)
    for cx in list(range(r, x0 - step, step)) + list(range(x0 + pw + step, W - r, step)):
        for cy in range(step, H - step // 2, step):
            cv2.circle(alpha, (cx, cy), max(SS // 2 + 1, int(H * 0.04)), 0, -1)
    rgba = np.dstack([img[..., ::-1], alpha])  # store as BGR + A for OpenCV pipeline
    return cv2.resize(rgba, (w, h), interpolation=cv2.INTER_AREA)


def pad_extent(length: int, aspect: float, pad_frac: float) -> tuple[float, float]:
    """(pad_length, pad_width) in px for a strip of this length."""
    return length * pad_frac, length * aspect * 0.8
