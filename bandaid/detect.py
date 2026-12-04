"""Wound masks from the fine-tuned YOLO11n-seg model."""
from dataclasses import dataclass

import numpy as np


@dataclass
class Wound:
    mask: np.ndarray  # bool (H, W) at input resolution
    conf: float
    cls: str


def pick_device(want: str = "auto") -> str:
    if want != "auto":
        return want
    import torch
    return "0" if torch.cuda.is_available() else "cpu"


class Detector:
    def __init__(self, cfg: dict, device: str = "auto", conf: float | None = None):
        from ultralytics import YOLO
        self.model = YOLO(cfg["paths"]["yolo_weights"])
        d = cfg["detect"]
        self.conf = d["conf"] if conf is None else conf
        self.imgsz = d["imgsz"]
        self.device = pick_device(device if device != "auto" else d["device"])

    def __call__(self, img_bgr: np.ndarray, conf: float | None = None) -> list[Wound]:
        r = self.model.predict(img_bgr, imgsz=self.imgsz, conf=self.conf if conf is None else conf,
                               device=self.device, retina_masks=True, verbose=False)[0]
        if r.masks is None:
            return []
        masks = r.masks.data.cpu().numpy() > 0.5
        confs = r.boxes.conf.cpu().numpy()
        out = [Wound(m, float(c), r.names[int(k)])
               for m, c, k in zip(masks, confs, r.boxes.cls.cpu().numpy()) if m.sum() >= 20]
        return sorted(out, key=lambda w: -w.conf)
