"""run(image) -> (result_img, PlacementReport). No wound => input returned unchanged."""
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import yaml

from . import DISCLAIMER
from . import geometry as G
from .detect import Detector
from .pose import ArmPose
from .render import render
from .skin import ring_skin_frac, silhouette

MAX_PTS = 4000
MAX_WOUNDS = 5


@dataclass
class PlacementReport:
    status: str = "NO_WOUND"                 # PLACED | NO_WOUND
    image_size: tuple = (0, 0)               # (w, h)
    wounds: list = field(default_factory=list)       # dicts: box, conf, area_frac, angle, extent
    placements: list = field(default_factory=list)   # dicts of geometry.Placement
    axis_source: str | None = None
    arm_angle: float | None = None
    rule: str | None = None
    coverage: float | None = None
    timings_ms: dict = field(default_factory=dict)
    disclaimer: str = DISCLAIMER
    masks: list = field(default_factory=list, repr=False)  # not serialised
    alpha: object = field(default=None, repr=False)        # rendered band-aid alpha (not serialised)

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("masks"); d.pop("alpha")
        return d


def load_config(path: str | Path = "config.yaml") -> dict:
    return yaml.safe_load(open(path))


class Pipeline:
    def __init__(self, cfg: dict | None = None, device: str = "auto", use_pose: bool = True):
        self.cfg = cfg or load_config()
        self.detector = Detector(self.cfg, device)
        self.pose = ArmPose(self.cfg["paths"]["pose_model"], self.cfg["geometry"]["pose_vis"]) if use_pose else None

    def run(self, img: np.ndarray, conf: float | None = None) -> tuple[np.ndarray, PlacementReport]:
        t0 = time.perf_counter()
        h, w = img.shape[:2]
        rep = PlacementReport(image_size=(w, h))
        wounds = [w for w in self.detector(img, conf)
                  if ring_skin_frac(w.mask, img, self.cfg) >= self.cfg["detect"]["min_ring_skin"]][:MAX_WOUNDS]
        t1 = time.perf_counter()
        rep.timings_ms["detect"] = (t1 - t0) * 1e3
        if not wounds:
            rep.timings_ms.update(geometry=0.0, render=0.0, total=(time.perf_counter() - t0) * 1e3)
            return img.copy(), rep
        union = np.any([x.mask for x in wounds], axis=0)
        placements, covs, ws, clip = self._geometry(img, wounds, union, rep)
        t2 = time.perf_counter()
        result, rep.alpha = render(img, placements, self.cfg, union, clip, return_alpha=True)
        t3 = time.perf_counter()
        rep.status, rep.masks = "PLACED", [x.mask for x in wounds]
        rep.placements = [asdict(p) for p in placements]
        rep.coverage = float(np.average(covs, weights=ws))
        rep.timings_ms.update(geometry=(t2 - t1) * 1e3, render=(t3 - t2) * 1e3, total=(t3 - t0) * 1e3)
        return result, rep

    def _geometry(self, img, wounds, union, rep):
        skin = G.skin_mask(img, self.cfg, union)
        segs = self.pose.segments(img) if self.pose else []
        big = wounds[int(np.argmax([x.mask.sum() for x in wounds]))]
        c0, ang0, _ = G.wound_rect(big.mask)
        arm_ang, rep.axis_source = G.arm_axis(c0, ang0, skin, segs)
        aw = None if rep.axis_source == "wound_axis" else G.arm_width(c0, arm_ang, skin)
        cap = aw * self.cfg["geometry"]["arm_width_cap"] if aw else None
        rep.arm_angle = arm_ang
        placements, covs, ws, rules = [], [], [], []
        for x in wounds:
            (cx, cy), ang, ext = G.wound_rect(x.mask)
            ys, xs = np.nonzero(x.mask)
            pts = np.stack([xs, ys], 1).astype(np.float32)[:: max(len(xs) // MAX_PTS, 1)]
            pl, rule, cov = G.plan(pts, ang, arm_ang, cap, img.shape, self.cfg, rep.axis_source != "wound_axis")
            placements += pl; covs.append(cov); ws.append(len(pts)); rules.append(rule)
            rep.wounds.append({"box": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
                               "conf": x.conf, "area_frac": float(x.mask.mean()), "angle": ang,
                               "extent": [float(ext[0]), float(ext[1])]})
        rep.rule = rules[0] if len(set(rules)) == 1 else "mixed:" + ",".join(rules)
        clip = silhouette(skin) if rep.axis_source in ("pose", "skin_pca") else None
        return placements, covs, ws, clip

    def run_path(self, path: str):
        import cv2
        img = cv2.imread(str(path))
        if img is None:
            raise FileNotFoundError(path)
        return img, *self.run(img)
