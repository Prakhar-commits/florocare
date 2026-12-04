"""Pick detect.conf that maximises mask F1 on the VAL split; write it into config.yaml.
One val pass at a low conf, then read the mask F1-vs-confidence curve. (Sweeping `conf=` and reading
seg.mp/seg.mr does not work: ultralytics reports those at the curve's own max-F1 point, so every
conf below it gave identical P/R.)"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import yaml
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).parent.parent))
from bandaid.detect import pick_device  # noqa: E402


def main(cfg_path: str = "config.yaml") -> None:
    cfg = yaml.safe_load(open(cfg_path))
    model = YOLO(cfg["paths"]["yolo_weights"])
    data = str(Path(cfg["prep"]["out_dir"]) / "dataset.yaml")
    s = model.val(data=data, split="val", conf=0.01, iou=0.6, device=pick_device(cfg["detect"]["device"]),
                  verbose=False, plots=False).seg
    px, f1, p, r = s.px, s.f1_curve.mean(0), s.p_curve.mean(0), s.r_curve.mean(0)
    rows = [{"conf": float(c), "P": float(p[i]), "R": float(r[i]), "F1": float(f1[i])}
            for c in (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6) for i in [int(np.argmin(np.abs(px - c)))]]
    i = int(np.argmax(f1))
    best = {"conf": round(float(px[i]), 2), "P": float(p[i]), "R": float(r[i]), "F1": float(f1[i])}
    Path("evals/conf_sweep.json").write_text(json.dumps({"rows": rows, "best": best}, indent=1))
    txt = Path(cfg_path).read_text()
    Path(cfg_path).write_text(re.sub(r"(detect:\n  conf: )[0-9.]+", rf"\g<1>{best['conf']}", txt))
    print(json.dumps(best))


if __name__ == "__main__":
    main(*sys.argv[1:])
