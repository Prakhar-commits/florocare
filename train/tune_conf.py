"""Pick detect.conf that maximises mask F1 on the VAL split; write it into config.yaml."""
import json
import re
import sys
from pathlib import Path

import yaml
from ultralytics import YOLO


def main(cfg_path: str = "config.yaml") -> None:
    cfg = yaml.safe_load(open(cfg_path))
    model = YOLO(cfg["paths"]["yolo_weights"])
    data = str(Path(cfg["prep"]["out_dir"]) / "dataset.yaml")
    rows = []
    for c in (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6):
        s = model.val(data=data, split="val", conf=c, iou=0.6, device=0, verbose=False, plots=False).seg
        p, r = float(s.mp), float(s.mr)
        rows.append({"conf": c, "P": p, "R": r, "F1": 2 * p * r / max(p + r, 1e-9)})
    best = max(rows, key=lambda x: x["F1"])
    Path("evals/conf_sweep.json").write_text(json.dumps({"rows": rows, "best": best}, indent=1))
    txt = Path(cfg_path).read_text()
    Path(cfg_path).write_text(re.sub(r"(detect:\n  conf: )[0-9.]+", rf"\g<1>{best['conf']}", txt))
    print(json.dumps(best))


if __name__ == "__main__":
    main(*sys.argv[1:])
