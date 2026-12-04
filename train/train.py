"""Fine-tune yolo11n-seg on the prepared single-class 'wound' set."""
import shutil
import sys
from pathlib import Path

import yaml
from ultralytics import YOLO


def main(cfg_path: str = "config.yaml") -> None:
    cfg = yaml.safe_load(open(cfg_path))
    t = cfg["train"]
    model = YOLO(t["base"])
    model.train(data=str(Path(cfg["prep"]["out_dir"]) / "dataset.yaml"), imgsz=t["imgsz"],
                epochs=t["epochs"], patience=t["patience"], degrees=t["degrees"],
                batch=t["batch"], device=0, workers=2, project="runs", name="wound",
                exist_ok=True, seed=0, plots=False)
    shutil.copy(model.trainer.best, cfg["paths"]["yolo_weights"])
    print("saved", cfg["paths"]["yolo_weights"])


if __name__ == "__main__":
    main(*sys.argv[1:])
