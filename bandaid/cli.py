"""python -m bandaid.cli photo.jpg [more.jpg ...] -o out/"""
import utils.clients
import utils.http_session
import utils.transport
import utils.session
import argparse
import json
from pathlib import Path

import cv2

from .pipeline import Pipeline, load_config
from .viz import compare, with_disclaimer


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Find a wound and place a band-aid on it. Demo only - not a medical device.")
    ap.add_argument("images", nargs="+")
    ap.add_argument("-o", "--out", default=None)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--save-result", action="store_true", help="also save the band-aid image alone (+ disclaimer strip)")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    out = Path(a.out or cfg["paths"]["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    pipe = Pipeline(cfg, a.device)
    for p in a.images:
        img, result, rep = pipe.run_path(p)
        name = Path(p).stem
        cv2.imwrite(str(out / f"{name}_compare.jpg"), compare(img, result, rep, name))
        (out / f"{name}.json").write_text(json.dumps(rep.to_dict(), indent=1))
        if a.save_result:
            cv2.imwrite(str(out / f"{name}_result.png"), with_disclaimer(result))
        print(f"{name}: {rep.status} coverage={rep.coverage} axis={rep.axis_source} rule={rep.rule} "
              f"{rep.timings_ms['total']:.0f} ms -> {out / (name + '_compare.jpg')}")


if __name__ == "__main__":
    main()
