"""Pick one example per variance row (+ worst failure), re-run the pipeline, save compare images."""
import json
from pathlib import Path

import cv2

from bandaid.pipeline import Pipeline, load_config
from bandaid.viz import compare
from evals import data
from evals.make_variants import all_variants

VNAMES = {"V1": "Wound type", "V2": "Wound size", "V3": "Wound direction", "V4": "Arm direction in frame",
          "V5": "Body part", "V6": "Lighting", "V7": "Skin tone", "V8": "Distance", "V9": "Blur / noise / JPEG",
          "V10": "Several wounds", "V11": "Distractors (tattoo, watch...)", "V12": "No wound (negative)",
          "V13": "Partly hidden", "V14": "Resolution"}
OUT = Path("report/gallery")


def _base(r: dict) -> str:
    return r.get("meta", {}).get("base") or r["name"]


def pick(recs: list[dict], vid: str, used: set | None = None) -> dict | None:
    rows = [r for r in recs if vid in r["tags"] and not (vid == "V10" and r["tags"][vid] != "multi")]
    if not rows:
        return None
    if vid in ("V11", "V12"):
        rows.sort(key=lambda r: (r["placed"], r["name"]))  # show a correct rejection if one exists
    else:
        rows.sort(key=lambda r: (-r["placed"], -r.get("coverage_gt", 0.0), r["name"]))
    used = used if used is not None else set()
    best = next((r for r in rows if _base(r) not in used and r["placed"] == rows[0]["placed"]), rows[0])  # prefer a base image not shown yet
    used.add(_base(best))
    return best


def build() -> list[dict]:
    cfg = load_config()
    recs = json.loads(Path("evals/records.json").read_text())
    gold, negs = data.golden(), data.negatives()
    have_split = (Path(cfg["prep"]["out_dir"]) / "manifest.json").exists()
    tpos, tneg = data.test_split(cfg) if have_split else ([], [])
    samples = {s.name: s for s in gold + negs + tpos + tneg + [v for g in gold for v in all_variants(g)]}
    pipe = Pipeline(cfg)
    OUT.mkdir(parents=True, exist_ok=True)
    used: set = set()
    chosen = {vid: pick(recs, vid, used) for vid in VNAMES}
    # honest failure case: worst placed-or-missed golden/variant wound sample by coverage
    pos = [r for r in recs if "coverage_gt" in r and r["source"] in ("golden", "variant")]
    chosen["FAIL"] = min(pos, key=lambda r: (r["coverage_gt"], r["name"])) if pos else None
    chosen["EASY"] = max(pos, key=lambda r: (r["coverage_gt"], r.get("dice", 0), r["name"])) if pos else None
    ex = []
    for vid, r in chosen.items():
        if r is None:
            ex.append({"vid": vid, "name": None})
            continue
        s = samples.get(r["name"])
        if s is None:  # record from a test split that is not on this machine
            ex.append({"vid": vid, "name": None})
            continue
        res, rep = pipe.run(s.img)
        level = s.tags.get(vid, "")
        cv2.imwrite(str(OUT / f"{vid}.jpg"), compare(s.img, res, rep, s.name), [cv2.IMWRITE_JPEG_QUALITY, 90])
        ex.append({"vid": vid, "name": s.name, "level": level, "status": rep.status,
                   "coverage": r.get("coverage_gt"), "ms": rep.timings_ms["total"], "file": f"gallery/{vid}.jpg"})
    Path("report/examples.json").write_text(json.dumps(ex, indent=1))
    return ex


if __name__ == "__main__":
    build()
