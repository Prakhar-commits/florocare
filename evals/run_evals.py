"""python -m evals.run_evals --all  -> evals/results.json + results.csv + records.json"""
import argparse
import csv
import json
import statistics as st
import time
from pathlib import Path

import numpy as np

from bandaid.pipeline import Pipeline, load_config

from . import data
from .make_variants import all_variants, resize_long
from .metrics import score

OUT = Path("evals")


def p(vals, q):
    return float(np.percentile(vals, q)) if len(vals) else float("nan")


def e1(cfg, pipe):
    m = pipe.detector.model.val(data=str(Path(cfg["prep"]["out_dir"]) / "dataset.yaml"), split="test",
                                imgsz=cfg["detect"]["imgsz"], device=pipe.detector.device, verbose=False, plots=False)
    s = m.seg
    return {"mask_mAP50": float(s.map50), "mask_mAP50_95": float(s.map), "mask_precision": float(s.mp), "mask_recall": float(s.mr)}


def carried_e1(out: Path) -> dict | None:
    """E1 depends only on the weights; without the test split keep the last full run's value, flagged."""
    prev = out / "results.json"
    e = json.loads(prev.read_text()).get("E1") if prev.exists() else None
    return None if e is None else {**e, "carried_over": True}


def run(pipe, cfg, samples):
    recs = []
    for s in samples:
        result, rep = pipe.run(s.img)
        r = score(s, result, rep, cfg)
        r["meta"] = {k: v for k, v in s.meta.items() if k in ("rot", "scale", "base")}
        r["_pl"] = rep.placements
        recs.append(r)
    return recs


def e8(pipe, cfg, goldens, base):
    """Metamorphic: rotate by theta -> angle shifts by theta; scale by s -> strip length scales by s."""
    byname = {r["name"]: r for r in base}
    rows = []
    for g in goldens:
        b = byname[g.name]
        if not b["placed"]:
            continue
        from .make_variants import rotate, scale
        for kind, vs in (("rot", [rotate(g, d, "V3") for d in (15, 45, 90)]), ("scale", [scale(g, f, "V8") for f in (0.5, 2.0)])):
            for v in vs:
                res, rep = pipe.run(v.img)
                ok = False
                if rep.status == "PLACED":
                    p0, p1 = b["_pl"][0], rep.placements[0]
                    if kind == "rot":
                        ok = abs((p1["angle"] - p0["angle"] - v.meta["rot"] + 90) % 180 - 90) <= cfg["thresholds"]["E8_rot_tol"]
                    else:
                        ok = abs(p1["length"] / (p0["length"] * v.meta["scale"]) - 1) <= cfg["thresholds"]["E8_scale_tol"]
                rows.append({"name": v.name, "kind": kind, "ok": bool(ok), "tags": v.tags})
    return rows


def e9(cfg, golden_samples, device):
    pipe = Pipeline(cfg, device)
    imgs = [resize_long(s.img, 640) for s in golden_samples] * 3
    pipe.run(imgs[0])
    t = [pipe.run(i)[1].timings_ms for i in imgs]
    return {k: {"p50": p([x[k] for x in t], 50), "p95": p([x[k] for x in t], 95)} for k in ("detect", "geometry", "render", "total")}


def agg(recs, cfg):
    th = cfg["thresholds"]
    g = [r for r in recs if r["source"] == "golden"]
    out = {}
    out["E2"] = {"dice_mean": st.mean(r["dice"] for r in g), "iou_mean": st.mean(r["iou"] for r in g), "n": len(g)}
    neg = [r for r in recs if r["source"] == "negative"]
    out["E3"] = {"false_alarm_rate": sum(r["placed"] for r in neg) / max(len(neg), 1), "n": len(neg)}
    out["E4"] = {"frac_cov_ge_0.95": sum(r["coverage_gt"] >= th["E4_cov"] for r in g) / len(g), "mean_cov": st.mean(r["coverage_gt"] for r in g), "n": len(g)}
    ae = [r["angle_err"] for r in g if "angle_err" in r]
    out["E5"] = {"frac_within": sum(a <= th["E5_deg"] for a in ae) / max(len(ae), 1), "median_err": float(np.median(ae)) if ae else None, "n": len(ae)}
    pl = [r for r in recs if r["placed"]]
    out["E6"] = {"mean_outside_skin": st.mean(r["outside_skin"] for r in pl), "n": len(pl)}
    out["E7"] = {"frac_identical": sum(r["e7_ok"] for r in recs) / len(recs), "n": len(recs)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--skip-cpu", action="store_true")
    ap.add_argument("--out", default=str(OUT), help="where to write results (default: evals/)")
    a = ap.parse_args()
    cfg = load_config(a.config)
    t0 = time.time()
    pipe = Pipeline(cfg)
    gold, negs = data.golden(), data.negatives()
    have_split = (Path(cfg["prep"]["out_dir"]) / "manifest.json").exists()
    if not have_split:
        print(f"note: {cfg['prep']['out_dir']} not found (needs the Roboflow fetch, see README) -> E1 and the test split are skipped")
    tpos, tneg = data.test_split(cfg) if have_split else ([], [])
    variants = [v for s in gold for v in all_variants(s)]
    recs = run(pipe, cfg, gold + negs + tpos + tneg + variants)
    res = {"E1": e1(cfg, pipe) if have_split else carried_e1(Path(a.out)), **agg(recs, cfg)}
    base = [r for r in recs if r["source"] == "golden"]
    e8r = e8(pipe, cfg, gold, base)
    res["E8"] = {"frac_ok": sum(r["ok"] for r in e8r) / max(len(e8r), 1), "n": len(e8r),
                 "rot_ok": sum(r["ok"] for r in e8r if r["kind"] == "rot") / max(sum(r["kind"] == "rot" for r in e8r), 1),
                 "scale_ok": sum(r["ok"] for r in e8r if r["kind"] == "scale") / max(sum(r["kind"] == "scale" for r in e8r), 1)}
    import torch
    res["E9"] = {"cpu": e9(cfg, gold, "cpu")} if not a.skip_cpu else {}
    if torch.cuda.is_available():
        res["E9"]["gpu"] = e9(cfg, gold, "0")
    res["meta"] = {"seconds": time.time() - t0, "n_records": len(recs), "n_golden": len(gold), "n_neg": len(negs),
                   "n_test_pos": len(tpos), "n_test_neg": len(tneg), "n_variants": len(variants)}
    for r in recs:
        r.pop("_pl", None)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=1))
    (out / "records.json").write_text(json.dumps(recs, indent=1, default=float))
    (out / "e8_records.json").write_text(json.dumps(e8r, indent=1))
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["eval", "metric", "value"])
        for e, d in res.items():
            for k, v in (d.items() if isinstance(d, dict) else []):
                w.writerow([e, k, json.dumps(v) if isinstance(v, dict) else v])
    print(json.dumps({k: v for k, v in res.items() if k != "E9"}, indent=1))


if __name__ == "__main__":
    main()
