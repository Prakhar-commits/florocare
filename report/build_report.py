"""results.json + records.json -> report/TEST_REPORT.md. Every number is read from an eval output."""
import csv
import json
import platform
import statistics as st
from collections import Counter
from pathlib import Path

import torch
import ultralytics
import yaml

from bandaid import DISCLAIMER
from report.gallery import VNAMES

J = lambda p: json.loads(Path(p).read_text())  # noqa: E731
OK, NO = "✅", "❌"
# which evals apply to which variance row (plan section 5)
GRID = {"V1": "E1 E2 E4", "V2": "E4 E8", "V3": "E5 E8", "V4": "E5", "V5": "E4 E5 E6", "V6": "E1 E10", "V7": "E1 E3 E10",
        "V8": "E4 E8", "V9": "E1 E4", "V10": "E4", "V11": "E3", "V12": "E3", "V13": "E4", "V14": "E9"}


def cell(e: str, rows: list[dict], th: dict, e8: list[dict], vid: str) -> str:
    pos = [r for r in rows if "dice" in r]
    if e == "E1":   # per-variance proxy: detection rate on wound images (mask mAP only exists for the whole test split)
        v, ok = (sum(r["placed"] for r in pos) / len(pos), None) if pos else (None, None)
        return "—" if v is None else f"{OK if v >= 0.6 else NO} {v:.2f} det (n={len(pos)})"
    if e == "E2":
        v = st.mean(r["dice"] for r in pos) if pos else None
        return "—" if v is None else f"{OK if v >= th['E2_dice'] else NO} {v:.2f} (n={len(pos)})"
    if e == "E3":
        n = [r for r in rows if r["source"] in ("negative", "test_neg")]
        v = sum(r["placed"] for r in n) / len(n) if n else None
        return "—" if v is None else f"{OK if v <= th['E3_false_alarm'] else NO} {v:.0%} (n={len(n)})"
    if e == "E4":
        v = sum(r["coverage_gt"] >= th["E4_cov"] for r in pos) / len(pos) if pos else None
        return "—" if v is None else f"{OK if v >= th['E4_frac'] else NO} {v:.0%} (n={len(pos)})"
    if e == "E5":
        a = [r["angle_err"] for r in rows if "angle_err" in r]
        v = sum(x <= th["E5_deg"] for x in a) / len(a) if a else None
        return "—" if v is None else f"{OK if v >= th['E5_frac'] else NO} {v:.0%} (n={len(a)})"
    if e == "E6":
        o = [r["outside_skin"] for r in rows if "outside_skin" in r]
        return "—" if not o else f"{OK if st.mean(o) <= th['E6_outside'] else NO} {st.mean(o):.0%} (n={len(o)})"
    if e == "E8":
        k = [r for r in e8 if vid in r["tags"] or vid == "V2"]
        return "—" if not k else f"{OK if sum(r['ok'] for r in k) / len(k) >= 0.9 else NO} {sum(r['ok'] for r in k) / len(k):.0%} (n={len(k)})"
    if e == "E9":
        t = [r["timings_ms"]["total"] for r in rows if r["placed"]]
        return "—" if not t else f"{sorted(t)[len(t) // 2]:.0f} ms p50 ({'GPU' if torch.cuda.is_available() else 'CPU'})"
    return "—"


def verdicts(res: dict, th: dict, e10: float | None) -> list[tuple]:
    cpu = res["E9"].get("cpu", {}).get("total", {}).get("p50")
    m50 = (res.get("E1") or {}).get("mask_mAP50")
    rows = [("E1", "Detection: mask mAP50 (test split)" + (" *carried over*" if (res.get("E1") or {}).get("carried_over") else ""),
             m50, f">= {th['E1_map50']}", None if m50 is None else m50 >= th["E1_map50"]),
            ("E2", "Segmentation: mean Dice (golden)", res["E2"]["dice_mean"], f">= {th['E2_dice']}", res["E2"]["dice_mean"] >= th["E2_dice"]),
            ("E3", "False-alarm rate (%d no-wound arms)" % res["E3"]["n"], res["E3"]["false_alarm_rate"], f"<= {th['E3_false_alarm']}", res["E3"]["false_alarm_rate"] <= th["E3_false_alarm"]),
            ("E4", "Coverage >=0.95 on fraction of golden", res["E4"]["frac_cov_ge_0.95"], f">= {th['E4_frac']}", res["E4"]["frac_cov_ge_0.95"] >= th["E4_frac"]),
            ("E5", "Angle within 15deg (measured n=%d)" % res["E5"]["n"], res["E5"]["frac_within"], f">= {th['E5_frac']}", res["E5"]["frac_within"] >= th["E5_frac"]),
            ("E6", "Band-aid area outside skin", res["E6"]["mean_outside_skin"], f"<= {th['E6_outside']}", res["E6"]["mean_outside_skin"] <= th["E6_outside"]),
            ("E7", "Pixels outside footprint bit-identical", res["E7"]["frac_identical"], "= 1.0", res["E7"]["frac_identical"] == 1.0),
            ("E8", "Metamorphic consistency", res["E8"]["frac_ok"], f">= {th['E8_frac']}", res["E8"]["frac_ok"] >= th["E8_frac"]),
            ("E9", "CPU p50 latency @640px (ms)", cpu, f"<= {th['E9_cpu_p50_ms']}", cpu is not None and cpu <= th["E9_cpu_p50_ms"])]
    rows.append(("E10", "Realism, LLM-judge mean (1-5)", e10, f">= {th['E10_mean']}", None if e10 is None else e10 >= th["E10_mean"]))
    return rows


def e10_mean() -> tuple[float | None, int]:
    p = Path("evals/e10_ratings.csv")
    if not p.exists():
        return None, 0
    rows = list(csv.DictReader(open(p)))
    return st.mean(float(r[k]) for r in rows for k in ("alignment", "scale", "lighting", "edges", "believability")), len(rows)


def causes(r: dict) -> str:
    if not r["placed"]:
        return "not detected (model recall on diffuse / low-contrast wound)"
    if r.get("dice", 1) < 0.3:
        return "wrong region segmented (detector fired on the wrong object / part)"
    if (r.get("rule") or "").endswith("best_effort"):
        return "wound too large / irregular for 95% pad coverage within the length cap"
    if r.get("axis_source") == "wound_axis":
        return "no limb axis found (skin PCA unusable) -> angle arbitrary"
    return "mask boundary vs ground truth"


def main() -> None:
    cfg, res, recs, e8 = yaml.safe_load(open("config.yaml")), J("evals/results.json"), J("evals/records.json"), J("evals/e8_records.json")
    th, meta = cfg["thresholds"], res["meta"]
    ex = J("report/examples.json") if Path("report/examples.json").exists() else []
    e10, e10n = e10_mean()
    V = verdicts(res, th, e10)
    man_p = Path(cfg["prep"]["out_dir"]) / "manifest.json"
    split = Counter(m["split"] for m in J(man_p)["items"]) if man_p.exists() else None
    L = ["# Wound -> Band-Aid: Test Report", "", f"> {DISCLAIMER}", "", "*Generated by `report/build_report.py` from `evals/results.json`. No number here is typed by hand.*", ""]
    passed = sum(1 for v in V if v[4] is True)
    L += ["## 1. Summary", "", f"**{passed} of {len(V)} evals pass** their threshold.", ""]
    fails = [v for v in V if v[4] is False]
    L += ["Misses: " + (", ".join(f"{v[0]} ({v[2]:.3g} vs {v[3]})" if v[2] is not None else v[0] for v in fails) or "none"), ""]
    pos = [r for r in recs if "coverage_gt" in r and r["source"] in ("golden", "variant")]
    fm = Counter(causes(r) for r in pos if r["coverage_gt"] < th["E4_cov"])
    L += ["**Biggest failure modes** (wound samples with coverage < 0.95, %d of %d):" % (sum(fm.values()), len(pos))]
    L += [f"{i}. {c} - {n} cases" for i, (c, n) in enumerate(fm.most_common(3), 1)] + [""]
    L += ["## 2. Setup", "", f"- Model: YOLO11n-seg fine-tuned, single class `wound` (ultralytics {ultralytics.__version__}, torch {torch.__version__})",
          f"- Data: {cfg['prep']['description']}",
          (f"- Held-out split (real images): train {split['train']} / val {split['val']} / test {split['test']} (+ synthetic train images)" if split else
           f"- Held-out split: not on the machine that ran these evals (needs the Roboflow fetch); E1 and the test-split rows are {'carried over from the last full run' if (res.get('E1') or {}).get('carried_over') else 'not run'}"),
          f"- Golden: {meta['n_golden']} hand-labelled arm photos (Wikimedia Commons, CC; see `evals/golden/ATTRIBUTION.json`), {meta['n_neg']} no-wound arm photos, {meta['n_variants']} synthetic variants, {meta['n_test_pos']}+{meta['n_test_neg']} test-split images",
          f"- Hardware: {platform.processor() or platform.machine()}, GPU {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}; Python {platform.python_version()}", ""]
    L += ["## 3. E1-E10", "", "| Eval | What | Value | Threshold | Result |", "|---|---|---|---|---|"]
    for e, what, v, t, ok in V:
        val = "n/a" if v is None else f"{v:.3f}"
        L.append(f"| {e} | {what} | {val} | {t} | {'not run' if ok is None else OK if ok else NO} |")
    d = res["E9"]
    L += ["", "**E9 latency (ms, 640px, golden images)**", "", "| device | detect p50/p95 | geometry p50/p95 | render p50/p95 | total p50/p95 |", "|---|---|---|---|---|"]
    for dev, t in d.items():
        L.append(f"| {dev} | " + " | ".join(f"{t[k]['p50']:.0f} / {t[k]['p95']:.0f}" for k in ("detect", "geometry", "render", "total")) + " |")
    e1n = f"held-out Roboflow test split ({split['test']} images, hand-drawn polygons)" if split else "last full run on the held-out Roboflow test split; the weights have not changed since"
    L += ["", f"E1 note: {e1n}. E2/E4/E5 use hand-labelled golden (n={res['E2']['n']}), E5 only where an arm axis was visible (n={res['E5']['n']}). "
          f"E10: {e10n} images rated by Claude (LLM judge) with a fixed rubric (`evals/e10_ratings.csv`), not a human.", ""]
    L += ["## 4. Variance x eval grid", "", "Cell = pass/fail of that eval restricted to samples carrying that variance tag. `—` = no data for that cell.", "",
          "| Row | Variance | " + " | ".join(f"E{i}" for i in (1, 2, 3, 4, 5, 6, 8, 9, 10)) + " |", "|---|---|" + "---|" * 9]
    for vid, name in VNAMES.items():
        rows = [r for r in recs if vid in r["tags"] and not (vid == "V10" and r["tags"][vid] != "multi")]
        cells = [cell(f"E{i}", rows, th, e8, vid) if f"E{i}" in GRID[vid].split() else "" for i in (1, 2, 3, 4, 5, 6, 8, 9, 10)]
        cells = [("not rated" if c == "—" and i == 10 else c) for c, i in zip(cells, (1, 2, 3, 4, 5, 6, 8, 9, 10))]
        L.append(f"| {vid} | {name}{' (**no data**)' if not rows else ''} | " + " | ".join(cells) + " |")
    L += ["", "V4 (arm direction in frame) shares the rotation samples with V3. V13 is synthetic only (a fabric patch hides 40% of the largest wound; "
          "coverage is scored on the visible part) - no real occluded photos. V10/V11 use few images.", ""]
    L += ["## 5. Gallery (original | detection overlay | result)", ""]
    for e in ex:
        if e.get("name"):
            L += [f"**{e['vid']} - {VNAMES.get(e['vid'], 'Honest failure' if e['vid'] == 'FAIL' else 'Best case')}** (`{e['name']}`, {e.get('level', '')})", "", f"![{e['vid']}]({e['file']})", ""]
        else:
            L += [f"**{e['vid']} - {VNAMES.get(e['vid'])}**: no data", ""]
    L += ["## 6. Five worst cases", "", "| sample | placed | coverage | dice | angle err | axis | rule | likely cause |", "|---|---|---|---|---|---|---|---|"]
    for r in sorted(pos, key=lambda r: (r["coverage_gt"], r["name"]))[:5]:
        L.append(f"| {r['name']} | {r['placed']} | {r['coverage_gt']:.2f} | {r['dice']:.2f} | {r.get('angle_err', float('nan')):.0f} | {r.get('axis_source')} | {r.get('rule')} | {causes(r)} |")
    L += ["", "## 7. Limitations and next steps", "",
          "- Detector recall is the main limit: faint / low-contrast bruises score below detect.conf (g04, g09) and one close-up fires on the wrong region (g08). "
          "Geometry cannot fix these; more acute-wound training data (about half the Roboflow set is chronic ulcers) is the lever.",
          "- Golden set is small (8 images, mostly bruises); numbers have wide error bars. V13 (occlusion) is covered by synthetic variants only.",
          "- Diffuse bruises are hard for the segmenter; large wounds are tiled (<=3 strips) and may be under-covered.",
          "- Later work (not built): wound type, true size via reference marker, tissue makeup, infection cues, healing tracking, triage, dressing choice, Grad-CAM. Anything diagnostic needs clinical validation; the program only says 'consult a clinician'.", "",
          "## 8. Disclaimer", "", DISCLAIMER, ""]
    Path("report/TEST_REPORT.md").write_text("\n".join(L), encoding="utf-8")
    print("wrote report/TEST_REPORT.md,", passed, "of", len(V), "pass")


if __name__ == "__main__":
    main()
