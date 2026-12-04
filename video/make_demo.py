"""report/examples.json + gallery -> video/demo.mp4 (1080p H.264 veryfast) + video/SHOT_LIST.md."""
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import yaml

from bandaid import DISCLAIMER
from report.build_report import e10_mean, verdicts
from report.gallery import VNAMES

W, H, FPS, SEC = 1920, 1080, 24, 4.5
BG = (24, 24, 24)


def text(img, s, org, scale=1.0, col=(240, 240, 240), th=2):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, col, th, cv2.LINE_AA)


def card(title: str, body: np.ndarray | None) -> np.ndarray:
    f = np.full((H, W, 3), BG, np.uint8)
    text(f, title, (40, 70), 1.1)
    if body is not None:
        s = min((W - 80) / body.shape[1], (H - 190) / body.shape[0])
        b = cv2.resize(body, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        y, x = 110 + (H - 190 - b.shape[0]) // 2, (W - b.shape[1]) // 2
        f[y:y + b.shape[0], x:x + b.shape[1]] = b
    text(f, DISCLAIMER, (40, H - 25), 0.7, (170, 170, 170), 1)
    return f


def title_for(e: dict) -> str:
    vid, name = e["vid"], VNAMES.get(e["vid"], {"FAIL": "Honest failure case", "EASY": "Easy case"}.get(e["vid"], ""))
    if not e.get("name"):
        return f"{vid} - {name} - no test data (not covered)"
    cov = e.get("coverage")
    cs = "n/a" if cov is None else f"{cov:.2f}"
    return f"{vid} - {name} ({e.get('level', '')}) | Coverage {cs} | {e['ms']:.0f} ms | {e['status']}"


def closing() -> np.ndarray:
    res = json.loads(Path("evals/results.json").read_text())
    cfg = yaml.safe_load(open("config.yaml"))
    f = card("Results (from evals/results.json)", None)
    y = 150
    for e, what, v, t, ok in verdicts(res, cfg["thresholds"], e10_mean()[0]):
        col = (120, 120, 120) if ok is None else (90, 220, 90) if ok else (80, 80, 240)
        val = "n/a" if v is None else f"{v:.3f}"
        text(f, f"{e:4s} {'NOT RUN' if ok is None else 'PASS' if ok else 'FAIL':8s} {what[:46]:46s} {val:>8s}  (thr {t})", (60, y), 0.8, col, 2)
        y += 62
    return f


def main() -> None:
    ex = json.loads(Path("report/examples.json").read_text())
    by = {e["vid"]: e for e in ex}
    order = ["EASY"] + list(VNAMES) + ["FAIL"]
    frames, shots = [], []
    for vid in order:
        e = by.get(vid)
        if not e:
            continue
        body = cv2.imread(str(Path("report") / e["file"])) if e.get("name") else None
        frames.append(card(title_for(e), body))
        shots.append((vid, title_for(e)))
    frames.append(closing()); shots.append(("END", "Closing slide: E1-E10 results"))
    Path("video").mkdir(exist_ok=True)
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS),
           "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "video/demo.mp4"]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames:
        for _ in range(int(SEC * FPS)):
            p.stdin.write(f.tobytes())
    p.stdin.close(); p.wait()
    lines = ["# Shot list", "", f"{len(frames)} shots x {SEC}s = {len(frames) * SEC:.0f}s, {W}x{H} H.264", "",
             "| time | variance | caption |", "|---|---|---|"]
    for i, (vid, cap) in enumerate(shots):
        t0, t1 = i * SEC, (i + 1) * SEC
        lines.append(f"| {int(t0 // 60)}:{t0 % 60:04.1f} - {int(t1 // 60)}:{t1 % 60:04.1f} | {vid} | {cap} |")
    Path("video/SHOT_LIST.md").write_text("\n".join(lines) + "\n")
    print("video/demo.mp4", len(frames) * SEC, "s")


if __name__ == "__main__":
    main()
