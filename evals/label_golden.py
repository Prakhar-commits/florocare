"""Hand-labelled golden set: my wound boxes + arm-axis point pairs (viewed on gridded previews),
SAM 2 only refines the box into a mask edge. Writes golden/labels.json + golden/masks/*.png."""
import json
from pathlib import Path

import cv2
import numpy as np

G = Path("evals/golden")
# id: (wound boxes xyxy, arm axis ((x1,y1),(x2,y2)) or None, tags)
LAB = {
    "g01": ([[150, 260, 610, 440]], None, dict(type="bruise", part="limb_closeup", size="medium", dist="close", tone="I-II")),
    "g02": ([[320, 290, 510, 560]], ((570, 0), (330, 899)), dict(type="bruise", part="forearm", size="medium", dist="mid", tone="I-II")),
    "g03": ([[360, 200, 570, 380]], ((0, 280), (900, 500)), dict(type="bruise", part="forearm", size="medium", dist="mid", tone="I-II")),
    "g04": ([[330, 370, 470, 650]], ((130, 150), (520, 880)), dict(type="bruise", part="forearm", size="medium", dist="mid", tone="I-II")),
    "g05": ([[340, 300, 450, 400]], ((450, 100), (470, 650)), dict(type="bruise", part="upper_arm", size="small", dist="mid", tone="III-IV")),
    "g08": ([[540, 220, 650, 360], [490, 500, 610, 660]], None, dict(type="bruise", part="limb_closeup", size="small", dist="close", tone="III-IV", multi=2)),
    "g09": ([[400, 235, 500, 285]], ((600, 0), (660, 500)), dict(type="bruise", part="forearm", size="tiny", dist="mid", tone="I-II")),
    "g11": ([[150, 170, 400, 320], [690, 455, 830, 520]], ((0, 285), (900, 270)), dict(type="ulcer", part="forearm", size="medium", dist="mid", tone="I-II", multi=2)),
}


def main() -> None:
    from ultralytics import SAM
    sam = SAM("models/sam2.1_b.pt")
    (G / "masks").mkdir(exist_ok=True)
    (G / "qc").mkdir(exist_ok=True)
    out = {}
    for gid, (boxes, axis, tags) in LAB.items():
        img = cv2.imread(str(G / "images" / f"{gid}.jpg"))
        res = sam(img, bboxes=boxes, verbose=False)[0]
        inst = np.zeros(img.shape[:2], np.uint8)
        qc = img.copy()
        for i, m in enumerate(res.masks.data.cpu().numpy().astype(bool), 1):
            inst[m] = i
            cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(qc, cs, -1, (0, 255, 0), 2)
        cv2.imwrite(str(G / "masks" / f"{gid}.png"), inst)
        cv2.imwrite(str(G / "qc" / f"{gid}.jpg"), qc)
        exp = None
        if axis:
            (x1, y1), (x2, y2) = axis
            arm = np.degrees(np.arctan2(y2 - y1, x2 - x1)) % 180
            exp = float((arm + 90) % 180)
        out[gid] = dict(boxes=boxes, arm_axis=axis, expected_angle=exp, **tags)
    (G / "labels.json").write_text(json.dumps(out, indent=1))
    print("labelled", len(out))


if __name__ == "__main__":
    main()
