"""Golden outputs vs stored perceptual hashes: a refactor can't silently change results.
Refresh deliberately with:  python -m evals.test_regression --update"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

HASHES = Path("evals/golden/expected_hashes.json")


def phash(img: np.ndarray) -> str:
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    d = cv2.dct(g)[:8, :8]
    return "".join("1" if v else "0" for v in (d > np.median(d)).flatten())


def outputs() -> dict:
    from bandaid.pipeline import Pipeline
    pipe = Pipeline(device="cpu")
    out = {}
    for f in sorted(Path("evals/golden/images").glob("*.jpg")) + sorted(Path("evals/golden/negatives").glob("n0[1-5].jpg")):
        res, _ = pipe.run(cv2.imread(str(f)))
        out[f.name] = phash(res)
    return out


@pytest.mark.skipif(not HASHES.exists(), reason="no expected hashes yet")
def test_golden_outputs_stable():
    exp = json.loads(HASHES.read_text())
    got = outputs()
    bad = {k: sum(a != b for a, b in zip(exp[k], got[k])) for k in exp if sum(a != b for a, b in zip(exp[k], got[k])) > 6}
    assert not bad, f"hash drift (hamming>6): {bad}"


if __name__ == "__main__" and "--update" in sys.argv:
    HASHES.write_text(json.dumps(outputs(), indent=1))
    print("updated", HASHES)
