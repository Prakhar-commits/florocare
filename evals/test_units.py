import cv2
import numpy as np
import pytest

from bandaid import geometry as G
from bandaid.asset import make_bandaid
from bandaid.pipeline import Pipeline, PlacementReport, load_config
from bandaid.render import effect_radius, render

CFG = load_config()


def test_asset_shape_and_alpha():
    a = make_bandaid(300, 0.32, 0.5)
    assert a.shape == (96, 300, 4) and a.dtype == np.uint8
    assert a[..., 3].min() == 0 and a[..., 3].max() == 255
    assert (a[48, 150, 3] == 255) and (a[0, 0, 3] == 0)  # opaque pad, transparent corner


@pytest.mark.parametrize("ang", range(0, 180, 7))
def test_min_area_rect_no_90_flip(ang):
    m = np.zeros((300, 300), np.uint8)
    cv2.ellipse(m, (150, 150), (90, 25), ang, 0, 360, 1, -1)
    _, got, (long, short) = G.wound_rect(m.astype(bool))
    assert long > short
    assert abs((got - ang + 90) % 180 - 90) < 4


def test_axis_fallback_order():
    skin = np.zeros((200, 400), bool); skin[80:120, :] = True  # elongated horizontal limb
    seg = [(np.array([10.0, 100.0]), np.array([100.0, 100.0]))]
    assert G.arm_axis((50, 100), 33.0, skin, seg)[1] == "pose"
    ang, src = G.arm_axis((50, 100), 33.0, skin, [])
    assert src == "skin_pca" and min(ang, 180 - ang) < 3
    assert G.arm_axis((50, 100), 33.0, np.ones((200, 400), bool), []) == (33.0, "wound_axis")


def test_plan_rotates_to_align_for_long_cut():
    pts = np.array([[x, 100] for x in range(100, 300)] + [[x, 101] for x in range(100, 300)], np.float32)
    pl, rule, cov = G.plan(pts, 0.0, 0.0, None, (400, 400), CFG)  # cut runs along the arm
    assert rule != "perpendicular" and cov >= CFG["geometry"]["min_coverage"]


def test_tiles_follow_arm_not_wound():
    # big round wound, arm along x: tiles must lie across the arm (90deg), whatever the wound's own angle
    t = np.linspace(0, 2 * np.pi, 400)
    pts = np.stack([200 + 120 * np.cos(t), 200 + 110 * np.sin(t)], 1).astype(np.float32)
    pl, rule, _ = G.plan(pts, 30.0, 0.0, 150.0, (400, 400), CFG)
    assert rule.startswith("tile_") and not rule.startswith("tile_wound") and all(abs(p.angle - 90) < 1e-6 for p in pl)


def test_no_arm_axis_prefers_aligned():
    pts = np.array([[x, y] for x in range(100, 400) for y in (195, 205)], np.float32)  # long cut along x
    pl, rule, _ = G.plan(pts, 0.0, 0.0, None, (1200, 1200), CFG, arm_known=False)
    assert rule == "aligned" and pl[0].angle == 0.0


class _NoWound:
    def __call__(self, img, conf=None):
        return []


def _stub() -> Pipeline:
    p = object.__new__(Pipeline)
    p.cfg, p.detector, p.pose = CFG, _NoWound(), None
    return p


def test_no_wound_returns_input_unchanged():
    img = np.random.default_rng(0).integers(0, 255, (120, 160, 3), dtype=np.uint8)
    out, rep = _stub().run(img)
    assert rep.status == "NO_WOUND" and np.array_equal(out, img) and rep.placements == []


def test_report_json_schema():
    d = PlacementReport().to_dict()
    assert {"status", "image_size", "wounds", "placements", "axis_source", "rule", "coverage", "timings_ms", "disclaimer"} <= set(d)
    assert "masks" not in d and "not a medical device" in d["disclaimer"].lower()


def test_render_touches_only_footprint():
    from evals.metrics import e7_identical
    img = np.random.default_rng(1).integers(60, 200, (240, 320, 3), dtype=np.uint8)
    pl = G.Placement(150, 120, 33.0, 120, 38, 60, 30)
    out = render(img, [pl], CFG)
    from dataclasses import asdict
    assert (out != img).any() and e7_identical(img, out, [asdict(pl)], CFG) and effect_radius(CFG, img.shape) > 0
