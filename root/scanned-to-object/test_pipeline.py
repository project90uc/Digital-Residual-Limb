"""End-to-end check on the synthetic cast: scan -> solid -> accuracy.

  python test_pipeline.py      (or: pytest)
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import trimesh

import pipeline
from compare import compare
from io_utils import load_points
from make_test_cast import make_limb

HERE = Path(__file__).resolve().parent
REF = make_limb()  # CAD stand-in: 80 x 80 x 122 mm, with a 3 mm bony bump


def _pts(mesh):
    return trimesh.sample.sample_surface_even(mesh, 30000, seed=2)[0]


# ---- known-answer checks: is the comparison itself accurate?
def test_compare_ignores_position():
    """The same shape, moved and turned, must score ~0 error everywhere (bump included)."""
    moved = REF.copy()
    moved.apply_transform(trimesh.transformations.rotation_matrix(1.0, [1, 1, 0]))
    moved.apply_translation([50, -20, 300])
    rep = compare(_pts(moved), REF)[0]
    assert rep["mean_abs_mm"] < 0.02 and rep["max_abs_mm"] < 0.1, rep
    assert rep["coverage_2mm_pct"] == 100, rep


def test_compare_measures_offset_per_point():
    """Every surface pushed out by 1 mm: each point must read +1 mm, along the surface normal."""
    fat = REF.copy()
    fat.vertices = fat.vertices + fat.vertex_normals * 1.0
    rep, test, d, closest, _ = compare(_pts(fat), REF, align_first=False)
    assert np.percentile(np.abs(d - 1.0), 95) < 0.05, rep
    np.testing.assert_allclose(np.linalg.norm(test - closest, axis=1), np.abs(d), atol=1e-3)


def test_compare_measures_scale():
    big = REF.copy()
    big.apply_scale(1.02)
    rep = compare(_pts(big), REF)[0]
    assert abs(rep["scale_error_pct"] - 2.0) < 0.2, rep


def test_compare_finds_missing_region():
    """A 20 mm band missing on one side: test->CAD error stays tiny, so only coverage can catch it."""
    c = REF.triangles_center
    holed = trimesh.Trimesh(REF.vertices, REF.faces[~((c[:, 2] > 40) & (c[:, 2] < 60) & (c[:, 0] > 0))])
    rep = compare(_pts(holed), REF, align_first=False)[0]
    assert rep["mean_abs_mm"] < 0.02, rep
    assert rep["coverage_2mm_pct"] < 95 and rep["max_gap_mm"] > 5, rep


def test_compare_rejects_unaligned_frames():
    far = _pts(REF) + 10000
    try:
        compare(far, REF, align_first=False)
    except ValueError:
        return
    raise AssertionError("expected ValueError when nothing overlaps")


# ---- the real pipeline


def test_synthetic_cast():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        subprocess.run([sys.executable, HERE / "make_test_cast.py"], cwd=tmp, check=True)
        meta = pipeline.run(pipeline.build_parser().parse_args([str(tmp / "fake_scan.ply"), "-o", str(tmp / "out")]))
        subprocess.run([sys.executable, HERE / "compare.py", tmp / "out/06_solid.stl", tmp / "reference_limb.stl",
                        "-o", tmp / "cmp"], check=True, stdout=subprocess.DEVNULL)
        report = json.loads((tmp / "cmp/report.json").read_text())
    assert meta["watertight"], meta
    assert meta.get("capped_top") and not meta.get("capped_bottom"), meta  # open end is the top
    assert report["mean_abs_mm"] < 0.5, report  # README expects ~0.2-0.25
    assert abs(report["scale_error_pct"]) < 1, report
    assert report["coverage_2mm_pct"] > 99, report  # no part of the limb lost


def test_confidence_filter_needs_column():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "xyz.txt"
        np.savetxt(path, np.zeros((5, 3)))
        try:
            load_points(path, min_confidence=1)
        except ValueError:
            return
    raise AssertionError("expected ValueError for missing confidence column")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
