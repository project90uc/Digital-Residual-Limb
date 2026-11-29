"""Accuracy check: compare a scan or a reconstructed mesh against the true (CAD) model.

  python compare.py out/06_solid.stl reference_limb.stl
  python compare.py out/03_clean.ply reference_limb.stl --test-units mm

Aligns the test to the reference (PCA, then ICP). For EVERY test point it finds the closest
point on the reference surface and records the offset. It also checks the other way round
(is every part of the reference covered by test data?) and fits a uniform scale factor.
All coordinates are in the reference file's own frame, in mm. Writes:
  <out>/report.json        error stats (mm), coverage, scale error
  <out>/points.csv         one row per test point: x,y,z | closest CAD point | dx,dy,dz | signed error
  <out>/error_report.png   histogram, error along the limb, cross-section overlay
  <out>/error_colored.ply  test points colored by error (open in CloudCompare/MeshLab)
"""
import argparse
import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
import trimesh
from scipy.optimize import minimize_scalar
from scipy.spatial import cKDTree

from io_utils import load_points, UNIT_TO_MM


def load_test(path, units):
    path = Path(path)
    if path.suffix.lower() in (".stl", ".obj", ".off", ".glb") or _ply_has_faces(path):
        tm = trimesh.load(path, force="mesh")
        pts, _ = trimesh.sample.sample_surface_even(tm, 60000, seed=0)
        return np.asarray(pts) * UNIT_TO_MM[units]
    return np.asarray(load_points(path, units=units).points)


def _ply_has_faces(path):
    if path.suffix.lower() != ".ply":
        return False
    with open(path, "rb") as f:
        head = f.read(2000).decode("ascii", errors="replace")
    return "element face" in head and "element face 0" not in head


def limb_frame(pts):
    """Centre and PCA axes. axes[0] is the limb axis, pointed toward the wider (proximal) end
    so plots always read tip -> brim."""
    c = pts.mean(0)
    _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
    rel = pts - c
    t = rel @ vt[0]
    r = np.linalg.norm(rel - np.outer(t, vt[0]), axis=1)
    lo, hi = np.percentile(t, [10, 90])
    if r[t >= hi].mean() < r[t <= lo].mean():
        vt[[0, 2]] *= -1  # flip two axes so it stays a rotation
    return c, vt


def align(test, ref_pc, ref_pts):
    """Try the PCA axis sign combinations, refine each with ICP, keep the best."""
    ct, at = limb_frame(test)
    cr, ar = limb_frame(ref_pts)
    src = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(test))
    scale = np.linalg.norm(ref_pts.max(0) - ref_pts.min(0))
    best = None
    for signs in itertools.product([1, -1], repeat=2):
        s = np.array([signs[0], signs[1], signs[0] * signs[1]])  # keep it a rotation
        R = ar.T @ np.diag(s) @ at
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = cr - R @ ct
        for dist in (scale * 0.1, scale * 0.02):
            res = o3d.pipelines.registration.registration_icp(
                src, ref_pc, dist, T,
                o3d.pipelines.registration.TransformationEstimationPointToPlane(),
                o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=100))
            T = res.transformation
        if best is None or (res.fitness, -res.inlier_rmse) > (best[1].fitness, -best[1].inlier_rmse):
            best = (T, res)
    T = best[0]
    return test @ T[:3, :3].T + T[:3, 3]


def distance_to(ref, ref_pts):
    """Return f(points) -> (signed distance, closest point on ref). + = outside the reference."""
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(
        o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(ref.vertices),
                                  o3d.utility.Vector3iVector(ref.faces))))
    # Open reference surfaces (no thickness) get their sign from the nearest face's normal,
    # with normals turned to face away from the limb's axis, so + still means "outside the limb".
    face_n = ref.face_normals.copy()
    if not ref.is_watertight:
        c, ax = limb_frame(ref_pts)
        rel = ref.triangles_center - c
        radial = rel - np.outer(rel @ ax[0], ax[0])
        if np.mean(np.einsum("ij,ij->i", face_n, radial) < 0) > 0.5:
            face_n = -face_n

    def f(pts):
        q = o3d.core.Tensor(pts.astype(np.float32))
        cp = scene.compute_closest_points(q)
        closest = cp["points"].numpy().astype(float)
        diff = pts - closest
        if ref.is_watertight:
            sign = np.sign(scene.compute_signed_distance(q).numpy())
        else:
            sign = np.sign(np.einsum("ij,ij->i", diff, face_n[cp["primitive_ids"].numpy()]))
        return np.linalg.norm(diff, axis=1) * np.where(sign == 0, 1, sign), closest
    return f


def compare(test, ref, align_first=True, crop_margin=5.0):
    """test: Nx3 points in mm. ref: trimesh in mm. crop_margin=None scores every point.
    Returns (report, scored test points, signed error per point, closest CAD point per point, frame)."""
    ref_pts, fi = trimesh.sample.sample_surface_even(ref, 80000, seed=1)
    if align_first:
        ref_pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(ref_pts))
        ref_pc.normals = o3d.utility.Vector3dVector(ref.face_normals[fi])
        test = align(test, ref_pc, ref_pts)
    signed = distance_to(ref, ref_pts)

    # Only score the part along the reference's length (open references have no caps,
    # the model's cap is invented, and the scan base can hold leftover table points).
    c, ax = limb_frame(ref_pts)
    t_ref = (ref_pts - c) @ ax[0]
    lo, hi = (-np.inf, np.inf) if crop_margin is None else (t_ref.min() + crop_margin, t_ref.max() - crop_margin)
    t = (test - c) @ ax[0]
    test = test[(t > lo) & (t < hi)]
    if len(test) == 0:
        raise ValueError("No test points lie along the reference. If the two files are not in the "
                         "same coordinate frame, run without --no-align.")
    d, closest = signed(test)
    ad = np.abs(d)

    # Reverse check: distance from each reference point to the nearest test point.
    # Catches holes and missing regions, which test->reference distances cannot see.
    band = (t_ref > lo) & (t_ref < hi)
    gap = cKDTree(test).query(ref_pts[band])[0]

    # Uniform scale error (e.g. print shrinkage or scanner scale bias). s > 1 means the test is too big.
    m = test.mean(0)
    fit = minimize_scalar(lambda s: np.mean(signed(m + (test - m) / s)[0] ** 2),
                          bounds=(0.8, 1.2), method="bounded")

    report = {
        "points": int(len(test)), "aligned": align_first, "crop_margin_mm": crop_margin,
        "mean_abs_mm": float(ad.mean()), "median_abs_mm": float(np.median(ad)),
        "p95_abs_mm": float(np.percentile(ad, 95)), "max_abs_mm": float(ad.max()),
        "within_1mm_pct": float((ad <= 1).mean() * 100), "within_2mm_pct": float((ad <= 2).mean() * 100),
        "mean_signed_mm": float(d.mean()),  # >0: test sits outside the true surface on average
        "median_signed_mm": float(np.median(d)),
        "coverage_2mm_pct": float((gap <= 2).mean() * 100),  # % of reference with test data within 2 mm
        "max_gap_mm": float(gap.max()),  # largest reference area with no test data nearby
        "scale_factor": float(fit.x), "scale_error_pct": float((fit.x - 1) * 100),
    }
    return report, test, d, closest, (c, ax)


def plot(path, report, test, d, ref, frame, test_name, ref_name):
    c, ar = frame
    t = (test - c) @ ar[0]
    fig, ax = plt.subplots(1, 3, figsize=(17, 5.4))
    ax[0].hist(d, bins=80, color="#4a7bd0")
    ax[0].set(title="Distance to reference surface", xlabel="mm (+ = outside the reference)",
              ylabel="test points")
    ax[1].scatter(t, d, s=0.5, alpha=0.4)
    ax[1].axhline(0, color="k", lw=0.8)
    trimmed = "" if report["crop_margin_mm"] is None else f", {report['crop_margin_mm']:g} mm trimmed at each end"
    ax[1].set(title=f"Error along the limb{trimmed}",
              xlabel="position along limb axis (mm), 0 = reference centre, + toward wider (proximal) end",
              ylabel="signed error (mm)")
    sec = ref.section(plane_origin=c, plane_normal=ar[0])
    if sec is not None:
        for e in sec.discrete:
            ax[2].plot(*((e - c) @ ar[1:].T).T, "k-", lw=1.2, label=f"reference: {ref_name}")
    s2 = (test[np.abs(t) < 1.5] - c) @ ar[1:].T
    ax[2].scatter(s2[:, 0], s2[:, 1], s=3, c="#d0504a", label=f"test (within 1.5 mm of slice): {test_name}")
    ax[2].set_aspect("equal")
    ax[2].set(title="Cross-section at reference centre", xlabel="mm", ylabel="mm")
    h, l = ax[2].get_legend_handles_labels()
    ax[2].legend(dict(zip(l, h)).values(), dict(zip(l, h)).keys(), fontsize=8, loc="lower center",
                 bbox_to_anchor=(0.5, -0.32))
    fig.suptitle(f"{test_name}  vs  {ref_name}"
                 f"{'' if report['aligned'] else '  (not aligned)'}\n"
                 f"mean |error| {report['mean_abs_mm']:.2f} mm | p95 {report['p95_abs_mm']:.2f} mm | "
                 f"max {report['max_abs_mm']:.2f} mm | coverage {report['coverage_2mm_pct']:.1f}% "
                 f"(max gap {report['max_gap_mm']:.1f} mm) | scale {report['scale_error_pct']:+.2f}%")
    fig.tight_layout()
    fig.savefig(path, dpi=110)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("test", help="scan points or reconstructed mesh")
    p.add_argument("reference", help="true model (mesh), e.g. the STL the cast was printed from")
    p.add_argument("--test-units", default="mm", choices=["m", "cm", "mm"])
    p.add_argument("--ref-units", default="mm", choices=["m", "cm", "mm"])
    p.add_argument("--no-align", action="store_true", help="files already share a coordinate frame")
    p.add_argument("--no-crop", action="store_true", help="score every test point, even past the reference's ends")
    p.add_argument("--crop-margin", type=float, default=5.0, help="mm trimmed off each end before scoring")
    p.add_argument("-o", "--out", default="compare_out")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ref = trimesh.load(args.reference, force="mesh")
    ref.apply_scale(UNIT_TO_MM[args.ref_units])
    test = load_test(args.test, args.test_units)
    try:
        report, test, d, closest, frame = compare(test, ref, not args.no_align,
                                                  None if args.no_crop else args.crop_margin)
    except ValueError as e:
        raise SystemExit(f"error: {e}")

    (out / "report.json").write_text(json.dumps(report, indent=2))
    np.savetxt(out / "points.csv", np.hstack([test, closest, test - closest, d[:, None]]), fmt="%.4f",
               delimiter=",", comments="", header="x,y,z,cad_x,cad_y,cad_z,dx,dy,dz,signed_mm")

    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(test))
    pc.colors = o3d.utility.Vector3dVector(
        plt.get_cmap("turbo")(np.clip(np.abs(d) / max(report["p95_abs_mm"], 1e-6), 0, 1))[:, :3])
    o3d.io.write_point_cloud(str(out / "error_colored.ply"), pc)

    plot(out / "error_report.png", report, test, d, ref, frame, Path(args.test).name, Path(args.reference).name)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
