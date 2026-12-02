"""
README
------
Purpose
    Synthetic scenes where the exact answer is known, run through the same functions as the real photos
    (stereo_measure.py). Each test prints PASS/FAIL with the numbers; 10 checks in all (3 and 4 have parts a-c and
    a-b).

      1  depth_from_disparity: exact X, Y, Z from exact rectified pixels.
      2  stereoCalibrate on one synthetic board view (with lens distortion) recovers R and T.
      3  Full chain on a synthetic rectangle, triangle and circle: project 3-D shapes into two distorted
         cameras, rectify the points, triangulate, measure. Sizes within 0.05 %.
      4  Edge refinement: a dark polygon and a dark ellipse are DRAWN (anti-aliased, blurred, noisy), the
         rough outline is off by up to 6 px; the refined corners must land within 0.4 px, the ellipse within 0.3 px.
      5  NCC along the row finds a known sub-pixel disparity within 0.1 px on a textured image.
      6  Error model: a constant disparity offset dd gives a depth error of exactly Z/(1 - Z dd/(fB)) - Z,
         and a small rotation of the right camera about the vertical axis by a produces dd = f a (the
         mechanism behind the error growth seen on the real photos).
      7  3-D circle fit: points on a tilted circle with noise -> radius and normal.

Usage
    python tests/test_stereo.py          # writes output/tests/tests.json

Requirements: numpy, opencv-python, scipy
"""
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import m7_common as C  # noqa: E402
import stereo_measure as SM  # noqa: E402

RESULTS = []
K = np.array([[1800.0, 0, 1270], [0, 1795.0, 965], [0, 0, 1]])
DIST = np.array([0.17, -0.6, -0.002, -0.002, 0.6])
SIZE = C.IMAGE_SIZE


def check(name, ok, detail):
    RESULTS.append(dict(name=name, passed=bool(ok), detail=detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def rot(rx=0.0, ry=0.0, rz=0.0):
    return cv2.Rodrigues(np.radians([rx, ry, rz]))[0]


def project(X, R, t):
    p, _ = cv2.projectPoints(np.asarray(X, float), cv2.Rodrigues(R)[0], np.asarray(t, float), K, DIST)
    return p.reshape(-1, 2)


def rig():
    """Right camera 140 mm to the right, dropped 9 mm, turned 0.6 deg (like the handheld photos)."""
    R = rot(0.3, -0.6, 0.05)
    C_r = np.array([140.0, 9.0, 2.0])          # right camera center in left coordinates
    T = -R @ C_r
    return R, T


def test_depth_formula():
    f, B, cx, cy = 1800.0, 140.0, 1270.0, 965.0
    P = np.array([[100.0, -50, 1500], [-300, 200, 3000]])
    xl = f * P[:, 0] / P[:, 2] + cx; yl = f * P[:, 1] / P[:, 2] + cy
    xr = f * (P[:, 0] - B) / P[:, 2] + cx
    X, d = SM.depth_from_disparity(xl, yl, xr, f, B, cx, cy)
    err = np.abs(X - P).max()
    check("1 depth from disparity", err < 1e-9, f"max error {err:.1e} mm, disparities {np.round(d, 2).tolist()} px")


def test_stereo_calibrate():
    R, T = rig()
    obj = C.board_points()
    Rb = rot(8, -12, 2); tb = np.array([350.0, 420, 1100])
    Xw = (Rb @ obj.T).T + tb
    pl = project(Xw, np.eye(3), np.zeros(3)); pr = project(Xw, R, T)
    _, _, _, _, _, Re, Te, _, _ = cv2.stereoCalibrate([obj.astype(np.float32)], [pl.astype(np.float32).reshape(-1, 1, 2)],
                                                      [pr.astype(np.float32).reshape(-1, 1, 2)], K, DIST, K, DIST, SIZE,
                                                      flags=cv2.CALIB_FIX_INTRINSIC)
    dang = np.degrees(np.linalg.norm(cv2.Rodrigues(Re @ R.T)[0]))
    dT = np.linalg.norm(Te.ravel() - T)
    check("2 stereo calibration from one board view", dang < 1e-3 and dT < 1e-2,
          f"rotation error {dang:.1e} deg, translation error {dT:.1e} mm, baseline {np.linalg.norm(Te):.3f} mm (true {np.linalg.norm(T):.3f})")


def shape_chain(shape):
    R, T = rig()
    r = SM.rectify_params(K, DIST, R, T)

    class Fake(SM.StereoPair):
        def __init__(self):
            self.K, self.dist, self.R, self.T, self.r = K, DIST, R, T, r
    S = Fake()
    tilt = rot(10, 25, 0)        # the object is turned 25 deg and tipped 10 deg: no fronto-parallel assumption
    centre = np.array([-120.0, 250, 1800])
    if shape == "rectangle":
        local = np.array([[-130, -305, 0], [130, -305, 0], [130, 305, 0], [-130, 305, 0]], float)
        truth = [260, 610, 260, 610]
    elif shape == "triangle":
        local = np.array([[0, -200, 0], [90, 0, 0], [-90, 0, 0]], float)
        side = np.hypot(90, 200); truth = [side, 180, side]
    else:
        a = np.linspace(0, 2 * np.pi, 400, endpoint=False)
        local = np.c_[80 * np.cos(a), 80 * np.sin(a), np.zeros_like(a)]
        truth = 160
    X = (tilt @ local.T).T + centre
    pl = S.to_rect(project(X, np.eye(3), np.zeros(3)), "left")
    pr = S.to_rect(project(X, R, T), "right")
    if shape == "circle":
        el, _ = SM.fit_ellipse_robust(pl); er, _ = SM.fit_ellipse_robust(pr)
        cy, b = el[1], max(el[2], el[3])
        XL, YL, XR = [], [], []
        for y in np.arange(cy - SM.CIRCLE_ROWS * b, cy + SM.CIRCLE_ROWS * b, 2.0):
            l1, l2 = SM.ellipse_row_x(el, y); r1, r2 = SM.ellipse_row_x(er, y)
            XL += [l1, l2]; YL += [y, y]; XR += [r1, r2]
        P, _ = S.triangulate(np.array(XL), np.array(YL), np.array(XR))
        c = SM.fit_circle_3d(P)
        err = 100 * abs(c["diameter_mm"] - truth) / truth
        naive = 2 * max(el[2], el[3]) * c["centre"][2] / r["f"]
        check("3c circle (turned 25 deg) via 3-D rim", err < 0.05,
              f"diameter {c['diameter_mm']:.3f} mm (true {truth}); the image ellipse alone would say {naive:.1f} mm; "
              f"row mismatch max {np.abs(pl[:, 1].mean() - pr[:, 1].mean()):.1e} px")
    else:
        P, _ = S.triangulate(pl[:, 0], pl[:, 1], pr[:, 0])
        n = len(P)
        e = [np.linalg.norm(P[(i + 1) % n] - P[i]) for i in range(n)]
        err = max(100 * abs(a - b) / b for a, b in zip(e, truth))
        check(f"3{'a' if shape == 'rectangle' else 'b'} {shape} (turned 25 deg) via stereo", err < 0.05,
              f"edges {np.round(e, 3).tolist()} mm (true {np.round(truth, 3).tolist()}), row mismatch {np.abs(pl[:, 1] - pr[:, 1]).max():.1e} px")


def render(poly=None, ellipse=None, shape=(500, 600), seed=0):
    """Dark shape on a lighter textured floor, 4x supersampled, blurred and noisy."""
    rng = np.random.default_rng(seed)
    big = np.full((shape[0] * 4, shape[1] * 4), 140, np.uint8)
    if poly is not None:
        cv2.fillPoly(big, [np.round(np.asarray(poly) * 4 * 16).astype(np.int32)], 25, cv2.LINE_AA, shift=4)
    if ellipse is not None:
        cx, cy, a, b, ang = ellipse
        cv2.ellipse(big, ((cx * 4, cy * 4), (8 * a, 8 * b), ang), 25, -1, cv2.LINE_AA)
    im = cv2.resize(big.astype(np.float32), (shape[1], shape[0]), interpolation=cv2.INTER_AREA)
    im = cv2.GaussianBlur(im, (0, 0), 1.0) + rng.normal(0, 2.0, im.shape)
    return SM.gaussian_filter(im.astype(np.float32), SM.EDGE_SIGMA)


def test_refine():
    # pixel centers: OpenCV draws pixel (i, j) centered at (i, j); the true corners are given in that convention
    true = np.array([[150.3, 120.7], [430.6, 135.2], [445.1, 360.4], [140.8, 350.9]])
    G = render(poly=true)
    rough = true + np.array([[5, -4], [-6, 3], [4, 5], [-3, -6]])
    got, _ = SM.refine_polygon(G, rough)
    shift = 1.5 / 4   # 4x supersampling places the rendered shape 1.5/4 px off the target in each axis
    err = np.abs(got - (true - shift)).max()
    check("4a corner refinement (rough outline off by up to 6 px)", err < 0.4, f"max corner error {err:.3f} px")
    e_true = (300.4, 250.2, 110.0, 95.0, 20.0)
    G = render(ellipse=e_true)
    e0 = (304.0, 246.0, 104.0, 100.0, 0.0)
    e, _ = SM.refine_ellipse(G, e0)
    a, b = sorted([e[2], e[3]])
    err = max(abs(e[0] - (e_true[0] - shift)), abs(e[1] - (e_true[1] - shift)), abs(b - 110.0), abs(a - 95.0))
    check("4b ellipse refinement (rough ellipse off by 6 px)", err < 0.3,
          f"center ({e[0]:.2f}, {e[1]:.2f}), semi-axes {b:.2f}, {a:.2f} (true 110, 95); max error {err:.3f} px")


def test_ncc():
    rng = np.random.default_rng(3)
    tex = cv2.GaussianBlur(rng.uniform(0, 255, (300, 900)).astype(np.float32), (0, 0), 2.0)
    d_true = 123.37
    M = np.float32([[1, 0, -d_true], [0, 1, 0]])
    Rim = cv2.warpAffine(tex, M, (900, 300), flags=cv2.INTER_CUBIC)   # right image: content shifted left by d
    d, sc = SM.ncc_row(tex, Rim, 600.0, 150.0)
    check("5 disparity by NCC along the row", abs(d - d_true) < 0.1, f"found {d:.3f} px (true {d_true}), peak {sc:.3f}")


def test_error_model():
    f, B = 1800.0, 140.0
    out = []
    for Z in (1000.0, 2000.0, 3000.0):
        d = f * B / Z
        for dd in (5.0, 15.0):
            Zm = f * B / (d - dd)
            pred = Z / (1 - Z * dd / (f * B))
            out.append(abs(Zm - pred))
    # yaw of the right camera by a -> constant disparity offset f*a near the image center
    R, T = np.eye(3), np.array([-B, 0, 0])
    a = np.radians(0.3)
    Ry = rot(0, np.degrees(a), 0)
    X = np.array([[0.0, 0, 2000.0], [0, 0, 3000.0], [50, 30, 4000.0]])
    xr0 = (K @ ((R @ X.T).T + T).T).T; xr0 = xr0[:, 0] / xr0[:, 2]
    xr1 = (K @ ((Ry @ X.T).T + T).T).T; xr1 = xr1[:, 0] / xr1[:, 2]
    shift = xr1 - xr0
    check("6 error model: constant disparity offset and rotation", max(out) < 1e-6 and np.allclose(np.abs(shift), K[0, 0] * np.tan(a), atol=0.2),
          f"dZ formula exact; 0.3 deg turn shifts the right image by {np.round(shift, 2).tolist()} px (f tan a = {K[0, 0] * np.tan(a):.2f}), "
          f"which at 3 m and B = 140 mm is a depth error of {100 * (1 / (1 - 3000 * K[0, 0] * np.tan(a) / (f * B)) - 1):.0f}%")


def test_circle3d():
    rng = np.random.default_rng(5)
    a = np.linspace(0, 2 * np.pi, 120)
    Rm = rot(35, -20, 10)
    P = (Rm @ np.c_[80 * np.cos(a), 80 * np.sin(a), np.zeros_like(a)].T).T + [10, -40, 1500] + rng.normal(0, 0.5, (120, 3))
    c = SM.fit_circle_3d(P)
    nerr = np.degrees(np.arccos(abs(np.dot(c["normal"], Rm[:, 2]))))
    check("7 circle fitted in 3-D", abs(c["radius_mm"] - 80) < 0.2 and nerr < 1.0,
          f"radius {c['radius_mm']:.3f} mm (true 80), normal off by {nerr:.2f} deg, rms {c['rms_in_plane_mm']:.2f} mm")


def main():
    test_depth_formula()
    test_stereo_calibrate()
    for s in ("rectangle", "triangle", "circle"):
        shape_chain(s)
    test_refine()
    test_ncc()
    test_error_model()
    test_circle3d()
    n = sum(r["passed"] for r in RESULTS)
    print(f"{n}/{len(RESULTS)} passed")
    C.save_json(dict(passed=n, total=len(RESULTS), results=RESULTS), os.path.join(C.OUT, "tests", "tests.json"))
    sys.exit(0 if n == len(RESULTS) else 1)


if __name__ == "__main__":
    main()
