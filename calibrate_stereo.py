"""
README
------
Purpose
    Step 1 of Problem 1. Produces the two things calibrated stereo needs:
      (a) the camera's intrinsics K and lens distortion (photo mode, 2576 x 1932), and
      (b) for every stereo pair, the extrinsics R, T that take the left camera to the right camera.

    (a) Intrinsics. Zhang's method (cv2.calibrateCamera) on all checkerboard views available: the 25 Module 2
        calibration photos plus the board seen in both photos of every Module 7 pair (the measured pairs and one
        pair kept for calibration only). Four lens models are fitted
        (5 terms k1,k2,p1,p2,k3 as in Module 2; k1,k2,p1,p2; k1,k2; k1 only). The model is CHOSEN by
        cross-validation: each Module 7 pair (both photos) and each fifth of the Module 2 photos is left out in
        turn, the model is fitted to the rest, and the left-out boards are fitted with PnP; the lowest held-out
        reprojection error wins. Nothing in this choice uses the tape-measured distances or object sizes, which
        are kept for testing. Module 2's own calibration and "no distortion" are carried along only as
        comparisons (sensitivity study in validate.py).
    (b) Extrinsics. The phone was handheld, so every measured pair has its own R, T. The checkerboard is visible in
        both photos of each pair; cv2.stereoCalibrate with the intrinsics held fixed finds the single R, T
        that best reprojects the board into both photos (one board view per pair). The baseline is |T|.
        As a check, R, T are also composed from the two separate board poses (PnP): R = R_r R_l^T, T = t_r - R t_l.

Usage
    python calibrate_stereo.py

    The board corners are cached in output/calibration/board_corners.json: when that file exists, the photos are
    not searched again (delete it to detect the board from scratch).

Inputs   data/calib_module2/*.jpg, data/images/*.jpg (both only when board_corners.json is missing),
         data/pairs.json, data/module2_calibration.json
Outputs  output/calibration/intrinsics.json   every lens model, its fit and cross-validated error, the choice
         output/calibration/stereo_pairs.json  R, T, baseline, rotation, board depth for every measured pair and model
         output/calibration/board_corners.json the detected corners (reused by validate.py)

Requirements: numpy, opencv-python
"""
import glob
import json
import os

import cv2
import numpy as np

import m7_common as C

MODELS = {  # name: (OpenCV flags, plain-language label)
    "k5": (0, "5 terms: k1, k2, p1, p2, k3 (as in Module 2)"),
    "k4": (cv2.CALIB_FIX_K3, "4 terms: k1, k2, p1, p2"),
    "k2": (cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST, "2 terms: k1, k2"),
    "k1": (cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K2, "1 term: k1"),
}


def detect_all():
    """Board corners in every calibration photo and every pair photo (cached in board_corners.json)."""
    path = os.path.join(C.CAL_DIR, "board_corners.json")
    if os.path.exists(path):
        return json.load(open(path))
    out = {"module2": {}, "pairs": {}}
    for f in sorted(glob.glob(os.path.join(C.DATA, "calib_module2", "*.jpg"))):
        ok, c = C.find_board(cv2.imread(f, cv2.IMREAD_GRAYSCALE))
        out["module2"][os.path.basename(f)] = c.tolist() if ok else None
    for p in C.pairs(calibration=True):
        for side in ("left", "right"):
            ok, c = C.find_board(C.gray(p[side]))
            out["pairs"][p[side]] = c.tolist() if ok else None
    C.save_json(out, path)
    return out


def calibrate(views, flags):
    obj = C.board_points().astype(np.float32)
    img = [np.array(v, np.float32).reshape(-1, 1, 2) for v in views]
    rms, K, d, _, _ = cv2.calibrateCamera([obj] * len(img), img, C.IMAGE_SIZE, None, None, flags=flags)
    return float(rms), K, d.ravel()


def pnp_sq_errors(K, d, views):
    """Squared reprojection errors of every corner of each held-out board (board fitted by PnP)."""
    obj = C.board_points()
    e = []
    for v in views:
        c = np.array(v)
        P, _ = C.board_pose(c, K, d)
        rv, _ = cv2.Rodrigues(P[:, :3])
        pr, _ = cv2.projectPoints(obj, rv, P[:, 3], K, d)
        e.append(((pr.reshape(-1, 2) - c) ** 2).sum(1))
    return np.concatenate(e)


def choose_model(det):
    m2 = [v for v in det["module2"].values() if v]
    pair_views = {p["id"]: [det["pairs"][p["left"]], det["pairs"][p["right"]]] for p in C.pairs(calibration=True)}
    allv = m2 + [v for vs in pair_views.values() for v in vs]
    folds = [(f"pair {k}", vs) for k, vs in pair_views.items()] + [(f"Module 2 fifth {i + 1}", m2[i::5]) for i in range(5)]
    models = {}
    for name, (flags, label) in MODELS.items():
        errs, per_fold = [], {}
        for fname, held in folds:
            train = [v for v in allv if not any(v is h for h in held)]
            _, K, d = calibrate(train, flags)
            e = pnp_sq_errors(K, d, held)
            errs.append(e)
            per_fold[fname] = float(np.sqrt(e.mean()))
        rms, K, d = calibrate(allv, flags)
        models[name] = dict(label=label, K=K.tolist(), dist=d.tolist(), fit_rms_px=rms,
                            cv_rms_px=float(np.sqrt(np.concatenate(errs).mean())), cv_per_fold=per_fold,
                            n_views=len(allv), fx=float(K[0, 0]), fy=float(K[1, 1]), cx=float(K[0, 2]), cy=float(K[1, 2]))
        print(f"  {name}: fit {rms:.3f} px, cross-validated {models[name]['cv_rms_px']:.3f} px, f = {K[0, 0]:.1f} px")
    chosen = min(models, key=lambda k: models[k]["cv_rms_px"])
    m2c = json.load(open(os.path.join(C.DATA, "module2_calibration.json")))
    Km2 = np.array(m2c["K"])
    dm2 = np.array([m2c["dist_coeffs"][k] for k in ("k1", "k2", "p1", "p2", "k3")])
    models["module2"] = dict(label="Module 2 calibration as delivered (25 photos, 5 terms)", K=Km2.tolist(), dist=dm2.tolist(),
                             fit_rms_px=m2c["rms_reprojection_error_px"], cv_rms_px=float(np.sqrt(pnp_sq_errors(Km2, dm2, [v for vs in pair_views.values() for v in vs]).mean())),
                             note="cv_rms_px here = PnP error on the Module 7 boards (not used in fitting)",
                             fx=float(Km2[0, 0]), fy=float(Km2[1, 1]), cx=float(Km2[0, 2]), cy=float(Km2[1, 2]))
    models["none"] = dict(label="No distortion (Module 2 K, distortion set to zero); sensitivity check only",
                          K=Km2.tolist(), dist=[0.0] * 5, fit_rms_px=None,
                          cv_rms_px=float(np.sqrt(pnp_sq_errors(Km2, np.zeros(5), [v for vs in pair_views.values() for v in vs]).mean())),
                          fx=float(Km2[0, 0]), fy=float(Km2[1, 1]), cx=float(Km2[0, 2]), cy=float(Km2[1, 2]))
    # coverage: how far from the image center the Module 2 corners and the Module 7 boards reach
    c0 = np.array([C.IMAGE_SIZE[0] / 2, C.IMAGE_SIZE[1] / 2]); rmax = np.hypot(*c0)
    r = lambda vs: np.linalg.norm(np.concatenate([np.array(v) for v in vs]) - c0, axis=1) / rmax
    coverage = dict(module2_max=float(r(m2).max()), module2_p95=float(np.percentile(r(m2), 95)),
                    pairs_min=float(r([v for vs in pair_views.values() for v in vs]).min()),
                    pairs_max=float(r([v for vs in pair_views.values() for v in vs]).max()))
    return dict(chosen=chosen, rule="lowest cross-validated reprojection error (no tape data used)",
                n_module2=len(m2), n_pair_views=2 * len(pair_views), coverage_normalised_radius=coverage, models=models)


def extrinsics(det, K, d):
    obj = C.board_points().astype(np.float32)
    out = {}
    for p in C.pairs():
        cl, cr = np.array(det["pairs"][p["left"]]), np.array(det["pairs"][p["right"]])
        rms, _, _, _, _, R, T, E, F = cv2.stereoCalibrate([obj], [cl.astype(np.float32).reshape(-1, 1, 2)],
                                                          [cr.astype(np.float32).reshape(-1, 1, 2)],
                                                          K, d, K, d, C.IMAGE_SIZE, flags=cv2.CALIB_FIX_INTRINSIC)
        PL, el = C.board_pose(cl, K, d)
        PR, er = C.board_pose(cr, K, d)
        Rc = PR[:, :3] @ PL[:, :3].T
        Tc = PR[:, 3] - Rc @ PL[:, 3]
        T = T.ravel()
        ang = lambda M: float(np.degrees(np.linalg.norm(cv2.Rodrigues(M)[0])))
        rv = cv2.Rodrigues(R)[0].ravel()
        centre = PL[:, :3] @ np.array([4 * C.SQUARE_MM, 2.5 * C.SQUARE_MM, 0]) + PL[:, 3]
        out[p["id"]] = dict(R=R.tolist(), T=T.tolist(), baseline_mm=float(np.linalg.norm(T)), rotation_deg=ang(R),
                            rotation_xyz_deg=np.degrees(rv).tolist(), stereo_rms_px=float(rms),
                            pnp_rms_px=[el, er], board_depth_mm=float(centre[2]),
                            check_composed=dict(baseline_mm=float(np.linalg.norm(Tc)), rotation_deg=ang(Rc),
                                                rotation_diff_deg=ang(R @ Rc.T), T_diff_mm=float(np.linalg.norm(T - Tc))),
                            board_left=PL.tolist())
    return out


def main():
    print("Detecting the checkerboard ...")
    det = detect_all()
    missing = [k for k, v in {**det["module2"], **det["pairs"]}.items() if v is None]
    if missing:
        print("  board not found in:", ", ".join(missing))
    print("Fitting lens models (cross-validated) ...")
    intr = choose_model(det)
    print(f"  chosen: {intr['chosen']} ({intr['models'][intr['chosen']]['label']})")
    C.save_json(intr, os.path.join(C.CAL_DIR, "intrinsics.json"))
    print("Per-pair extrinsics ...")
    st = dict(chosen=intr["chosen"], models={})
    for name, m in intr["models"].items():
        st["models"][name] = extrinsics(det, np.array(m["K"]), np.array(m["dist"]))
    for pid, e in st["models"][st["chosen"]].items():
        print(f"  {pid:10s} baseline {e['baseline_mm']:6.1f} mm, rotation {e['rotation_deg']:.2f} deg, "
              f"board at {e['board_depth_mm'] / 1000:.3f} m, stereo rms {e['stereo_rms_px']:.2f} px")
    C.save_json(st, os.path.join(C.CAL_DIR, "stereo_pairs.json"))


if __name__ == "__main__":
    main()
