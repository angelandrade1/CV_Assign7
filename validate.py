"""
README
------
Purpose
    Runs (or reuses) every Module 7 step and writes output/validation/summary.json plus every figure. The course
    web page and the PDF report read their numbers from summary.json; nothing is typed in by hand.

    Step 1  calibrate_stereo.py          lens model (cross-validated) and each pair's R, T
    Step 2  stereo_measure.py            Z and size for every pair (chosen lens model)
    Step 3  this script                  - the same measurement with every other lens model (sensitivity)
                                         - an independent check: R, t from the scene (Problem 2's method: 798-880
                                           RANSAC inliers among 1,332-1,489 SIFT matches per pair) with the board
                                           only for scale
                                         - Monte Carlo: how much the board's corner noise moves Z and the size
                                         - the disparity error each pair's tape distance implies
                                         - Module 2 (tape Z) on the same outlines, for comparison
    Step 4  tests/test_stereo.py         known-answer tests (synthetic scenes)
            tests/test_room.py           known-answer test of the room pipeline (synthetic room)
    Step 5  room/room_dims.py            Problem 3, when data/room/room.json exists. It reuses the cached tracks
                                         and stretches in output/room/, so the video is not needed

Usage
    python validate.py                 # Steps 2-5 and the checks again; Step 1 and tests/test_room.py only if
                                       # their outputs are missing. Then the summary and figures
    python validate.py --rerun         # every step again, including Step 1 and tests/test_room.py
    python validate.py --figures-only  # summary and figures from the saved outputs only (output/validation/_cache.json)

Inputs   data/*, output/calibration/*, output/measurements/*, output/tests/*, output/room/room.json
Outputs  output/validation/summary.json, chart_depth_error.png, chart_size_error.png, chart_lens_models.png,
         fig_pairs.jpg, _cache.json (the checks of Step 3); output/demo/<pair>/ (half-size rectified photos and
         meta.json for the web page's live demo)

Requirements: numpy, opencv-python, scipy, matplotlib
"""
import argparse
import json
import os
import subprocess
import sys

import cv2
import numpy as np

import m7_common as C
import stereo_measure as SM

OUT = os.path.join(C.OUT, "validation")
SIGMA_PX = 0.30          # board corner noise for the Monte Carlo (the stereo calibration's RMS is 0.27-0.42 px)
N_MC = 300


def run(script, *args):
    print(f"--> {script} {' '.join(args)}")
    subprocess.run([sys.executable, os.path.join(C.HERE, script), *args], check=True, cwd=C.HERE)


def load(p):
    return json.load(open(p))


# ------------------------------------------------------------------
# sensitivity to the lens model
# ------------------------------------------------------------------
def sensitivity():
    intr = load(os.path.join(C.CAL_DIR, "intrinsics.json"))
    out = {}
    for model in intr["models"]:
        row = {}
        for p in C.pairs():
            m = SM.measure_pair(p["id"], model, save_overlay=False)
            row[p["id"]] = dict(Z_mm=m["Z_bottom_mm"], Z_error_pct=m["Z_error_pct"], errors_pct=m["errors_pct"])
        out[model] = dict(label=intr["models"][model]["label"], cv_rms_px=intr["models"][model]["cv_rms_px"], pairs=row)
        print(f"  {model:8s} " + "  ".join(f"{k} {v['Z_error_pct']:+.1f}%" for k, v in row.items()))
    return out


# ------------------------------------------------------------------
# Monte Carlo on the board corners
# ------------------------------------------------------------------
def monte_carlo(meas):
    det = load(os.path.join(C.CAL_DIR, "board_corners.json"))["pairs"]
    obj = C.board_points().astype(np.float32)
    rng = np.random.default_rng(7)
    out = {}
    for p in C.pairs():
        pid = p["id"]
        S = SM.StereoPair(pid)
        m = meas[pid]
        K, d = S.K, S.dist
        if p["shape"] == "circle":
            P = np.array(m["rim_points_mm"])
            # rim pairs back to the original photos: x_l, y, x_r per point
            el, er = m["ellipse_left"], m["ellipse_right"]
            cy, b = el[1], max(el[2], el[3])
            XL, YL, XR = [], [], []
            for y in np.arange(cy - SM.CIRCLE_ROWS * b, cy + SM.CIRCLE_ROWS * b, 2.0):
                l1, l2 = SM.ellipse_row_x(el, y); r1, r2 = SM.ellipse_row_x(er, y)
                if np.isfinite([l1, l2, r1, r2]).all():
                    XL += [l1, l2]; YL += [y, y]; XR += [r1, r2]
            ptsL = S.to_orig(np.c_[XL, YL], "left"); ptsR = S.to_orig(np.c_[XR, YL], "right")
        else:
            ptsL = S.to_orig(np.array(m["corners_left"]), "left")
            ptsR = S.to_orig(np.array(m["corners_right"]), "right")
        uL = cv2.undistortPoints(ptsL.reshape(-1, 1, 2), K, d).reshape(-1, 2).T
        uR = cv2.undistortPoints(ptsR.reshape(-1, 1, 2), K, d).reshape(-1, 2).T
        cl, cr = np.array(det[p["left"]], np.float32), np.array(det[p["right"]], np.float32)

        def measure(R, T):
            X = cv2.triangulatePoints(np.hstack([np.eye(3), np.zeros((3, 1))]), np.hstack([R, T.reshape(3, 1)]), uL, uR)
            X = (X[:3] / X[3]).T
            if p["shape"] == "circle":
                c = SM.fit_circle_3d(X)
                return c["diameter_mm"], float(np.median(X[X[:, 1] > np.percentile(X[:, 1], 80), 2])), np.linalg.norm(T)
            n = len(X)
            e = [np.linalg.norm(X[(i + 1) % n] - X[i]) for i in range(n)]
            if p["shape"] == "rectangle":
                size = (e[0] + e[2]) / 2
                zb = X[[2, 3], 2].mean()
            else:
                size = e[p["annotation"]["edge_order"][0]]
                zb = X[p["annotation"]["bottom_corners"], 2].mean()
            return size, zb, np.linalg.norm(T)

        R0, T0 = S.R, S.T
        base = measure(R0, T0)
        samples = []
        for _ in range(N_MC):
            nl = (cl + rng.normal(0, SIGMA_PX, cl.shape)).astype(np.float32).reshape(-1, 1, 2)
            nr = (cr + rng.normal(0, SIGMA_PX, cr.shape)).astype(np.float32).reshape(-1, 1, 2)
            _, _, _, _, _, R, T, _, _ = cv2.stereoCalibrate([obj], [nl], [nr], K, d, K, d, C.IMAGE_SIZE, flags=cv2.CALIB_FIX_INTRINSIC)
            samples.append(measure(R, T.ravel()))
        s = np.array(samples)
        out[pid] = dict(size_label="diameter" if p["shape"] == "circle" else ("width" if p["shape"] == "rectangle" else "base"),
                        size_mm=base[0], Z_mm=base[1], baseline_mm=base[2],
                        size_sd_pct=float(100 * s[:, 0].std() / base[0]), Z_sd_pct=float(100 * s[:, 1].std() / base[1]),
                        baseline_sd_mm=float(s[:, 2].std()), sigma_px=SIGMA_PX, runs=N_MC)
        print(f"  {pid:10s} Z {base[1]:6.0f} mm +/- {out[pid]['Z_sd_pct']:.1f}%, size +/- {out[pid]['size_sd_pct']:.1f}%, "
              f"baseline +/- {out[pid]['baseline_sd_mm']:.2f} mm")
    return out


# ------------------------------------------------------------------
# independent check: extrinsics from the scene
# ------------------------------------------------------------------
# Uncalibrated-stereo conventions: x_l = R x_r + t (t = right camera center in left coordinates),
# p_l^T F p_r = 0, E = [t]x R, E = K^T F K.
def tri_ls(pl, pr, K, R, t):
    """Least-squares triangulation: x_l = R x_r + t; z_l p_l = K x_l; z_r p_r = K x_r. Eliminate z -> A (4 x 3) x_r = b."""
    Pl = K @ np.hstack([R, t.reshape(3, 1)])       # acts on [x_r; 1]
    Pr = K @ np.hstack([np.eye(3), np.zeros((3, 1))])
    rows, b = [], []
    for P, (u, v) in ((Pl, pl), (Pr, pr)):
        for coord, k in ((u, 0), (v, 1)):
            rows.append(coord * P[2, :3] - P[k, :3])
            b.append(P[k, 3] - coord * P[2, 3])
    A, b = np.array(rows), np.array(b)
    AtA, Atb = A.T @ A, A.T @ b
    x_r = np.linalg.solve(AtA, Atb)
    return x_r, dict(A=A, b=b, AtA=AtA, Atb=Atb)


def decompose(E, pl, pr, K):
    """The four (R, t) candidates of E (R = U W V^T or U W^T V^T, t = +/- u3); the best has the most points in front
    of both cameras."""
    U, s, Vt = np.linalg.svd(E)
    if np.linalg.det(U) < 0:
        U = -U
    if np.linalg.det(Vt) < 0:
        Vt = -Vt
    W = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    cands = []
    for Rm in (U @ W @ Vt, U @ W.T @ Vt):
        for t in (U[:, 2], -U[:, 2]):
            zl, zr = [], []
            for a, b in zip(pl, pr):
                x_r, _ = tri_ls(a, b, K, Rm, t)
                zr.append(x_r[2]); zl.append((Rm @ x_r + t)[2])
            cands.append(dict(R=Rm, t=t, n_front=int(np.sum((np.array(zl) > 0) & (np.array(zr) > 0))), z_l=zl, z_r=zr))
    best = max(cands, key=lambda c: c["n_front"])
    return dict(U=U, s=s, Vt=Vt, W=W, candidates=cands, best=best)


def scene_variant(meas):
    """Problem 2's method on every pair: R and t from 1,332-1,489 SIFT matches (F by RANSAC, E = K^T F K), the scale from
    the 54 board corners (best similarity fit). Same outlines as the calibrated measurement."""
    K, d = C.intrinsics()
    det = load(os.path.join(C.CAL_DIR, "board_corners.json"))["pairs"]
    sift = cv2.SIFT_create(6000)
    out = {}
    for p in C.pairs():
        gl, gr = C.gray(p["left"]), C.gray(p["right"])
        k1, d1 = sift.detectAndCompute(gl, None); k2, d2 = sift.detectAndCompute(gr, None)
        mm = [a for a, b in cv2.BFMatcher().knnMatch(d1, d2, k=2) if a.distance < 0.75 * b.distance]
        und = lambda q: cv2.undistortPoints(np.float64(q).reshape(-1, 1, 2), K, d, P=K).reshape(-1, 2)
        q1 = und([k1[a.queryIdx].pt for a in mm]); q2 = und([k2[a.trainIdx].pt for a in mm])
        cv2.setRNGSeed(1)
        Fs, msk = cv2.findFundamentalMat(q1, q2, cv2.FM_RANSAC, 0.75, 0.999)
        bl, br = und(det[p["left"]]), und(det[p["right"]])
        dec = decompose(K.T @ Fs.T @ K, bl[[0, 53]], br[[0, 53]], K)
        R, t = dec["best"]["R"], dec["best"]["t"]
        tri = lambda a, b: R @ tri_ls(a, b, K, R, t)[0] + t
        Xb = np.array([tri(a, b) for a, b in zip(bl, br)]); obj = C.board_points()
        sc = np.sqrt(((obj - obj.mean(0)) ** 2).sum() / ((Xb - Xb.mean(0)) ** 2).sum())
        S = SM.StereoPair(p["id"]); m = meas[p["id"]]
        if p["shape"] == "circle":
            el, er = m["ellipse_left"], m["ellipse_right"]; cy, b = el[1], max(el[2], el[3]); XL, YL, XR = [], [], []
            for y in np.arange(cy - SM.CIRCLE_ROWS * b, cy + SM.CIRCLE_ROWS * b, 2.0):
                l1, l2 = SM.ellipse_row_x(el, y); r1, r2 = SM.ellipse_row_x(er, y)
                if np.isfinite([l1, l2, r1, r2]).all():
                    XL += [l1, l2]; YL += [y, y]; XR += [r1, r2]
            pl, pr = S.to_orig(np.c_[XL, YL], "left"), S.to_orig(np.c_[XR, YL], "right")
        else:
            pl, pr = S.to_orig(np.array(m["corners_left"]), "left"), S.to_orig(np.array(m["corners_right"]), "right")
        X = np.array([tri(a, b) for a, b in zip(und(pl), und(pr))]) * sc
        if p["shape"] == "circle":
            dia = SM.fit_circle_3d(X)["diameter_mm"]
            zb = float(np.median(X[X[:, 1] > np.percentile(X[:, 1], 80), 2]))
            err = dict(diameter=100 * (dia / p["truth"]["diameter_mm"] - 1))
        else:
            n = len(X); e = [float(np.linalg.norm(X[(i + 1) % n] - X[i])) for i in range(n)]
            if p["shape"] == "rectangle":
                t_ = p["truth"]
                err = dict(width=100 * ((e[0] + e[2]) / 2 / t_["width_mm"] - 1), height=100 * ((e[1] + e[3]) / 2 / t_["height_mm"] - 1))
                zb = float(X[[2, 3], 2].mean())
            else:
                order = p["annotation"]["edge_order"]
                err = dict(edges=[100 * (e[i] / tv - 1) for i, tv in zip(order, p["truth"]["edges_mm"])])
                zb = float(X[p["annotation"]["bottom_corners"], 2].mean())
        Rc, Tc = C.stereo(p["id"])
        out[p["id"]] = dict(matches=len(mm), inliers=int(msk.sum()), baseline_mm=float(sc * np.linalg.norm(t)), Z_mm=zb,
                            Z_error_pct=100 * (zb / p["tape_Z_mm"] - 1), errors_pct=err,
                            rotation_vs_board_deg=float(np.degrees(np.linalg.norm(cv2.Rodrigues(R @ Rc)[0]))))
        print(f"  {p['id']:10s} {int(msk.sum())} inliers, Z {zb:6.0f} mm ({out[p['id']]['Z_error_pct']:+.1f}%)")
    return out


# ------------------------------------------------------------------
# the summary
# ------------------------------------------------------------------
def disparity_check(meas, stereo):
    out = {}
    for p in C.pairs():
        m = meas[p["id"]]
        f, B = m["rectified"]["f_px"], m["rectified"]["baseline_mm"]
        d_meas = f * B / m["Z_bottom_mm"]
        d_tape = f * B / p["tape_Z_mm"]
        out[p["id"]] = dict(d_measured_px=d_meas, d_from_tape_px=d_tape, offset_px=d_meas - d_tape,
                            yaw_equivalent_deg=float(np.degrees((d_meas - d_tape) / f)), approx=bool(p.get("tape_Z_approx")))
    return out


def build_summary(sens, mc):
    meas = load(os.path.join(C.OUT, "measurements", "measurements.json"))["pairs"]
    intr = load(os.path.join(C.CAL_DIR, "intrinsics.json"))
    st = load(os.path.join(C.CAL_DIR, "stereo_pairs.json"))
    chosen = st["models"][st["chosen"]]
    pairs = []
    for p in C.pairs():
        m = meas[p["id"]]
        e = chosen[p["id"]]
        row = dict(id=p["id"], label=p["label"], shape=p["shape"], left=p["left"], right=p["right"], note=p["note"],
                   truth=p["truth"], tape_Z_mm=p["tape_Z_mm"], tape_Z_approx=bool(p.get("tape_Z_approx")),
                   Z_mm=m["Z_bottom_mm"], Z_error_pct=m["Z_error_pct"], estimate=m["estimate"], errors_pct=m["errors_pct"],
                   module2=m["module2"], module2_errors_pct=m["module2_errors_pct"], baseline_mm=e["baseline_mm"],
                   rotation_deg=e["rotation_deg"], board_depth_mm=e["board_depth_mm"], stereo_rms_px=e["stereo_rms_px"],
                   board_tape_mm=p.get("board_tape_mm"), f_rect_px=m["rectified"]["f_px"],
                   disparity_median_px=float(np.median(m["disparity_px"])), overlay=f"{p['id']}_overlay.jpg")
        if p["shape"] == "circle":
            row.update(circle_fit=m["circle"], n_rim_points=m["n_rim_points"], image_ellipse_major_mm=m["image_ellipse_major_mm"])
        else:
            fl, fr = m["fit_left"], m["fit_right"]
            row.update(edge_fit_rms_px=[x["rms_px"] for x in fl] + [x["rms_px"] for x in fr],
                       row_mismatch_px=m["row_mismatch_px"], Z_corners_mm=m["Z_mm"])
        pairs.append(row)

    def all_err(key):
        v = []
        for r in pairs:
            if r["tape_Z_approx"]:      # a pair whose tape distance is only approximate is not in the averages
                continue
            ep = r[key]
            for k, x in ep.items():
                v += x if isinstance(x, list) else [x]
        return np.abs(np.array(v))

    exact = [r for r in pairs if not r["tape_Z_approx"]]
    by_dist = sorted(exact, key=lambda r: r["tape_Z_mm"])
    stereo_err, m2_err = all_err("errors_pct"), all_err("module2_errors_pct")
    s = dict(
        generated="validate.py",
        camera=dict(phone="iPhone 17 Pro", lens="main 1x camera", mode="Photo, 4:3", size=list(C.IMAGE_SIZE)),
        calibration=dict(chosen=intr["chosen"], rule=intr["rule"], n_module2=intr["n_module2"], n_pair_views=intr["n_pair_views"],
                         coverage=intr["coverage_normalised_radius"],
                         models={k: dict(label=v["label"], fit_rms_px=v["fit_rms_px"], cv_rms_px=v["cv_rms_px"], fx=v["fx"], fy=v["fy"],
                                         cx=v["cx"], cy=v["cy"], dist=v["dist"]) for k, v in intr["models"].items()}),
        pairs=pairs,
        overall=dict(n_measurements=int(len(stereo_err)), excluded=[r["id"] for r in pairs if r["tape_Z_approx"]], stereo_mape=float(stereo_err.mean()), stereo_median=float(np.median(stereo_err)),
                     stereo_worst=float(stereo_err.max()), module2_mape=float(m2_err.mean()), module2_median=float(np.median(m2_err)),
                     module2_worst=float(m2_err.max()),
                     near_mape=float(np.mean([abs(x) for r in pairs if r["tape_Z_mm"] <= 1500 and not r["tape_Z_approx"]
                                             for x in (sum([v if isinstance(v, list) else [v] for v in r["errors_pct"].values()], []))])),
                     Z_errors=[dict(id=r["id"], tape_Z_mm=r["tape_Z_mm"], Z_error_pct=r["Z_error_pct"]) for r in by_dist]),
        baseline=dict(tape_mm=150, note="the floor tape marks were 15 cm apart; the phone's position on the gimbal varied a little",
                      calibrated_mm=[r["baseline_mm"] for r in pairs], ids=[r["id"] for r in pairs]),
        disparity_check=disparity_check(meas, st),
        monte_carlo=mc, sensitivity=sens)
    # error growth: dZ/Z = Z * dd / (f B)
    fB = np.mean([r["f_rect_px"] * r["baseline_mm"] for r in pairs])
    s["error_model"] = dict(fB_px_mm=float(fB), formula="dZ/Z = Z * dd / (f B)",
                            pct_per_px=[dict(Z_m=z, pct=float(100 * z * 1000 / fB)) for z in (1, 1.5, 2, 3, 4)])
    for f, key in (("output/room/room.json", "room"), ("output/tests/tests.json", "tests"),
                   ("output/tests/room_test.json", "room_test")):
        pth = os.path.join(C.HERE, f)
        if os.path.exists(pth):
            s[key] = load(pth)
    s["references"] = load(os.path.join(C.DATA, "references.json"))
    return s


# ------------------------------------------------------------------
# figures
# ------------------------------------------------------------------
def figures(s):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    C.chart_style(plt)
    pairs = s["pairs"]
    exact = [r for r in pairs if not r["tape_Z_approx"]]

    # 1. depth error against distance, with the error model for constant disparity offsets
    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    fB = s["error_model"]["fB_px_mm"]
    z = np.linspace(0.9, 3.4, 100)
    for dd, ls in ((5, ":"), (10, "--"), (15, "-.")):
        ax.plot(z, 100 * (1 / (1 - dd * z * 1000 / fB) - 1), color=C.MUTED, lw=1, ls=ls)
        ax.text(3.43, 100 * (1 / (1 - dd * 3.4 * 1000 / fB) - 1), f"disparity short\nby {dd} px", color=C.INK2, fontsize=8, va="center")
    zz = np.array([r["tape_Z_mm"] / 1000 for r in exact]); ee = np.array([r["Z_error_pct"] for r in exact])
    sd = np.array([s["monte_carlo"][r["id"]]["Z_sd_pct"] for r in exact])
    ax.errorbar(zz, ee, yerr=sd, fmt="o", color=C.BLUE, ms=8, mec=C.SURFACE, mew=2, capsize=3, lw=1.2, zorder=3)
    offs = {"clarinet": (10, -12, "left"), "cylinder": (10, 2, "left"), "triangle": (10, -10, "left"),
            "alto": (10, -3, "left"), "tenor": (-10, 6, "right")}
    for r, x, y in zip(exact, zz, ee):
        dx, dy, ha = offs.get(r["id"], (8, -3, "left"))
        ax.annotate(r["label"].split(" (")[0], (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=8.5, color=C.INK, ha=ha)
    ax.axhline(0, color=C.AXIS, lw=1)
    ax.set_xlabel("Tape distance to the object (m)"); ax.set_ylabel("Stereo depth error (%)")
    ax.set_xlim(0.9, 3.95); ax.set_title("Depth error grows with distance (bars: \u00b11 s.d. from board-corner noise)", loc="left", fontsize=10.5, color=C.INK)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "chart_depth_error.png"), dpi=170); plt.close(fig)

    # 2. size error per measurement: stereo vs Module 2 (tape Z), horizontal grouped bars
    labels, st, m2 = [], [], []
    for r in pairs:
        t = r["truth"]
        nm = r["label"].split(" (")[0].replace(" saxophone", " sax")
        if r["shape"] == "rectangle":
            for k in ("width", "height"):
                labels.append(f"{nm} {k}" + (" (approximate Z*)" if r["tape_Z_approx"] else ""))
                st.append(r["errors_pct"][k]); m2.append(r["module2_errors_pct"][k])
        elif r["shape"] == "circle":
            labels.append("Coffee can diameter"); st.append(r["errors_pct"]["diameter"]); m2.append(r["module2_errors_pct"]["diameter"])
        else:
            for name, a, b in zip(t["edge_names"], r["errors_pct"]["edges"], r["module2_errors_pct"]["edges"]):
                labels.append(f"Triangle {name}"); st.append(a); m2.append(b)
    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(7.6, 5.6))
    ax.barh(y - 0.2, st, 0.38, color=C.BLUE, label="Stereo (Z from the photos)")
    ax.barh(y + 0.2, m2, 0.38, color=C.ORANGE, label="Module 2 (Z by tape)")
    ax.axvline(0, color=C.AXIS, lw=1)
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=8.5); ax.invert_yaxis()
    ax.set_xlabel("Size error (%)"); ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(axis="y", visible=False)
    ax.set_title("Size error per measurement", loc="left", fontsize=11, color=C.INK)
    fig.tight_layout()
    if any(r["tape_Z_approx"] for r in pairs):
        ax.text(0, -0.15, "* tape distance only approximate, so the Module 2 bar is not a fair comparison",
                transform=ax.transAxes, fontsize=7.5, color=C.INK2)
        fig.subplots_adjust(bottom=0.14)
    fig.savefig(os.path.join(OUT, "chart_size_error.png"), dpi=170); plt.close(fig)

    # 3. lens-model sensitivity: depth error per pair for each model
    sens = s["sensitivity"]
    order = ["k5", "k4", "k2", "k1", "module2", "none"]
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    ids = [r["id"] for r in exact]
    ypos = np.arange(len(order))
    cols = [C.BLUE, C.ORANGE, C.AQUA, C.INK2, C.MUTED]
    for j, pid in enumerate(ids):
        ax.scatter([sens[m]["pairs"][pid]["Z_error_pct"] for m in order], ypos + (j - 2) * 0.1, s=38, color=cols[j % 5],
                   edgecolor=C.SURFACE, lw=1.5, label=next(r["label"] for r in exact if r["id"] == pid).split(" (")[0], zorder=3)
    ax.axvline(0, color=C.AXIS, lw=1)
    lab = {"k5": "5 terms (chosen)", "k4": "4 terms", "k2": "2 terms", "k1": "1 term", "module2": "Module 2 as delivered", "none": "no distortion"}
    ax.set_yticks(ypos); ax.set_yticklabels([f"{lab[m]}\n" + (f"cross-validated {sens[m]['cv_rms_px']:.2f} px" if m.startswith("k") else "not refitted (comparison)")
                                             for m in order], fontsize=8)
    ax.invert_yaxis(); ax.set_xlabel("Stereo depth error (%)")
    ax.legend(fontsize=8, loc="lower right"); ax.set_title("Same photos, different lens models", loc="left", fontsize=11, color=C.INK)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "chart_lens_models.png"), dpi=170); plt.close(fig)

    # 4. the overlays: a 2-column grid of equal tiles (each tile: left | right, rectified)
    TW, TH = 760, 430
    tiles = []
    for r in pairs:
        im = cv2.imread(os.path.join(C.OUT, "measurements", r["overlay"]))
        sc = min(TW / im.shape[1], (TH - 34) / im.shape[0])
        im = cv2.resize(im, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
        tile = np.full((TH, TW, 3), 252, np.uint8)
        y0, x0 = 34, (TW - im.shape[1]) // 2
        tile[y0:y0 + im.shape[0], x0:x0 + im.shape[1]] = im
        cv2.putText(tile, f"{r['label']}: left | right", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (11, 11, 11), 1, cv2.LINE_AA)
        tiles.append(tile)
    if len(tiles) % 2:
        tiles.append(np.full((TH, TW, 3), 252, np.uint8))
    gap = np.full((TH, 14, 3), 252, np.uint8)
    rows = [np.hstack([tiles[i], gap, tiles[i + 1]]) for i in range(0, len(tiles), 2)]
    grid = np.vstack([np.vstack([rw, np.full((10, rw.shape[1], 3), 252, np.uint8)]) for rw in rows])
    cv2.imwrite(os.path.join(OUT, "fig_pairs.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 85])


# ------------------------------------------------------------------
# web demo assets
# ------------------------------------------------------------------
def export_demo(meas):
    """Half-size rectified photos and the stored outlines (rectified, full-size pixels) for the web page's demo."""
    out = os.path.join(C.OUT, "demo")
    for p in C.pairs():
        d = os.path.join(out, p["id"]); os.makedirs(d, exist_ok=True)
        S = SM.StereoPair(p["id"])
        for side, name in (("left", "L"), ("right", "R")):
            im = S.rect(side, color=True)
            cv2.imwrite(os.path.join(d, f"{name}.jpg"), cv2.resize(im, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA),
                        [cv2.IMWRITE_JPEG_QUALITY, 85])
        ann = p["annotation"]
        stored = (S.to_rect(ann["rim"]) if p["shape"] == "circle" else S.to_rect(ann["corners"])).tolist()
        m = meas[p["id"]]
        C.save_json(dict(id=p["id"], label=p["label"], shape=p["shape"], scale=0.5, width=C.IMAGE_SIZE[0], height=C.IMAGE_SIZE[1],
                         stored=stored, truth=p["truth"], tape_Z_mm=p["tape_Z_mm"], tape_Z_approx=bool(p.get("tape_Z_approx")),
                         f_px=m["rectified"]["f_px"], baseline_mm=m["rectified"]["baseline_mm"],
                         edge_order=ann.get("edge_order"), left=p["left"], right=p["right"]), os.path.join(d, "meta.json"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rerun", action="store_true")
    ap.add_argument("--figures-only", action="store_true")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    cache = os.path.join(OUT, "_cache.json")
    if not a.figures_only:
        if a.rerun or not os.path.exists(os.path.join(C.CAL_DIR, "stereo_pairs.json")):
            run("calibrate_stereo.py")
        run("stereo_measure.py")
        run(os.path.join("tests", "test_stereo.py"))
        if a.rerun or not os.path.exists(os.path.join(C.OUT, "tests", "room_test.json")):
            run(os.path.join("tests", "test_room.py"))
        if os.path.exists(os.path.join(C.DATA, "room", "room.json")):
            run(os.path.join("room", "room_dims.py"))
        print("Lens-model sensitivity ...")
        sens = sensitivity()
        print("Monte Carlo ...")
        meas = load(os.path.join(C.OUT, "measurements", "measurements.json"))["pairs"]
        mc = monte_carlo(meas)
        print("Extrinsics from the scene (independent check) ...")
        scene = scene_variant(meas)
        C.save_json(dict(sensitivity=sens, monte_carlo=mc, scene=scene), cache)
        export_demo(meas)
    c = load(cache)
    s = build_summary(c["sensitivity"], c["monte_carlo"])
    s["scene_extrinsics"] = c.get("scene")
    C.save_json(s, os.path.join(OUT, "summary.json"))
    figures(s)
    o = s["overall"]
    print(f"Stereo: {o['n_measurements']} measurements, mean |error| {o['stereo_mape']:.1f}%, median {o['stereo_median']:.1f}%, "
          f"worst {o['stereo_worst']:.1f}%;  Module 2 on the same outlines: {o['module2_mape']:.1f}%")


if __name__ == "__main__":
    main()
