"""
README
------
Purpose
    Measures a room (length, width, height) and its door and window from ONE handheld video walked around the
    room, with the checkerboard taped flat on a wall for the scale. Structure from motion (derived in the PDF report):

    1  Frames are undistorted with the Module 6 video-mode calibration (1080p, 30 fps, main 1x camera).
    2  Tracking: Shi-Tomasi corners, pyramidal Lucas-Kanade frame to frame with a forward-backward check (points
       that do not come back within 1 px are dropped). A keyframe is taken when the median motion since the
       last keyframe exceeds KEY_MOTION px (or 20 px once fewer than 40 % of MAX_CORNERS tracks are left); new
       corners are added in empty parts of each keyframe.
    3  Initial pair: chosen anywhere in the walk, with enough parallax and NOT dominated by one plane (a
       homography may explain at most 90 % of the essential-matrix inliers; the walk starts at a flat wall,
       which is a degenerate start). Essential matrix (five-point, RANSAC), pose, triangulation.
    4  The other keyframes, forward then backward from the initial pair: pose by perspective-n-point (RANSAC)
       from points already in 3-D; new points triangulated from all registered keyframes that see them when
       some pair of rays meets at more than MIN_ANGLE degrees. When a keyframe cannot be placed (turning at a
       corner: no new points), it is placed by its rotation from the previous one (homography H = K R K^-1,
       same center) and corrected later. Local bundle adjustment (the latest 20 keyframes) every BA_EVERY
       keyframes, global bundle adjustment at the end.
       Long walks (more than SEG_LEN keyframes): overlapping stretches of SEG_LEN keyframes are reconstructed
       independently (cached, two at a time) and joined by the similarity given by the keyframes they share: the
       rotation from the shared cameras' orientations, scale and offset from their centers (shared 3-D points,
       Umeyama with RANSAC, as a fallback); a global bundle adjustment then refines all cameras and points.
       Bundle adjustment every BA_EVERY keyframes and at the end (robust soft-L1, sparse Jacobian).
    5  Scale: in keyframes where the 9 x 6 board is seen, PnP gives the camera's metric position relative to the
       board. Ratios of metric to reconstructed distances between such keyframes give the scale (median).
    6  The room (room_manhattan): only well-measured points are used (seen from at least 5 keyframes, rays
       meeting at 5 degrees or more; points from nearly parallel rays streak far beyond the walls). The vertical
       is the camera's average 'up' (the phone is held upright). Walls are assumed to run in two perpendicular
       directions; the direction is the angle that makes the horizontal histograms of the points sharpest. On
       each side of the camera's path the strongest histogram peak is the wall; length and width = distance
       between opposite walls. Height = between the lowest and highest strong peaks of the height histogram.
       (room_dimensions, the earlier sequential-RANSAC-plane version, is kept: the synthetic test runs both.)
    7  Scale drift: for each run of keyframes that sees the board, the similarity from the reconstruction to
       the board's metric frame (board_block_sims). Different scales in different runs = drift.
    8  Door and window where the scale is known (local_board_check): a stretch of SEG_LEN keyframes that sees the
       board is put in the board's metric frame and refined by bundle adjustment with the 54 board corners as
       fixed points (board_anchor). An opening on the board's wall ("on_board_wall" in room.json) is measured by
       intersecting its corners' rays with that wall, which in the board frame is exactly the plane z = 0.

Result on IMG_0515 (honest summary, numbers in output/room/room.json)
    All 475 keyframes are placed (2.7 px reprojection error), but the scale is not carried around the room: the
    board's three sightings give 0.0316, 0.0137 and 0.0075 m per reconstruction unit (a 4x drift). The camera
    walked about 1 m from the walls with a 38-degree-tall view and turned at the corners almost in place; turns
    without sideways motion give no parallax, so each corner restarts the scale. The room's length, width and
    height are therefore wrong (-12 %, -37 %, -57 %; the floor is almost never in view, so the height is not
    really measured). Where the board fixes the scale, the closed door's width comes out at 0.789 m against
    0.762 m by tape (+3.5 %). The synthetic room (tests/test_room.py) checks the code itself (within 0.5 %).

    Caches in output/room/ (all committed): tracks_<video>.npz (the tracking), segments_<video>/seg_<a>_<b>.npz (each
    stretch), sfm_<video>.npz (the joined reconstruction), local_<a>_<b>.npz (board-anchored stretches). The video is
    read only when tracks_<video>.npz is missing or with --retrack; a stretch is reconstructed only when its
    seg_*.npz is missing. The stretch caches are named by keyframe index and belong to the tracks they were made
    from: after --retrack, delete segments_<video>/, sfm_<video>.npz and local_*.npz (re-tracking IMG_0515 with
    OpenCV 5.1 gave 474 keyframes instead of the committed 475).

Usage
    python room/room_dims.py                  # cached tracks and stretches -> joined again by the global bundle
                                              # adjustment (about 45 s) -> output/room/room.json, points.ply, figure
    python room/room_dims.py --measure-only   # reuse sfm_<video>.npz as well; redo scale, walls and openings (seconds)
    python room/room_dims.py --retrack        # track the video again (needs data/room/<video>), save the keyframes
    python room/room_dims.py --retrack --keyframes   # only track and save keyframes/*.jpg (to pick door/window
                                              # corners); without --retrack the cached tracks have no images, so
                                              # --keyframes saves nothing
    As a library: reconstruct, board_scale, room_dimensions, opening_size, well_measured and room_manhattan are used
    by tests/test_room.py.

Inputs   data/room/room.json   {"video": "IMG_xxxx.mov", "tape": {...}, "openings": {...}}
         data/room/<video>     the original recording (not in the repository: too large; only for --retrack)
         data/video_calibration.json  (Module 6)
Outputs  output/room/room.json, fig_room_plan.png, points.ply, the caches above, keyframes/k<keyframe>_f<frame>.jpg
         (only when the video is tracked)

Requirements: numpy, opencv-python, scipy
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as Rot
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import m7_common as C  # noqa: E402

OUT = os.path.join(C.OUT, "room")
KEY_MOTION = 50.0       # px median motion between keyframes
MIN_ANGLE = 1.5         # deg, triangulation angle
BA_EVERY = 10
PLANE_THR = 0.02        # m
MAX_CORNERS = 1500
CORNER_QUALITY = 0.004  # low: plain painted block walls have weak corners
PNP_PX = 4.0            # video frames are stabilized and rolling-shutter: allow a few px
TRI_PX = 7.0


# ------------------------------------------------------------------
# camera
# ------------------------------------------------------------------
def video_intrinsics():
    c = json.load(open(os.path.join(C.DATA, "video_calibration.json")))
    return np.array(c["K"]), np.array(c["dist"])


def project(X, rvec, t, K):
    R, _ = cv2.Rodrigues(rvec)
    Xc = X @ R.T + t
    p = Xc @ K.T
    return p[:, :2] / p[:, 2:3], Xc[:, 2]


def centre(rvec, t):
    R, _ = cv2.Rodrigues(rvec)
    return -R.T @ t


# ------------------------------------------------------------------
# tracking (real video)
# ------------------------------------------------------------------
def track_video(path, K, dist, stride=1, max_frames=None, board_every=3):
    """Returns keyframes: list of dict(frame, ids, pts (undistorted px), gray) and board detections."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(path)
    lk = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    next_id = 0
    prev, pts, ids = None, None, None
    key_pts = None
    keys, boards = [], {}
    i = -1
    while True:
        ok, frame = cap.read()
        if not ok or (max_frames and i >= max_frames):
            break
        i += 1
        if i % stride:
            continue
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if prev is None:
            pts = cv2.goodFeaturesToTrack(g, MAX_CORNERS, CORNER_QUALITY, 10).reshape(-1, 2)
            ids = np.arange(len(pts)); next_id = len(pts)
            key_pts = dict(zip(ids, pts))
            keys.append(_key(i, ids, pts, g, K, dist))
            prev = g
            continue
        p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, g, pts.astype(np.float32), None, **lk)
        p0, st2, _ = cv2.calcOpticalFlowPyrLK(g, prev, p1, None, **lk)
        good = (st.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm(p0 - pts, axis=1) < 1.0)
        pts, ids = p1[good].reshape(-1, 2), ids[good]
        motion = np.median([np.linalg.norm(p - key_pts[k]) for k, p in zip(ids, pts) if k in key_pts]) if len(ids) else 1e9
        if motion > KEY_MOTION or (len(ids) < 0.4 * MAX_CORNERS and motion > 20):
            mask = np.full(g.shape, 255, np.uint8)
            for x, y in pts:
                cv2.circle(mask, (int(x), int(y)), 14, 0, -1)
            new = cv2.goodFeaturesToTrack(g, MAX_CORNERS - len(pts), CORNER_QUALITY, 10, mask=mask)
            if new is not None:
                new = new.reshape(-1, 2)
                pts = np.vstack([pts, new]); ids = np.r_[ids, np.arange(next_id, next_id + len(new))]; next_id += len(new)
            key_pts = dict(zip(ids, pts))
            keys.append(_key(i, ids, pts, g, K, dist))
            if len(keys) % board_every == 0 or len(keys) < 10:
                ok_b, cr = C.find_board(g)
                if ok_b:
                    boards[len(keys) - 1] = cv2.undistortPoints(cr.reshape(-1, 1, 2), K, dist, P=K).reshape(-1, 2)
        prev = g
    return keys, boards


def _key(i, ids, pts, g, K, dist):
    und = cv2.undistortPoints(pts.reshape(-1, 1, 2).astype(np.float64), K, dist, P=K).reshape(-1, 2)
    return dict(frame=i, ids=np.asarray(ids), pts=und, raw=np.asarray(pts), gray=g)


# ------------------------------------------------------------------
# structure from motion
# ------------------------------------------------------------------
def triangulate(K, poses, obs_list):
    """Multi-view linear triangulation. obs_list: list of (keyframe index, (u, v))."""
    A = []
    for k, (u, v) in obs_list:
        R, _ = cv2.Rodrigues(poses[k][0]); P = K @ np.hstack([R, poses[k][1].reshape(3, 1)])
        A += [u * P[2] - P[0], v * P[2] - P[1]]
    _, _, vt = np.linalg.svd(np.array(A))
    X = vt[-1]
    return X[:3] / X[3]


def ray_angle(K, poses, X, ka, kb):
    ca, cb = centre(*poses[ka]), centre(*poses[kb])
    a, b = X - ca, X - cb
    return np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1)))


def bundle_adjust(K, poses, points, obs, fixed=(0,), iters=60, gauge=None):
    """poses: {k: (rvec, t)}, points: {pid: X}, obs: list of (k, pid, u, v)."""
    ks = sorted(poses); kix = {k: i for i, k in enumerate(ks)}
    pids = sorted(points); pix = {p: i for i, p in enumerate(pids)}
    obs = [o for o in obs if o[0] in kix and o[1] in pix]
    oc = np.array([kix[o[0]] for o in obs]); op = np.array([pix[o[1]] for o in obs]); uv = np.array([[o[2], o[3]] for o in obs])
    free = np.array([k not in fixed for k in ks])
    nc, npnt = len(ks), len(pids)
    cam0 = np.array([np.r_[poses[k][0].ravel(), poses[k][1].ravel()] for k in ks])
    x0 = np.r_[cam0[free].ravel(), np.array([points[p] for p in pids]).ravel()]
    fidx = np.cumsum(free) - 1
    ga, gb = (kix[gauge[0]], kix[gauge[1]]) if gauge else (0, 1)
    d_ref = np.linalg.norm(centre(*poses[ks[gb]]) - centre(*poses[ks[ga]]))

    def unpack(x):
        cams = cam0.copy()
        cams[free] = x[:free.sum() * 6].reshape(-1, 6)
        return cams, x[free.sum() * 6:].reshape(-1, 3)

    def resid(x):
        cams, X = unpack(x)
        R = np.array([cv2.Rodrigues(c[:3])[0] for c in cams])
        Xc = np.einsum("nij,nj->ni", R[oc], X[op]) + cams[oc, 3:]
        p = Xc @ K.T
        r = (p[:, :2] / p[:, 2:3] - uv).ravel()
        # gauge: keep the distance between the first two cameras (the scale comes from the board later)
        c0, c1 = -R[ga].T @ cams[ga, 3:], -R[gb].T @ cams[gb, 3:]
        return np.r_[r, 100.0 * (np.linalg.norm(c1 - c0) - d_ref)]

    m = len(obs) * 2 + 1
    S = lil_matrix((m, len(x0)), dtype=int)
    for j in range(len(obs)):
        if free[oc[j]]:
            S[2 * j:2 * j + 2, fidx[oc[j]] * 6:fidx[oc[j]] * 6 + 6] = 1
        S[2 * j:2 * j + 2, free.sum() * 6 + op[j] * 3:free.sum() * 6 + op[j] * 3 + 3] = 1
    for k in (ga, gb):
        if free[k]:
            S[m - 1, fidx[k] * 6:fidx[k] * 6 + 6] = 1
    r = least_squares(resid, x0, jac_sparsity=S, loss="soft_l1", f_scale=1.5, x_scale="jac", max_nfev=iters, method="trf")
    cams, X = unpack(r.x)
    res = resid(r.x)[:-1].reshape(-1, 2)
    for i, k in enumerate(ks):
        poses[k] = (cams[i, :3].copy(), cams[i, 3:].copy())
    for i, p in enumerate(pids):
        points[p] = X[i]
    return float(np.sqrt((res ** 2).sum(1).mean()))


def local_ba(K, poses, points, tracks, window, iters=25):
    """Bundle adjustment of the latest keyframes only: the window's cameras and the points they see are free;
    every other camera that sees those points is held fixed (keeps the cost flat as the walk gets longer)."""
    win = set(window)
    pids = [pid for pid in points if any(k in win for k in tracks[pid])]
    cams = sorted({k for pid in pids for k in tracks[pid] if k in poses})
    sub_p = {k: poses[k] for k in cams}
    sub_x = {pid: points[pid] for pid in pids}
    obs = [(k, pid, *tracks[pid][k]) for pid in pids for k in tracks[pid] if k in sub_p]
    fixed = tuple(k for k in cams if k not in win)
    if len(cams) < 2 or not fixed:
        return None
    rms = bundle_adjust(K, sub_p, sub_x, obs, fixed=fixed, iters=iters, gauge=(fixed[0], cams[-1] if cams[-1] != fixed[0] else cams[0]))
    poses.update(sub_p); points.update(sub_x)
    return rms


def rotation_fallback(K, poses, tracks, k, kp, min_common=30):
    """Pose of keyframe k from keyframe kp by a pure rotation: H = K R K^-1 fitted to their common tracks."""
    if kp not in poses:
        return None
    common = [pid for pid, ob in tracks.items() if k in ob and kp in ob]
    if len(common) < min_common:
        return None
    a = np.array([tracks[p][kp] for p in common]); b = np.array([tracks[p][k] for p in common])
    H, m = cv2.findHomography(a, b, cv2.RANSAC, 3.0)
    if H is None or m.sum() < min_common:
        return None
    Rr = np.linalg.inv(K) @ H @ K
    U, _, Vt = np.linalg.svd(Rr)
    Rr = U @ Vt
    if np.linalg.det(Rr) < 0:
        return None
    Rp, _ = cv2.Rodrigues(poses[kp][0])
    Cp = centre(*poses[kp])
    Rk = Rr @ Rp
    return cv2.Rodrigues(Rk)[0].ravel(), -Rk @ Cp


def reconstruct(keys, K, verbose=True):
    """Incremental SfM over keyframes. keys: list of dict(ids, pts). Returns poses, points, observations."""
    tracks = {}
    for k, kf in enumerate(keys):
        for pid, p in zip(kf["ids"], kf["pts"]):
            tracks.setdefault(int(pid), {})[k] = p
    # initial pair: anywhere in the walk; enough parallax and NOT one plane (the walk starts at a flat wall)
    poses, points = {}, {}
    best = None
    n = len(keys)
    for ka in range(0, n - 3, 2):
        for kb in range(ka + 3, min(n, ka + 16), 2):
            common = [pid for pid in tracks if ka in tracks[pid] and kb in tracks[pid]]
            if len(common) < 80:
                break
            pa = np.array([tracks[p][ka] for p in common]); pb = np.array([tracks[p][kb] for p in common])
            if np.median(np.linalg.norm(pa - pb, axis=1)) < 40:
                continue
            _, mh = cv2.findHomography(pa, pb, cv2.RANSAC, 2.0)
            E, me = cv2.findEssentialMat(pa, pb, K, cv2.RANSAC, 0.999, 1.0)
            if E is None or E.shape != (3, 3) or mh is None:
                continue
            h_ratio = mh.sum() / max(me.sum(), 1)
            if h_ratio > 0.9:
                continue
            # score = points that would actually triangulate: in front of both cameras, rays apart > MIN_ANGLE
            _, Rt, tt, mk = cv2.recoverPose(E, pa, pb, K, mask=me.copy())
            sel = mk.ravel() > 0
            if sel.sum() < 30:
                continue
            P0 = K @ np.hstack([np.eye(3), np.zeros((3, 1))]); P1 = K @ np.hstack([Rt, tt])
            Xh = cv2.triangulatePoints(P0, P1, pa[sel].T, pb[sel].T); X = (Xh[:3] / Xh[3]).T
            c1 = (-Rt.T @ tt).ravel()
            v0 = X / np.linalg.norm(X, axis=1, keepdims=True); v1 = (X - c1) / np.linalg.norm(X - c1, axis=1, keepdims=True)
            ang = np.degrees(np.arccos(np.clip((v0 * v1).sum(1), -1, 1)))
            z1 = (X @ Rt.T + tt.ravel())[:, 2]
            score = int(((ang > MIN_ANGLE) & (X[:, 2] > 0) & (z1 > 0)).sum())
            if score >= 40 and (best is None or score > best[0]):
                best = (score, ka, kb, common, pa, pb, E, me)
    if best is None:
        raise RuntimeError("no keyframe pair with enough parallax: the video needs sideways motion, not only turning")
    _, ka0, kb0, common, pa, pb, E, me = best
    nin, R, t, msk2 = cv2.recoverPose(E, pa, pb, K, mask=me)
    poses[ka0] = (np.zeros(3), np.zeros(3))
    poses[kb0] = (cv2.Rodrigues(R)[0].ravel(), t.ravel())
    for pid, ok in zip(common, msk2.ravel()):
        if ok:
            X = triangulate(K, poses, [(ka0, tracks[pid][ka0]), (kb0, tracks[pid][kb0])])
            if ray_angle(K, poses, X, ka0, kb0) > MIN_ANGLE * 0.5:
                points[pid] = X
    if verbose:
        print(f"  initial pair {ka0}-{kb0}: {len(points)} points")
    obs = lambda: [(k, pid, *tracks[pid][k]) for pid in points for k in tracks[pid] if k in poses]
    gauge = (ka0, kb0)
    bundle_adjust(K, poses, points, obs(), fixed=(ka0,), gauge=gauge)
    order = list(range(ka0 + 1, kb0)) + list(range(kb0 + 1, n)) + list(range(ka0 - 1, -1, -1))
    added, n_fallback, prev_added = 0, 0, kb0
    inserted = [ka0, kb0]
    for k in order:
        if k == ka0 - 1:
            prev_added = ka0                     # going backward now: start from the initial pair again
        ids3 = [pid for pid in tracks if k in tracks[pid] and pid in points]
        if len(ids3) < 12:
            fb = rotation_fallback(K, poses, tracks, k, prev_added)
            if fb is None:
                if verbose:
                    print(f"  keyframe {k}: only {len(ids3)} known points, skipped")
                continue
            poses[k] = fb; prev_added = k; added += 1; n_fallback += 1; inserted.append(k)
            continue
        X = np.array([points[p] for p in ids3]); x = np.array([tracks[p][k] for p in ids3])
        ok, rv, tv, inl = cv2.solvePnPRansac(X, x, K, None, reprojectionError=PNP_PX, iterationsCount=300,
                                             flags=cv2.SOLVEPNP_SQPNP)
        if ok and inl is not None and len(inl) >= 10:
            rv, tv = cv2.solvePnPRefineLM(X[inl.ravel()], x[inl.ravel()], K, None, rv, tv)
            pr, _ = cv2.projectPoints(X[inl.ravel()], rv, tv, K, None)
            ok = np.sqrt(((pr.reshape(-1, 2) - x[inl.ravel()]) ** 2).sum(1).mean()) < PNP_PX   # never trust "ok" alone
        if not ok or inl is None or len(inl) < 10:
            # turning at a corner: almost no translation, so no new 3-D points and PnP runs dry. Place the
            # keyframe by its rotation from the nearest registered one (homography H = K R K^-1, same center);
            # bundle adjustment corrects the position once new points exist.
            fb = rotation_fallback(K, poses, tracks, k, prev_added)
            if fb is None:
                if verbose:
                    print(f"  keyframe {k}: PnP failed, rotation fallback failed, skipped")
                continue
            rv, tv = fb
            n_fallback += 1
        poses[k] = (np.asarray(rv).ravel(), np.asarray(tv).ravel())
        prev_added = k
        added += 1
        inserted.append(k)
        # new points: seen now and in earlier registered keyframes with a wide enough angle
        for pid, ob in tracks.items():
            if pid in points or k not in ob:
                continue
            ks_ = [kk for kk in ob if kk in poses]
            if len(ks_) < 2:
                continue
            Xn = triangulate(K, poses, [(kk, ob[kk]) for kk in ks_])
            if max(ray_angle(K, poses, Xn, kk, k) for kk in ks_ if kk != k) < MIN_ANGLE:
                continue
            good = True
            for kk in ks_:
                p, z = project(Xn[None], *poses[kk], K)
                if z[0] <= 0 or np.linalg.norm(p[0] - ob[kk]) > TRI_PX:
                    good = False
                    break
            if good:
                points[pid] = Xn
        if added % BA_EVERY == 0:
            rms = local_ba(K, poses, points, tracks, inserted[-2 * BA_EVERY:])
            if verbose and rms is not None:
                print(f"  {len(poses)} keyframes: {len(points)} points, local BA rms {rms:.2f} px")
    rms = bundle_adjust(K, poses, points, obs(), iters=120, fixed=(ka0,), gauge=gauge)
    # drop points with large reprojection error, adjust once more
    bad = set()
    for k_, pid, u, v in obs():
        p, z = project(points[pid][None], *poses[k_], K)
        if z[0] <= 0 or np.linalg.norm(p[0] - [u, v]) > 1.5 * TRI_PX:
            bad.add(pid)
    for pid in bad:
        points.pop(pid, None)
    rms = bundle_adjust(K, poses, points, obs(), iters=80, fixed=(ka0,), gauge=gauge)
    if verbose:
        print(f"  final: {len(poses)} keyframes ({n_fallback} placed by rotation first), {len(points)} points, reprojection rms {rms:.2f} px")
    return poses, points, dict(rms_px=rms, n_keyframes=len(poses), n_keyframes_total=n, n_rotation_fallback=n_fallback,
                               n_points=len(points), n_obs=len(obs()))


# ------------------------------------------------------------------
# long walks: overlapping segments, then joined
# ------------------------------------------------------------------
SEG_LEN, SEG_STEP = 60, 25


def umeyama(A, B):
    """Similarity (s, R, t) with B ~ s R A + t (least squares, Umeyama's method)."""
    ma, mb = A.mean(0), B.mean(0)
    Ac, Bc = A - ma, B - mb
    U, D, Vt = np.linalg.svd(Bc.T @ Ac / len(A))
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    s = np.trace(np.diag(D) @ S) / ((Ac ** 2).sum() / len(A))
    return s, R, mb - s * R @ ma


def robust_similarity(A, B, thr_rel=0.03, iters=300, rng=np.random.default_rng(0)):
    """RANSAC over 3-point samples, threshold relative to the point spread; refit on inliers."""
    spread = np.median(np.linalg.norm(B - B.mean(0), axis=1))
    best = None
    for _ in range(iters):
        i = rng.choice(len(A), 3, replace=False)
        try:
            s, R, t = umeyama(A[i], B[i])
        except np.linalg.LinAlgError:
            continue
        err = np.linalg.norm((s * (R @ A.T)).T + t - B, axis=1)
        inl = err < thr_rel * spread
        if best is None or inl.sum() > best.sum():
            best = inl
    s, R, t = umeyama(A[best], B[best])
    err = np.linalg.norm((s * (R @ A.T)).T + t - B, axis=1)
    return s, R, t, best, float(np.median(err[best]) / spread)


def _segment_job(args):
    a, b, sub, K, cache = args
    if cache and os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        return a, b, z["poses"].item(), z["points"].item(), z["info"].item()
    try:
        p_, x_, info = reconstruct(sub, K, verbose=False)
    except RuntimeError as e:
        p_, x_, info = {}, {}, dict(error=str(e), n_keyframes=0, n_points=0, n_rotation_fallback=0, rms_px=None)
    if cache:
        np.savez_compressed(cache, poses=np.array(p_, dtype=object), points=np.array(x_, dtype=object), info=np.array(info, dtype=object))
    return a, b, p_, x_, info


def join_by_cameras(gp, sp):
    """Similarity mapping segment coordinates onto the global ones from the keyframes both contain.
    World-to-camera poses: R_glob = R_seg R^T for the same camera, so R = R_glob^T R_seg (averaged by SVD);
    then the camera centers give scale and offset: C_glob = s R C_seg + t (medians, robust)."""
    ks = [k for k in sp if k in gp]
    if len(ks) < 5:
        return None
    M = np.zeros((3, 3))
    for k in ks:
        M += cv2.Rodrigues(gp[k][0])[0].T @ cv2.Rodrigues(sp[k][0])[0]
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        return None
    Cg = np.array([centre(*gp[k]) for k in ks]); Cs = np.array([centre(*sp[k]) for k in ks]) @ R.T
    dg, ds = Cg - np.median(Cg, 0), Cs - np.median(Cs, 0)
    sc = float(np.median(np.linalg.norm(dg, axis=1)) / max(np.median(np.linalg.norm(ds, axis=1)), 1e-12))
    t = np.median(Cg - sc * Cs, 0)
    ang = [np.degrees(np.linalg.norm(cv2.Rodrigues(cv2.Rodrigues(gp[k][0])[0].T @ cv2.Rodrigues(sp[k][0])[0] @ R.T)[0])) for k in ks]
    res = np.linalg.norm(Cg - (sc * Cs + t), axis=1)
    return sc, R, t, dict(n_cameras=len(ks), rot_spread_deg=float(np.median(ang)), centre_misfit_rel=float(np.median(res) / max(np.median(np.linalg.norm(dg, axis=1)), 1e-12)))


def reconstruct_segments(keys, K, verbose=True, cache_dir=None, workers=2):
    """Reconstruct overlapping stretches of SEG_LEN keyframes independently (cached, in parallel), then chain them:
    each stretch is mapped onto the map built so far by the similarity given by the keyframes they share (their
    orientations and centers; shared 3-D points as a fallback). A global bundle adjustment then refines everything."""
    n = len(keys)
    starts = list(range(0, max(1, n - SEG_LEN + SEG_STEP), SEG_STEP))
    jobs = []
    for a in starts:
        b = min(n, a + SEG_LEN)
        sub = [dict(ids=kf["ids"], pts=kf["pts"]) for kf in keys[a:b]]
        cache = os.path.join(cache_dir, f"seg_{a:04d}_{b:04d}.npz") if cache_dir else None
        jobs.append((a, b, sub, K, cache))
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
    if workers > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(workers) as pool:
            results = pool.map(_segment_job, jobs)
    else:
        results = [_segment_job(j) for j in jobs]
    poses, points, joins, segs = {}, {}, [], []
    for a, b, p_, x_, info in sorted(results, key=lambda r: r[0]):
        p_ = {k + a: v for k, v in p_.items()}
        segs.append(dict(range=[a, b], **{k: v for k, v in info.items() if not isinstance(v, (list, dict))}))
        if not p_ or info.get("n_rotation_fallback", 0) > 0.3 * max(info.get("n_keyframes", 1), 1) or info.get("n_points", 0) < 100:
            if verbose:
                print(f"  segment {a}-{b}: rejected ({info.get('error') or str(info.get('n_rotation_fallback')) + ' keyframes placed by rotation only, ' + str(info.get('n_points')) + ' points'})")
            joins.append(dict(range=[a, b], joined=False, reason="rejected"))
            continue
        if not poses:
            poses.update(p_); points.update(x_)
            if verbose:
                print(f"  segment {a}-{b}: {info['n_keyframes']} keyframes, {info['n_points']} points, rms {info['rms_px']:.2f} px (reference)")
            continue
        jc = join_by_cameras(poses, p_)
        how = "shared cameras"
        if jc is None:
            shared = [pid for pid in x_ if pid in points]
            if len(shared) < 20:
                if verbose:
                    print(f"  segment {a}-{b}: nothing shared with the map, not joined")
                joins.append(dict(range=[a, b], joined=False, reason="nothing shared"))
                continue
            sc, R, t, inl, rel = robust_similarity(np.array([x_[p] for p in shared]), np.array([points[p] for p in shared]))
            jinfo, how = dict(n_points=int(inl.sum()), rel_misfit=rel), "shared points"
        else:
            sc, R, t, jinfo = jc
        for k, (rv, tv) in p_.items():
            if k in poses:
                continue
            Rc, _ = cv2.Rodrigues(rv)
            Rn = Rc @ R.T
            poses[k] = (cv2.Rodrigues(Rn)[0].ravel(), sc * tv - Rn @ t)
        for pid, X in x_.items():
            if pid not in points:
                points[pid] = sc * R @ X + t
        joins.append(dict(range=[a, b], joined=True, how=how, scale=float(sc), **jinfo))
        if verbose:
            print(f"  segment {a}-{b}: {info['n_keyframes']} keyframes, rms {info['rms_px']:.2f} px; joined by {how}: {jinfo}")
    tracks = {}
    for k, kf in enumerate(keys):
        for pid, p in zip(kf["ids"], kf["pts"]):
            tracks.setdefault(int(pid), {})[k] = p
    obs = [(k, pid, *tracks[pid][k]) for pid in points for k in tracks.get(pid, {}) if k in poses]
    ks = sorted(poses)
    rms0 = None
    if verbose:
        print(f"  global bundle adjustment: {len(poses)} keyframes, {len(points)} points, {len(obs)} observations ...")
    rms = bundle_adjust(K, poses, points, obs, fixed=(ks[0],), iters=40, gauge=(ks[0], ks[min(5, len(ks) - 1)]))
    bad = set()
    for k_, pid, u, v in obs:
        p, z = project(points[pid][None], *poses[k_], K)
        if z[0] <= 0 or np.linalg.norm(p[0] - [u, v]) > 2 * TRI_PX:
            bad.add(pid)
    for pid in bad:
        points.pop(pid, None)
    obs = [o for o in obs if o[1] in points]
    rms = bundle_adjust(K, poses, points, obs, fixed=(ks[0],), iters=30, gauge=(ks[0], ks[min(5, len(ks) - 1)]))
    if verbose:
        print(f"  final: {len(poses)}/{n} keyframes, {len(points)} points, reprojection rms {rms:.2f} px")
    return poses, points, dict(rms_px=rms, n_keyframes=len(poses), n_keyframes_total=n, n_points=len(points), n_obs=len(obs),
                               segments=segs, joins=joins, method="overlapping segments joined by similarity, then global bundle adjustment")


# ------------------------------------------------------------------
# loop closure on the board
# ------------------------------------------------------------------
def _board_blocks(boards, poses, gap=20):
    ks = sorted(k for k in boards if k in poses)
    blocks, cur = [], [ks[0]]
    for k in ks[1:]:
        if k - cur[-1] > gap:
            blocks.append(cur); cur = [k]
        else:
            cur.append(k)
    return blocks + [cur]


def board_block_sims(poses, boards, K, verbose=False):
    """For each run of keyframes that see the board: the similarity (R, scale, shift) taking the reconstruction
    onto the board's metric frame. Rotation: mean of R_board^T R_sfm over the run; scale and shift: least squares
    on the camera centers. Different scales for different runs = scale drift of the reconstruction."""
    from scipy.spatial.transform import Rotation as Rot_
    obj = C.board_points() / 1000.0
    pnp = {}
    for k, c in boards.items():
        if k in poses:
            ok, rv, tv = cv2.solvePnP(obj, c, K, None, flags=cv2.SOLVEPNP_SQPNP)
            rv, tv = cv2.solvePnPRefineLM(obj, c, K, None, rv, tv)
            pnp[k] = (cv2.Rodrigues(rv)[0], tv.ravel())
    sims, idx, rep = [], [], []
    for blk in _board_blocks(boards, poses):
        Rs = []; Cs = []; Cb = []
        for k in blk:
            Rsk = cv2.Rodrigues(poses[k][0])[0]; Rb, tb = pnp[k]
            Rs.append(Rb.T @ Rsk); Cs.append(centre(*poses[k])); Cb.append(-Rb.T @ tb)
        R = Rot_.from_matrix(np.array(Rs)).mean().as_matrix()
        Cs, Cb = np.array(Cs), np.array(Cb)
        a, b = Cs - Cs.mean(0), Cb - Cb.mean(0)
        sc = float(np.sum(b * (a @ R.T)) / np.sum(a * a))
        tau = Cb.mean(0) - sc * R @ Cs.mean(0)
        res = np.linalg.norm(Cb - (sc * Cs @ R.T + tau), axis=1)
        sims.append((R, sc, tau)); idx.append(float(np.mean(blk)))
        rep.append(dict(keyframes=[int(blk[0]), int(blk[-1])], n=len(blk), scale_m_per_unit=sc,
                        board_moved_m=float(np.linalg.norm(b, axis=1).max() * 2), centre_misfit_mm=float(1000 * res.mean())))
        if verbose:
            print(f"  board block {blk[0]}-{blk[-1]} ({len(blk)} keyframes): scale {sc:.5f} m/unit, center fit {1000*res.mean():.0f} mm")
    return pnp, sims, idx, rep


def board_anchor(poses, points, keys, boards, K, iters=60, verbose=True):
    """Put the reconstruction in the board's metric frame and close the loop.
    The board is seen several times along the walk (start, middle, end). For each sighting block, PnP gives the
    metric camera poses relative to the board; a similarity (rotation from the camera rotations, then scale and
    shift from the camera centers) maps the reconstruction onto the board frame for that block. Between blocks the
    similarity is interpolated (rotation by slerp, log-scale and shift linearly) so the drift is spread along the
    path. A bundle adjustment then refines everything with the 54 board corners as FIXED points of known metric
    position, so every board sighting pulls the reconstruction to the same place (a loop closure) and fixes the scale.
    main() uses it on single stretches of the walk that see the board (one block, no interpolation). On the whole
    IMG_0515 walk the scale changed about 4x between sightings and the adjustment did not recover a valid room."""
    from scipy.spatial.transform import Slerp
    obj = C.board_points() / 1000.0
    pnp, sims, idx, _ = board_block_sims(poses, boards, K, verbose=verbose)
    rots = Rot.from_matrix(np.array([s_[0] for s_ in sims]))
    slerp = Slerp(idx, rots) if len(idx) > 1 else None

    def sim_at(x):
        if x <= idx[0] or slerp is None:
            return sims[0]
        if x >= idx[-1]:
            return sims[-1]
        j = int(np.searchsorted(idx, x)) - 1
        w = (x - idx[j]) / (idx[j + 1] - idx[j])
        R = slerp([x]).as_matrix()[0]
        sc = float(np.exp((1 - w) * np.log(sims[j][1]) + w * np.log(sims[j + 1][1])))
        return R, sc, (1 - w) * sims[j][2] + w * sims[j + 1][2]

    tracks = {}
    for k, kf in enumerate(keys):
        for pid, p in zip(kf["ids"], kf["pts"]):
            tracks.setdefault(int(pid), {})[k] = p
    newp = {}
    for k, (rv, t) in poses.items():
        R, sc, tau = sim_at(k)
        Rn = cv2.Rodrigues(rv)[0] @ R.T
        newp[k] = (cv2.Rodrigues(Rn)[0].ravel(), sc * np.asarray(t).ravel() - Rn @ tau)
    newx = {}
    for pid, X in points.items():
        ks = [k for k in tracks.get(pid, {}) if k in poses]
        R, sc, tau = sim_at(float(np.mean(ks)) if ks else 0.0)
        newx[pid] = sc * R @ X + tau
    obs = [(k, pid, *tracks[pid][k]) for pid in newx for k in tracks.get(pid, {}) if k in newp]
    bobs = [(k, j, *boards[k][j]) for k in pnp for j in range(len(obj))]
    rms = ba_anchored(K, newp, newx, obs, obj, bobs, iters=iters)
    bad = set()
    for k_, pid, u, v in obs:
        p, z = project(newx[pid][None], *newp[k_], K)
        if z[0] <= 0 or np.linalg.norm(p[0] - [u, v]) > 2 * TRI_PX:
            bad.add(pid)
    for pid in bad:
        newx.pop(pid, None)
    obs = [o for o in obs if o[1] in newx]
    rms = ba_anchored(K, newp, newx, obs, obj, bobs, iters=iters // 2)
    board_rms = []
    for k, j, u, v in bobs:
        p, _ = project(obj[j][None], *newp[k], K)
        board_rms.append(np.sum((p[0] - [u, v]) ** 2))
    info = dict(rms_px=rms, board_rms_px=float(np.sqrt(np.mean(board_rms))), n_points=len(newx), n_obs=len(obs),
                blocks=[dict(mid_keyframe=i, scale=s_[1]) for i, s_ in zip(idx, sims)])
    if verbose:
        print(f"  anchored bundle adjustment: rms {rms:.2f} px, board corners {info['board_rms_px']:.2f} px, {len(newx)} points")
    return newp, newx, info


def ba_anchored(K, poses, points, obs, anchors, aobs, iters=60, w_anchor=3.0):
    """Bundle adjustment in meters with fixed anchor points (the board corners): no gauge freedom is left."""
    ks = sorted(poses); kix = {k: i for i, k in enumerate(ks)}
    pids = sorted(points); pix = {p: i for i, p in enumerate(pids)}
    oc = np.array([kix[o[0]] for o in obs]); op = np.array([pix[o[1]] for o in obs]); uv = np.array([[o[2], o[3]] for o in obs])
    ac = np.array([kix[o[0]] for o in aobs]); aj = np.array([o[1] for o in aobs]); auv = np.array([[o[2], o[3]] for o in aobs])
    nc = len(ks)
    x0 = np.r_[np.array([np.r_[poses[k][0].ravel(), np.asarray(poses[k][1]).ravel()] for k in ks]).ravel(),
               np.array([points[p] for p in pids]).ravel()]

    def resid(x):
        cams = x[:nc * 6].reshape(-1, 6); X = x[nc * 6:].reshape(-1, 3)
        R = Rot.from_rotvec(cams[:, :3]).as_matrix()
        Xc = np.einsum("nij,nj->ni", R[oc], X[op]) + cams[oc, 3:]
        p = Xc @ K.T
        r1 = (p[:, :2] / p[:, 2:3] - uv).ravel()
        Ac = np.einsum("nij,nj->ni", R[ac], anchors[aj]) + cams[ac, 3:]
        q = Ac @ K.T
        r2 = w_anchor * (q[:, :2] / q[:, 2:3] - auv).ravel()
        return np.r_[r1, r2]

    S = lil_matrix((2 * len(obs) + 2 * len(aobs), len(x0)), dtype=int)
    for j in range(len(obs)):
        S[2 * j:2 * j + 2, oc[j] * 6:oc[j] * 6 + 6] = 1
        S[2 * j:2 * j + 2, nc * 6 + op[j] * 3:nc * 6 + op[j] * 3 + 3] = 1
    base = 2 * len(obs)
    for j in range(len(aobs)):
        S[base + 2 * j:base + 2 * j + 2, ac[j] * 6:ac[j] * 6 + 6] = 1
    r = least_squares(resid, x0, jac_sparsity=S, loss="soft_l1", f_scale=1.5, x_scale="jac", max_nfev=iters, method="trf")
    cams = r.x[:nc * 6].reshape(-1, 6); X = r.x[nc * 6:].reshape(-1, 3)
    for i, k in enumerate(ks):
        poses[k] = (cams[i, :3].copy(), cams[i, 3:].copy())
    for i, p in enumerate(pids):
        points[p] = X[i]
    res = resid(r.x)[:2 * len(obs)].reshape(-1, 2)
    return float(np.sqrt((res ** 2).sum(1).mean()))


# ------------------------------------------------------------------
# scale from the board
# ------------------------------------------------------------------
def board_scale(poses, boards, K):
    """boards: {keyframe: 54 x 2 undistorted corners}. Metric camera centers from PnP vs reconstructed ones."""
    obj = C.board_points() / 1000.0          # meters
    met = {}
    for k, c in boards.items():
        if k not in poses:
            continue
        ok, rv, tv = cv2.solvePnP(obj, c, K, None, flags=cv2.SOLVEPNP_SQPNP)
        R, _ = cv2.Rodrigues(rv)
        met[k] = -R.T @ tv.ravel()
    ks = sorted(met)
    ratios, pairs_ = [], []
    for i in range(len(ks)):
        for j in range(i + 1, len(ks)):
            dm = np.linalg.norm(met[ks[i]] - met[ks[j]])
            if dm < 0.25:
                continue
            du = np.linalg.norm(centre(*poses[ks[i]]) - centre(*poses[ks[j]]))
            ratios.append(dm / du); pairs_.append((ks[i], ks[j], float(dm)))
    if not ratios:
        raise RuntimeError("the board must be seen from at least two keyframes at least 25 cm apart")
    r = np.array(ratios)
    q1, q3 = np.percentile(r, [25, 75])
    return float(np.median(r)), dict(n_board_keyframes=len(ks), n_pairs=len(r), spread_pct=float(100 * (q3 - q1) / 2 / np.median(r)),
                                      pairs=pairs_[:20])


# ------------------------------------------------------------------
# planes and the room
# ------------------------------------------------------------------
def ransac_plane(P, thr, iters=600, rng=np.random.default_rng(0)):
    best, best_in = None, None
    for _ in range(iters):
        s = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        d = -n @ s[0]
        inl = np.abs(P @ n + d) < thr
        if best_in is None or inl.sum() > best_in.sum():
            best, best_in = (n, d), inl
    Q = P[best_in]; c = Q.mean(0)
    _, _, vt = np.linalg.svd(Q - c)
    n = vt[2]; d = -n @ c
    return n, d, np.abs(P @ n + d) < thr


def find_planes(P, thr=PLANE_THR, min_pts=40, max_planes=10):
    planes, rest = [], P.copy()
    for _ in range(max_planes):
        if len(rest) < min_pts:
            break
        n, d, inl = ransac_plane(rest, thr)
        if inl.sum() < min_pts:
            break
        planes.append(dict(n=n, d=d, count=int(inl.sum()), pts=rest[inl]))
        rest = rest[~inl]
    return planes


def camera_up(poses):
    """The phone is held upright: the average of each camera's 'up' (minus its image y axis) in world coordinates."""
    u = np.mean([-cv2.Rodrigues(rv)[0].T @ np.array([0, 1.0, 0]) for rv, _ in poses.values()], axis=0)
    return u / np.linalg.norm(u)


def room_dimensions(P, vertical_hint=None):
    """P: N x 3 metric points. Returns height, two horizontal dimensions and the planes used."""
    planes = find_planes(P)
    if not planes:
        raise RuntimeError("no planes found")
    # vertical: a plane whose normal is perpendicular to at least two others (floor/ceiling), else the hint
    # vertical: the plane normal closest to the camera's average up direction (floor or ceiling); in a box every
    # face is perpendicular to two others, so the geometry alone cannot tell the floor from a wall
    hint = vertical_hint if vertical_hint is not None else np.array([0, -1.0, 0])
    cand = max(planes, key=lambda p: abs(p["n"] @ hint))
    up = cand["n"] if abs(cand["n"] @ hint) > 0.8 else hint
    up = up * np.sign(up @ hint)
    up = up / np.linalg.norm(up)
    walls = [p for p in planes if abs(p["n"] @ up) < 0.15]
    horiz = [p for p in planes if abs(p["n"] @ up) > 0.85]
    if not walls:
        raise RuntimeError("no walls found")
    # two wall directions: the largest wall's normal (made horizontal) and its perpendicular
    a = walls[0]["n"] - (walls[0]["n"] @ up) * up; a /= np.linalg.norm(a)
    b = np.cross(up, a)
    dims = {}
    for name, axis in (("dir_a", a), ("dir_b", b)):
        fam = [w for w in walls if abs(w["n"] @ axis) > 0.9]
        offs = [float(np.median(w["pts"] @ axis)) for w in fam]
        dims[name] = dict(n_walls=len(fam), offsets=offs, size_m=(max(offs) - min(offs)) if len(fam) >= 2 else None)
    hv = [float(np.median(h["pts"] @ up)) for h in horiz]
    wall_pts = np.vstack([w["pts"] for w in walls]) @ up
    floor = min(hv) if hv else float(np.percentile(wall_pts, 2))
    ceiling = max(hv) if len(hv) >= 2 else float(np.percentile(wall_pts, 98))
    if len(hv) >= 2:
        how = "floor and ceiling planes"
    elif hv:
        how = "floor plane and the highest wall points (98th percentile)"
    else:
        how = "highest and lowest wall points (98th / 2nd percentile)"
    height = ceiling - floor
    sizes = sorted([v["size_m"] for v in dims.values() if v["size_m"]], reverse=True)
    return dict(height_m=float(height), height_from=how, floor_offset=float(floor), ceiling_offset=float(ceiling),
                length_m=sizes[0] if sizes else None,
                width_m=sizes[1] if len(sizes) > 1 else None, up=up.tolist(), axes=[a.tolist(), b.tolist()],
                walls=[dict(normal=w["n"].tolist(), count=w["count"]) for w in walls], n_planes=len(planes),
                n_horizontal=len(horiz), directions=dims), planes


def well_measured(points, tracks_by_kf, poses, min_obs=5, min_angle=5.0):
    """Points seen from at least min_obs keyframes whose rays meet at min_angle degrees or more (depth well
    determined). Points from nearly parallel rays streak far beyond the walls and are dropped."""
    obs = {}
    for k, ids in tracks_by_kf.items():
        if k in poses:
            for pid in ids:
                if pid in points:
                    obs.setdefault(pid, []).append(k)
    Cs = {k: centre(*poses[k]) for k in poses}
    keep = []
    for pid, ks in obs.items():
        if len(ks) < min_obs:
            continue
        v = np.array([points[pid] - Cs[k] for k in ks]); v /= np.linalg.norm(v, axis=1, keepdims=True)
        if np.degrees(np.arccos(np.clip((v @ v.T).min(), -1, 1))) >= min_angle:
            keep.append(pid)
    return keep


def _peaks(x, bin_m=0.02, smooth=2, pad=0.3):
    """Smoothed histogram peaks of x. The range is padded beyond the extreme points: walls ARE the extremes, and
    a peak cut at the edge of the histogram would be found on its inner shoulder."""
    lo, hi = np.percentile(x, [0.1, 99.9])
    lo, hi = lo - pad, hi + pad
    h, e = np.histogram(x, bins=max(10, int((hi - lo) / bin_m)), range=(lo, hi))
    hs = np.convolve(h, np.ones(2 * smooth + 1) / (2 * smooth + 1), mode="same")
    c = (e[:-1] + e[1:]) / 2
    pk = [i for i in range(1, len(hs) - 1) if hs[i] >= hs[i - 1] and hs[i] > hs[i + 1] and hs[i] > 0]
    return c, hs, pk


def _refine(x, c0, half=0.05):
    """A peak's position refined to the median of the points within +-half of it."""
    near = x[np.abs(x - c0) < half]
    return float(np.median(near)) if len(near) else float(c0)


def room_manhattan(P, up, path):
    """Room size assuming vertical walls in two perpendicular directions (a 'Manhattan' room).
    1  Horizontal coordinates: the wall direction is the angle whose two perpendicular histograms of the points
       are sharpest (most points in the highest 2 cm bins).
    2  Each side's wall: the strongest histogram peak beyond the camera's path on that side (points seen through
       an open doorway lie further out but are fewer).
    3  Floor and ceiling: the lowest and highest height peaks with at least 15 % of the tallest peak."""
    up = up / np.linalg.norm(up)
    e1 = np.cross(up, [1.0, 0, 0]) if abs(up[0]) < 0.9 else np.cross(up, [0, 1.0, 0])
    e1 /= np.linalg.norm(e1); e2 = np.cross(up, e1)
    q = np.c_[P @ e1, P @ e2]; qc = np.c_[path @ e1, path @ e2]
    best = None
    for th in np.radians(np.arange(0, 90, 0.5)):
        a = np.array([np.cos(th), np.sin(th)]); b = np.array([-np.sin(th), np.cos(th)])
        score = 0
        for d in (a, b):
            h, _ = np.histogram(q @ d, bins=400)
            score += np.sort(h)[-8:].sum()
        if best is None or score > best[0]:
            best = (score, th)
    th = best[1]
    dirs = [np.array([np.cos(th), np.sin(th)]), np.array([-np.sin(th), np.cos(th)])]
    walls, sizes = [], []
    for name, d in zip(("dir_a", "dir_b"), dirs):
        x = q @ d; xc = qc @ d
        c, hs, pk = _peaks(x)
        lo_side = [i for i in pk if c[i] < xc.min()]; hi_side = [i for i in pk if c[i] > xc.max()]
        if not lo_side or not hi_side:
            walls.append(dict(direction=name, offsets=[], size_m=None)); continue
        i_lo = max(lo_side, key=lambda i: hs[i]); i_hi = max(hi_side, key=lambda i: hs[i])
        c_lo, c_hi = _refine(x, c[i_lo]), _refine(x, c[i_hi])
        size = c_hi - c_lo
        sizes.append(size)
        walls.append(dict(direction=name, offsets=[c_lo, c_hi], size_m=float(size),
                          axis3d=(d[0] * e1 + d[1] * e2).tolist(), support=[float(hs[i_lo]), float(hs[i_hi])]))
    hgt = P @ up
    c, hs, pk = _peaks(hgt)
    strong = [i for i in pk if hs[i] >= 0.15 * hs.max()]
    floor, ceil = _refine(hgt, c[min(strong)]), _refine(hgt, c[max(strong)])
    sizes = sorted(sizes, reverse=True)
    return dict(height_m=float(ceil - floor), height_from="lowest and highest strong height peaks of the well-measured points",
                floor_offset=float(floor), ceiling_offset=float(ceil),
                height_percentile_1_99_m=float(np.percentile(hgt, 99) - np.percentile(hgt, 1)),
                length_m=sizes[0] if sizes else None, width_m=sizes[1] if len(sizes) > 1 else None,
                up=up.tolist(), axes=[w.get("axis3d") for w in walls], wall_angle_deg=float(np.degrees(th)),
                directions={w["direction"]: dict(offsets=w["offsets"], size_m=w["size_m"], support=w.get("support")) for w in walls},
                n_points=int(len(P)))


def manhattan_planes(room):
    """The four walls as planes n.X + d = 0 (for intersecting the rays of door and window corners)."""
    out = []
    for key, ax in zip(("dir_a", "dir_b"), room["axes"]):
        if ax is None:
            continue
        n = np.array(ax)
        for off in room["directions"][key]["offsets"]:
            out.append(dict(n=n, d=-off))
    return out


def opening_size(corners_px, k, poses, planes, K, scale, up=None, floor=None):
    """A door or window seen in keyframe k (undistorted px, scaled reconstruction).
    4 corners (TL, TR, BR, BL): width = mean of top and bottom edges, height = mean of the sides.
    2 corners (TL, TR; the bottom out of the frame): width = top edge, height = the top's height above the floor plane.
    Each corner's ray is intersected with the nearest wall plane it hits (walls: normals perpendicular to 'up')."""
    rv, t = poses[k]
    R, _ = cv2.Rodrigues(rv)
    Cc = -R.T @ t * scale
    corners_px = np.asarray(corners_px, float)
    rays = (np.c_[corners_px, np.ones(len(corners_px))] @ np.linalg.inv(K).T) @ R          # R^T K^-1 p
    best = None
    for p in planes:
        if up is not None and abs(p["n"] @ up) > 0.15:
            continue
        den = rays @ p["n"]
        if np.any(np.abs(den) < 1e-9):
            continue
        lam = -(p["d"] + p["n"] @ Cc) / den
        if np.all(lam > 0) and (best is None or lam.mean() < best[0]):
            best = (lam.mean(), Cc + lam[:, None] * rays)
    if best is None:
        return None
    Q = best[1]
    out = dict(distance_m=float(best[0] * np.linalg.norm(rays.mean(0))), corners_m=Q.tolist())
    if len(Q) == 4:
        out.update(width_m=float((np.linalg.norm(Q[1] - Q[0]) + np.linalg.norm(Q[2] - Q[3])) / 2),
                   height_m=float((np.linalg.norm(Q[3] - Q[0]) + np.linalg.norm(Q[2] - Q[1])) / 2))
        if up is not None and floor is not None:
            out["bottom_above_floor_m"] = float(np.mean(Q[[2, 3]] @ up) - floor)
    else:
        out.update(width_m=float(np.linalg.norm(Q[1] - Q[0])), height_from="top corners to the floor plane")
        if up is not None and floor is not None:
            out["height_m"] = float(np.mean(Q[:2] @ up) - floor)
    return out


def opening_local(corners_px, k, poses, points, K, up, ring=0.6, thr=0.015, min_pts=25):
    """A door or window measured on the wall right around it (metric reconstruction).
    The reconstructed points that project into a ring around the clicked opening in keyframe k (inside the opening's
    box grown by 'ring' times its size, outside the box itself) are the wall around it; a RANSAC plane with a
    horizontal normal is fitted to them, and each corner's viewing ray is intersected with that plane.
    4 corners (TL, TR, BR, BL): width = mean of top and bottom edges, height = mean of the two sides.
    2 corners (TL, TR): width only (the bottom is out of the frame)."""
    rv, t = poses[k]
    R, _ = cv2.Rodrigues(rv)
    Cc = -R.T @ np.asarray(t).ravel()
    c = np.asarray(corners_px, float)
    lo, hi = c.min(0), c.max(0)
    if len(c) == 2:                      # only the top corners: the opening runs down out of the frame
        hi = np.array([hi[0], K[1, 2] * 2])
    size = hi - lo
    P = np.array(list(points.values()))
    uv, zc = project(P, rv, t, K)
    big_lo, big_hi = lo - ring * size, hi + ring * size
    inside_big = np.all((uv >= big_lo) & (uv <= big_hi), axis=1) & (zc > 0)
    inside_box = np.all((uv >= lo - 5) & (uv <= hi + 5), axis=1)
    W = P[inside_big & ~inside_box]
    if len(W) < min_pts:
        return dict(error=f"only {len(W)} wall points around the opening")
    rng = np.random.default_rng(0)
    best = None
    for _ in range(800):
        a, b, d = W[rng.choice(len(W), 3, replace=False)]
        n = np.cross(b - a, d - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        if abs(n @ up) > 0.2:
            continue
        inl = np.abs((W - a) @ n) < thr
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None or best.sum() < min_pts:
        return dict(error="no vertical wall plane around the opening")
    Q_ = W[best]; m = Q_.mean(0)
    n = np.linalg.svd(Q_ - m)[2][-1]
    rays = (np.c_[c, np.ones(len(c))] @ np.linalg.inv(K).T) @ R
    lam = ((m - Cc) @ n) / (rays @ n)
    Q = Cc + lam[:, None] * rays
    out = dict(corners_m=Q.tolist(), distance_m=float(np.linalg.norm(Q.mean(0) - Cc)), wall_points=int(best.sum()),
               wall_points_near=int(len(W)), plane_rms_m=float(np.sqrt(np.mean(((Q_ - m) @ n) ** 2))),
               ray_wall_angle_deg=float(np.degrees(np.arcsin(min(1.0, abs((rays.mean(0) / np.linalg.norm(rays.mean(0))) @ n))))))
    if len(Q) == 4:
        out.update(width_m=float((np.linalg.norm(Q[1] - Q[0]) + np.linalg.norm(Q[2] - Q[3])) / 2),
                   height_m=float((np.linalg.norm(Q[3] - Q[0]) + np.linalg.norm(Q[2] - Q[1])) / 2))
    else:
        out.update(width_m=float(np.linalg.norm(Q[1] - Q[0])), height_note="bottom out of the frame: height not measured")
    return out


def opening_on_board_wall(corners_px, k, poses):
    """Corners on the wall that carries the board: in the board frame that wall is the plane z = 0, known exactly,
    so each corner's ray is intersected with it (no wall fitting needed)."""
    rv, t = poses[k]
    R = cv2.Rodrigues(rv)[0]; Cc = -R.T @ np.asarray(t).ravel()
    K = video_intrinsics()[0]
    c = np.asarray(corners_px, float)
    rays = (np.c_[c, np.ones(len(c))] @ np.linalg.inv(K).T) @ R
    lam = -Cc[2] / rays[:, 2]
    if np.any(lam <= 0):
        return None
    Q = Cc + lam[:, None] * rays
    out = dict(corners_m=Q.tolist(), camera_to_wall_m=float(-Cc[2]),
               ray_wall_angle_deg=float(np.degrees(np.arcsin(abs(rays.mean(0)[2]) / np.linalg.norm(rays.mean(0))))))
    if len(Q) == 4:
        out.update(width_m=float((np.linalg.norm(Q[1] - Q[0]) + np.linalg.norm(Q[2] - Q[3])) / 2),
                   height_m=float((np.linalg.norm(Q[3] - Q[0]) + np.linalg.norm(Q[2] - Q[1])) / 2))
    else:
        out["width_m"] = float(np.linalg.norm(Q[1] - Q[0]))
    return out


def local_board_check(keys, boards, K, dist, openings_cfg, seg_dir, min_board=8, verbose=True):
    """Where the scale is known: each cached stretch of SEG_LEN keyframes that sees the board in at least min_board
    keyframes is put in the board's metric frame (board_anchor, board corners fixed), and every opening marked
    "on_board_wall" whose keyframe lies in that stretch is measured on the board's wall plane."""
    out = {}
    for name, o in openings_cfg.items():
        if name.startswith("_") or not o.get("on_board_wall"):
            continue
        k = next((i for i, kf in enumerate(keys) if kf["frame"] == o["frame"]), None)
        und = cv2.undistortPoints(np.array(o["corners"], float).reshape(-1, 1, 2), K, dist, P=K).reshape(-1, 2)
        runs = []
        for fn in sorted(os.listdir(seg_dir)):
            a, b = (int(x) for x in fn[4:-4].split("_"))
            if k is None or not a <= k < b or sum(1 for j in boards if a <= j < b) < min_board:
                continue
            cache = os.path.join(OUT, f"local_{a}_{b}.npz")
            if os.path.exists(cache):
                z = np.load(cache, allow_pickle=True); poses, info = z["poses"].item(), z["info"].item()
            else:
                z = np.load(os.path.join(seg_dir, fn), allow_pickle=True)
                poses = {a + j: v for j, v in z["poses"].item().items()}
                if k not in poses:
                    continue
                bsub = {j: v for j, v in boards.items() if j in poses}
                if min(r_["scale_m_per_unit"] for r_ in board_block_sims(poses, bsub, K)[3]) <= 0:
                    continue
                if verbose:
                    print(f"  stretch {a}-{b}: anchoring to the board ...")
                poses, pts, info = board_anchor(poses, z["points"].item(), keys, bsub, K, iters=80, verbose=verbose)
                np.savez_compressed(cache, poses=np.array(poses, dtype=object), points=np.array(pts, dtype=object),
                                    info=np.array(info, dtype=object))
            if k not in poses:
                continue
            r = opening_on_board_wall(und, k, poses)
            if r:
                r.update(stretch=[a, b], rms_px=info["rms_px"], board_rms_px=info["board_rms_px"])
                runs.append(r)
        if runs:
            w = [r["width_m"] for r in runs]
            out[name] = dict(width_m=float(np.mean(w)), width_range_m=[float(min(w)), float(max(w))], keyframe=k,
                             frame=o["frame"], clicked=o["corners"], runs=runs)
            if all("height_m" in r for r in runs):
                out[name]["height_m"] = float(np.mean([r["height_m"] for r in runs]))
    return out


# ------------------------------------------------------------------
# checks and figure
# ------------------------------------------------------------------
def compare_with_tape(room, openings, tape):
    """Every dimension against the tape (meters); the tape's two readings are averaged."""
    mm = lambda v: float(np.mean(v)) / 1000 if isinstance(v, list) else float(v) / 1000
    rows = []
    add = lambda what, est, tp: rows.append(dict(what=what, estimate_m=float(est), tape_m=tp, error_pct=100 * (est - tp) / tp)) \
        if est is not None and tp else None
    add("room length", room.get("length_m"), mm(tape["length_mm"]) if "length_mm" in tape else None)
    add("room width", room.get("width_m"), mm(tape["width_mm"]) if "width_mm" in tape else None)
    add("ceiling height", room.get("height_m"), mm(tape["height_mm"]) if "height_mm" in tape else None)
    w = tape.get("window", {})
    o = openings.get("window") or {}
    add("window width", o.get("width_m"), mm(w["width_mm"]) if "width_mm" in w else None)
    add("window height", o.get("height_m"), mm(w["height_mm"]) if "height_mm" in w else None)
    add("window sill above the floor", o.get("bottom_above_floor_m"), mm(w["sill_height_mm"]) if "sill_height_mm" in w else None)
    for key, label in (("closed_door", "closed door"), ("open_doorway", "open doorway")):
        d = tape.get("doors", {}).get(key, {})
        o = openings.get(key) or {}
        add(f"{label} width", o.get("width_m"), mm(d["width_mm"]) if "width_mm" in d else None)
        add(f"{label} height", o.get("height_m"), mm(d["height_mm"]) if "height_mm" in d else None)
    return rows


def loop_drift(poses, boards, keys, K, s):
    """The walk starts and ends at the board: where the reconstruction puts the board each time shows the drift."""
    obj = C.board_points() / 1000.0
    pos = []
    for k, c in boards.items():
        if k not in poses:
            continue
        ok, rv, tv = cv2.solvePnP(obj, c, K, None, flags=cv2.SOLVEPNP_SQPNP)
        Rk, _ = cv2.Rodrigues(poses[k][0])
        centre_cam = cv2.Rodrigues(rv)[0] @ obj.mean(0) + tv.ravel()          # board center, camera frame (m)
        pos.append((keys[k]["frame"], Rk.T @ (centre_cam - poses[k][1] * s)))
    if not pos:
        return dict(board_gap_m=None)
    frames = np.array([p[0] for p in pos]); X = np.array([p[1] for p in pos])
    mid = (frames.min() + frames.max()) / 2
    a, b = X[frames < mid], X[frames >= mid]
    if not len(a) or not len(b):
        return dict(board_gap_m=None, n_start=int(len(a)), n_end=int(len(b)))
    return dict(board_gap_m=float(np.linalg.norm(a.mean(0) - b.mean(0))), n_start=int(len(a)), n_end=int(len(b)),
                spread_start_m=float(np.linalg.norm(a - a.mean(0), axis=1).mean()), spread_end_m=float(np.linalg.norm(b - b.mean(0), axis=1).mean()))


def plan_figure(P, path, room, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    C.chart_style(plt)
    up = np.array(room["up"]); ax_a, ax_b = np.array(room["axes"][0]), np.array(room["axes"][1])
    h = P @ up
    keep = (h > room["floor_offset"] + 0.15) & (h < room["ceiling_offset"] - 0.15)        # walls and furniture, not floor/ceiling
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    ax.scatter(P[keep] @ ax_a, P[keep] @ ax_b, s=1.2, color=C.MUTED, alpha=0.5, lw=0, label="reconstructed points (between floor and ceiling)")
    ax.plot(path @ ax_a, path @ ax_b, color=C.BLUE, lw=1.6, label="camera path")
    ax.plot(*(path[0] @ np.c_[ax_a, ax_b]), "o", color=C.BLUE, ms=6)
    for key, axis, horiz in (("dir_a", ax_a, False), ("dir_b", ax_b, True)):
        d = room["directions"][key]
        for off in d["offsets"]:
            (ax.axhline if horiz else ax.axvline)(off, color=C.ORANGE, lw=1.2, ls="--")
    ax.plot([], [], color=C.ORANGE, ls="--", label="fitted walls")
    ax.set_aspect("equal"); ax.set_xlabel("meters"); ax.set_ylabel("meters")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=8, ncol=2)
    ax.set_title(f"Plan view: {room['length_m']:.2f} x {room['width_m']:.2f} m, height {room['height_m']:.2f} m", loc="left", fontsize=10.5, color=C.INK)
    fig.tight_layout(); fig.savefig(out, dpi=170); plt.close(fig)


# ------------------------------------------------------------------
# main (real video)
# ------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keyframes", action="store_true")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--retrack", action="store_true", help="track the video again even if the tracks are cached")
    ap.add_argument("--measure-only", action="store_true", help="reuse the saved reconstruction; redo scale, planes and openings")
    a = ap.parse_args()
    cfg = json.load(open(os.path.join(C.DATA, "room", "room.json")))
    K, dist = video_intrinsics()
    cache = os.path.join(OUT, f"tracks_{os.path.splitext(cfg['video'])[0]}.npz")
    if os.path.exists(cache) and not a.retrack:
        z = np.load(cache, allow_pickle=True)
        keys = [dict(frame=int(fr), ids=i, pts=p, raw=r, gray=None) for fr, i, p, r in zip(z["frames"], z["ids"], z["pts"], z["raw"])]
        boards = z["boards"].item()
        print(f"Tracks loaded from {os.path.basename(cache)}")
    else:
        print("Tracking ...")
        keys, boards = track_video(os.path.join(C.DATA, "room", cfg["video"]), K, dist, stride=a.stride)
        os.makedirs(OUT, exist_ok=True)
        obj = lambda xs: np.array(xs + [None], dtype=object)[:-1]
        np.savez_compressed(cache, frames=np.array([k["frame"] for k in keys]), ids=obj([k["ids"] for k in keys]),
                            pts=obj([k["pts"] for k in keys]), raw=obj([k["raw"] for k in keys]), boards=np.array(boards, dtype=object))
    print(f"  {len(keys)} keyframes, board seen in {len(boards)}")
    os.makedirs(os.path.join(OUT, "keyframes"), exist_ok=True)
    for k, kf in enumerate(keys):
        if kf["gray"] is not None:
            cv2.imwrite(os.path.join(OUT, "keyframes", f"k{k:03d}_f{kf['frame']:05d}.jpg"), kf["gray"], [cv2.IMWRITE_JPEG_QUALITY, 70])
    if a.keyframes:
        return
    sfm_cache = os.path.join(OUT, f"sfm_{os.path.splitext(cfg['video'])[0]}.npz")
    if a.measure_only and os.path.exists(sfm_cache):
        z = np.load(sfm_cache, allow_pickle=True)
        poses, points, info = z["poses"].item(), z["points"].item(), z["info"].item()
        print(f"Reconstruction loaded from {os.path.basename(sfm_cache)}")
    else:
        print("Structure from motion ...")
        poses, points, info = (reconstruct_segments(keys, K, cache_dir=os.path.join(OUT, f"segments_{os.path.splitext(cfg['video'])[0]}"))
                               if len(keys) > SEG_LEN else reconstruct(keys, K))
        np.savez_compressed(sfm_cache, poses=np.array(poses, dtype=object), points=np.array(points, dtype=object),
                            info=np.array(info, dtype=object))
    s, sinfo = board_scale(poses, boards, K)
    by_kf = {k: [int(i) for i in kf["ids"]] for k, kf in enumerate(keys)}
    good = well_measured(points, by_kf, poses)
    P = np.array([points[p] for p in good]) * s
    path_m = np.array([centre(*poses[k]) * s for k in sorted(poses)])
    room = room_manhattan(P, camera_up(poses), path_m)
    room["n_points_all"] = len(points)
    blocks = board_block_sims(poses, boards, K)[3]
    openings = local_board_check(keys, boards, K, dist, cfg.get("openings", {}),
                                 os.path.join(OUT, f"segments_{os.path.splitext(cfg['video'])[0]}"))
    not_measured = {n: o.get("not_measured") for n, o in cfg.get("openings", {}).items()
                    if not n.startswith("_") and o.get("not_measured")}
    tape = cfg.get("tape", {})
    comp = compare_with_tape(room, openings, tape)
    drift = loop_drift(poses, boards, keys, K, s)
    path = list(path_m)
    walked = float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1))) if len(path) > 1 else 0.0
    out = dict(video=cfg["video"], sfm=info, scale=dict(m_per_unit=s, **sinfo), room=room, openings=openings, tape=tape,
               board_blocks=blocks, scale_drift_ratio=float(max(b_["scale_m_per_unit"] for b_ in blocks) /
                                                            max(1e-12, min(b_["scale_m_per_unit"] for b_ in blocks))),
               not_measured=not_measured,
               comparison=comp, drift=dict(**drift, path_length_m=walked,
                                           pct_of_path=(100 * drift["board_gap_m"] / walked) if walked and drift.get("board_gap_m") is not None else None))
    C.save_json(out, os.path.join(OUT, "room.json"))
    with open(os.path.join(OUT, "points.ply"), "w") as f:
        f.write(f"ply\nformat ascii 1.0\nelement vertex {len(P)}\nproperty float x\nproperty float y\nproperty float z\nend_header\n")
        for p in P:
            f.write(f"{p[0]:.4f} {p[1]:.4f} {p[2]:.4f}\n")
    plan_figure(P, np.array(path), room, os.path.join(OUT, "fig_room_plan.png"))
    for c in comp:
        print(f"  {c['what']:28s} {c['estimate_m']:.3f} m   tape {c['tape_m']:.3f} m   {c['error_pct']:+.1f}%")
    print(f"  drift: the board is placed {drift.get('board_gap_m')} m apart at the start and the end of a {walked:.1f} m walk")
    for b_ in blocks:
        print(f"  board seen in keyframes {b_['keyframes']}: {b_['scale_m_per_unit']:.4f} m per unit")


if __name__ == "__main__":
    main()
