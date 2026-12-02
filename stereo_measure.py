"""
README
------
Purpose
    Re-implements the Module 2 size estimate with CALIBRATED STEREO: the distance Z is no longer tape-measured,
    it is computed from the two photos, and the size follows from Z. The derivation of every step
    is in the PDF report.

    1  Rectify the pair (cv2.stereoRectify with the calibrated K, distortion, R, T from calibrate_stereo.py):
       both photos are warped so that a scene point lies on the SAME ROW in both. Corresponding points then
       differ only by the horizontal disparity d = x_left - x_right.
    2  Find the object's outline in BOTH rectified photos. The rough outline marked by eye on the left photo
       (data/pairs.json) is moved to the right photo by its disparity, found by normalized cross-correlation
       (NCC) along the same row. In each photo the outline is then refined to sub-pixel accuracy: along
       the outward normal of every edge the strongest dark-to-light step is found (the objects are darker
       than the floor and doors), and a straight line (polygons) or an ellipse (circles) is fitted robustly.
       Corners are line intersections, so rounded corners do not matter.
    3  Depth from disparity:  Z = f B / d,  X = (x - cx) Z / f,  Y = (y - cy) Z / f,
       with f the rectified focal length, B the baseline and (cx, cy) the rectified principal point.
    4  Size:
         rectangle  width  = mean of the top and bottom edges, height = mean of the left and right edges (3-D);
         polygon    every edge length between consecutive 3-D corners;
         circle     rim points are paired row by row (left side with left side, right side with right side),
                    triangulated, and a circle is fitted IN 3-D (best plane, then the circle in that plane);
                    the diameter is 2r. The ellipse in the image is never used as the size.
    5  For comparison, the Module 2 method on the same corners: one tape-measured depth for the whole object,
       X = x_n Z_tape, Y = y_n Z_tape (x_n, y_n the normalized image coordinates).

Usage
    python stereo_measure.py                 # every pair in data/pairs.json -> output/measurements/
    python stereo_measure.py --pair alto     # one pair, printed; rewrites only output/measurements/alto_overlay.jpg
    python stereo_measure.py --model k1      # every pair with another lens model from intrinsics.json
                                             # (k5 chosen, k4, k2, k1, module2, none); overwrites measurements.json
    As a library (validate.py, the tests and the course web page's live demo use this):
        S = StereoPair("alto"); S.measure_clicks("rectangle", [(x, y), ...], refine=True)
        (clicks in rectified left-photo pixels; S.to_rect() converts original pixels)

Inputs   data/pairs.json, data/images/*.jpg, output/calibration/{intrinsics,stereo_pairs}.json
Outputs  output/measurements/measurements.json   every number per pair
         output/measurements/<id>_overlay.jpg     crops of the left and right rectified photos around the object,
                                                  with the fitted outline and horizontal guide lines (rows match)

Requirements: numpy, opencv-python, scipy
"""
import argparse
import os

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.optimize import least_squares

import m7_common as C

OUT = os.path.join(C.OUT, "measurements")
EDGE_SIGMA = 1.5      # Gaussian smoothing before the edge search (px)
EDGE_SEARCH = 12.0    # search along the normal, +/- px
EDGE_TRIM = 0.18      # ignore this fraction of each edge next to the corners (rounded corners, handles)
NCC_HALF = 15         # NCC window 31 x 31 px
CIRCLE_ROWS = 0.80    # use rim rows within 80 % of the half-height (rows near the top/bottom are tangent)


# ------------------------------------------------------------------
# geometry helpers
# ------------------------------------------------------------------
def rectify_params(K, dist, R, T, size=C.IMAGE_SIZE):
    R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(K, dist, K, dist, size, R, np.asarray(T, float).reshape(3, 1),
                                                      flags=cv2.CALIB_ZERO_DISPARITY, alpha=-1)
    f = float(P1[0, 0])
    B = float(-P2[0, 3] / P2[0, 0])          # mm, positive when the right photo is to the right
    return dict(R1=R1, R2=R2, P1=P1, P2=P2, Q=Q, f=f, B=B, cx=float(P1[0, 2]), cy=float(P1[1, 2]))


def depth_from_disparity(xl, yl, xr, f, B, cx, cy):
    """Depth from disparity: rectified left/right x (and left y) -> X, Y, Z in mm, left rectified camera frame."""
    d = np.asarray(xl, float) - np.asarray(xr, float)
    Z = f * B / d
    X = (np.asarray(xl, float) - cx) * Z / f
    Y = (np.asarray(yl, float) - cy) * Z / f
    return np.stack([X, Y, Z], -1), d


def ncc_row(L, R, x, y, half=NCC_HALF, dmin=5, dmax=600):
    """Disparity of (x, y) by NCC along the same row of the right rectified image, sub-pixel (parabola).
    Returns (d, peak score)."""
    H, W = L.shape
    xi, yi = int(round(x)), int(round(y))
    if not (half <= yi < H - half and half <= xi < W - half):
        return np.nan, np.nan
    T = L[yi - half:yi + half + 1, xi - half:xi + half + 1].astype(np.float32)
    x0 = max(half, xi - dmax)
    x1 = min(W - half - 1, xi - dmin)
    if x1 <= x0:
        return np.nan, np.nan
    S = R[yi - half:yi + half + 1, x0 - half:x1 + half + 1].astype(np.float32)
    res = cv2.matchTemplate(S, T, cv2.TM_CCOEFF_NORMED).ravel()
    k = int(np.argmax(res))
    off = 0.0
    if 0 < k < len(res) - 1:
        a, b, c = res[k - 1], res[k], res[k + 1]
        den = a - 2 * b + c
        off = 0.5 * (a - c) / den if den != 0 else 0.0
    xr = x0 + k + off
    return xi - xr + (x - xi), float(res[k])


def _profile_edges(G, pts, normals, search=EDGE_SEARCH, step=0.25):
    """For each point, the strongest dark-to-light step along its outward normal (sub-pixel). Returns points, strength."""
    s = np.arange(-search, search + step / 2, step)
    P = pts[:, None, :] + s[None, :, None] * normals[:, None, :]
    vals = map_coordinates(G, [P[..., 1].ravel(), P[..., 0].ravel()], order=1, mode="nearest").reshape(len(pts), -1)
    der = np.gradient(vals, step, axis=1)
    k = np.argmax(der, axis=1)
    off = np.zeros(len(pts))
    inner = (k > 0) & (k < len(s) - 1)
    a = der[inner, k[inner] - 1]; b = der[inner, k[inner]]; c = der[inner, k[inner] + 1]
    den = a - 2 * b + c
    off[inner] = np.where(den != 0, 0.5 * (a - c) / den, 0.0)
    sbest = s[k] + off * step
    return pts + sbest[:, None] * normals, der[np.arange(len(pts)), k]


def fit_line(p, iters=4):
    """Robust total-least-squares line through points p (N x 2): returns point, unit direction, inlier mask."""
    m = np.ones(len(p), bool)
    for _ in range(iters):
        c = p[m].mean(0)
        _, _, vt = np.linalg.svd(p[m] - c)
        dvec = vt[0]
        nrm = np.array([-dvec[1], dvec[0]])
        r = (p - c) @ nrm
        mad = np.median(np.abs(r[m] - np.median(r[m]))) * 1.4826 + 1e-6
        m = np.abs(r - np.median(r[m])) < max(2.5 * mad, 0.6)
        if m.sum() < 5:
            m[:] = True
            break
    c = p[m].mean(0)
    _, _, vt = np.linalg.svd(p[m] - c)
    return c, vt[0], m


def intersect(c1, d1, c2, d2):
    A = np.array([d1, -d2]).T
    t = np.linalg.solve(A, c2 - c1)
    return c1 + t[0] * d1


def refine_polygon(G, poly, search=EDGE_SEARCH, trim=EDGE_TRIM, spacing=3.0):
    """Sub-pixel polygon from a rough one: edge search along outward normals, robust line per edge,
    corners = intersections of consecutive lines. G is the smoothed image. Returns corners and per-edge info."""
    poly = np.asarray(poly, float)
    n = len(poly)
    cen = poly.mean(0)
    lines, info = [], []
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        L = np.linalg.norm(b - a)
        dvec = (b - a) / L
        nrm = np.array([-dvec[1], dvec[0]])
        if np.dot((a + b) / 2 - cen, nrm) < 0:
            nrm = -nrm
        t = np.arange(trim * L, (1 - trim) * L, spacing)
        pts = a + t[:, None] * dvec
        e, strength = _profile_edges(G, pts, np.repeat(nrm[None], len(pts), 0), search)
        c, dv, m = fit_line(e)
        res = np.abs((e[m] - c) @ np.array([-dv[1], dv[0]]))
        lines.append((c, dv))
        info.append(dict(samples=len(e), inliers=int(m.sum()), rms_px=float(np.sqrt((res ** 2).mean())),
                         points=e.tolist(), inlier=m.tolist()))
    corners = np.array([intersect(*lines[i - 1], *lines[i]) for i in range(n)])
    # corner i is where edge i-1 meets edge i, i.e. it replaces poly[i]
    return corners, info


def fit_ellipse_robust(p, iters=3):
    m = np.ones(len(p), bool)
    for _ in range(iters):
        (cx, cy), (w, h), ang = cv2.fitEllipse(p[m].astype(np.float32))
        r = ellipse_residual(p, (cx, cy, w / 2, h / 2, ang))
        mad = np.median(np.abs(r[m])) * 1.4826 + 1e-6
        m = np.abs(r) < max(3 * mad, 0.8)
    (cx, cy), (w, h), ang = cv2.fitEllipse(p[m].astype(np.float32))
    return (cx, cy, w / 2, h / 2, ang), m


def ellipse_residual(p, e):
    """Approximate signed distance of points to an ellipse (algebraic distance scaled by the gradient)."""
    cx, cy, a, b, ang = e
    t = np.radians(ang)
    ct, st = np.cos(t), np.sin(t)
    x = (p[:, 0] - cx) * ct + (p[:, 1] - cy) * st
    y = -(p[:, 0] - cx) * st + (p[:, 1] - cy) * ct
    F = (x / a) ** 2 + (y / b) ** 2 - 1
    g = 2 * np.hypot(x / a ** 2, y / b ** 2) + 1e-9
    return F / g


def ellipse_points(e, n=180):
    cx, cy, a, b, ang = e
    t = np.radians(ang)
    s = np.linspace(0, 2 * np.pi, n, endpoint=False)
    x, y = a * np.cos(s), b * np.sin(s)
    pts = np.stack([cx + x * np.cos(t) - y * np.sin(t), cy + x * np.sin(t) + y * np.cos(t)], 1)
    # outward normal of the ellipse at each point
    nx, ny = np.cos(s) / a, np.sin(s) / b
    nrm = np.stack([nx * np.cos(t) - ny * np.sin(t), nx * np.sin(t) + ny * np.cos(t)], 1)
    return pts, nrm / np.linalg.norm(nrm, axis=1, keepdims=True)


def refine_ellipse(G, e0, rounds=2, search=EDGE_SEARCH):
    e = e0
    for _ in range(rounds):
        pts, nrm = ellipse_points(e, 240)
        edge, _ = _profile_edges(G, pts, nrm, search)
        e, m = fit_ellipse_robust(edge)
        search = min(search, 6.0)
    rms = float(np.sqrt((ellipse_residual(edge[m], e) ** 2).mean()))
    return e, dict(samples=len(edge), inliers=int(m.sum()), rms_px=rms, points=edge.tolist(), inlier=m.tolist())


def ellipse_row_x(e, y):
    """The two x where the ellipse crosses row y (left, right), NaN if it does not."""
    cx, cy, a, b, ang = e
    t = np.radians(ang)
    ct, st = np.cos(t), np.sin(t)
    # (x', y') = rotation of (X - cx, y - cy); solve quadratic in X
    dy = y - cy
    A = (ct / a) ** 2 + (st / b) ** 2
    Bq = 2 * dy * (ct * st / a ** 2 - st * ct / b ** 2)
    Cq = dy ** 2 * ((st / a) ** 2 + (ct / b) ** 2) - 1
    disc = Bq ** 2 - 4 * A * Cq
    if disc < 0:
        return np.nan, np.nan
    r = np.sqrt(disc)
    x1, x2 = (-Bq - r) / (2 * A), (-Bq + r) / (2 * A)
    return cx + x1, cx + x2


def fit_circle_3d(P):
    """Best plane (SVD), then the circle in that plane (geometric least squares). Returns center, normal, radius, rms."""
    c0 = P.mean(0)
    _, sv, vt = np.linalg.svd(P - c0)
    u, v, nrm = vt[0], vt[1], vt[2]
    q = np.stack([(P - c0) @ u, (P - c0) @ v], 1)
    A = np.c_[2 * q, np.ones(len(q))]
    sol = np.linalg.lstsq(A, (q ** 2).sum(1), rcond=None)[0]
    x0 = np.array([sol[0], sol[1], np.sqrt(sol[2] + sol[0] ** 2 + sol[1] ** 2)])
    r = least_squares(lambda z: np.hypot(q[:, 0] - z[0], q[:, 1] - z[1]) - z[2], x0, loss="soft_l1", f_scale=2.0)
    a, b, rad = r.x
    res = np.hypot(q[:, 0] - a, q[:, 1] - b) - rad
    off_plane = (P - c0) @ nrm
    return dict(centre=(c0 + a * u + b * v).tolist(), normal=nrm.tolist(), radius_mm=float(rad), diameter_mm=float(2 * rad),
                rms_in_plane_mm=float(np.sqrt((res ** 2).mean())), rms_off_plane_mm=float(np.sqrt((off_plane ** 2).mean())))


# ------------------------------------------------------------------
# one stereo pair
# ------------------------------------------------------------------
class StereoPair:
    def __init__(self, pid, model=None):
        self.p = C.pair(pid)
        self.K, self.dist = C.intrinsics(model)
        self.R, self.T = C.stereo(pid, model)
        self.r = rectify_params(self.K, self.dist, self.R, self.T)
        self._img = {}

    # rectified images (gray, float) and their smoothed versions
    def rect(self, side, smooth=False, color=False):
        key = (side, smooth, color)
        if key not in self._img:
            src = C.color(self.p[side]) if color else C.gray(self.p[side])
            Rr, Pr = (self.r["R1"], self.r["P1"]) if side == "left" else (self.r["R2"], self.r["P2"])
            mx, my = cv2.initUndistortRectifyMap(self.K, self.dist, Rr, Pr, C.IMAGE_SIZE, cv2.CV_32FC1)
            im = cv2.remap(src, mx, my, cv2.INTER_LINEAR)
            if not color:
                im = im.astype(np.float32)
                if smooth:
                    im = gaussian_filter(im, EDGE_SIGMA)
            self._img[key] = im
        return self._img[key]

    def to_rect(self, pts, side="left"):
        """Original (distorted) pixels -> rectified pixels."""
        Rr, Pr = (self.r["R1"], self.r["P1"]) if side == "left" else (self.r["R2"], self.r["P2"])
        return cv2.undistortPoints(np.asarray(pts, np.float64).reshape(-1, 1, 2), self.K, self.dist, R=Rr, P=Pr).reshape(-1, 2)

    def to_orig(self, pts_rect, side="left"):
        """Rectified pixels -> original (distorted) pixels of the same photo."""
        Rr, Pr = (self.r["R1"], self.r["P1"]) if side == "left" else (self.r["R2"], self.r["P2"])
        q = np.c_[np.asarray(pts_rect, float), np.ones(len(pts_rect))] @ np.linalg.inv(Pr[:, :3]).T
        rays = q @ Rr                    # Rr^T q, row-wise
        out, _ = cv2.projectPoints(rays, np.zeros(3), np.zeros(3), self.K, self.dist)
        return out.reshape(-1, 2)

    def triangulate(self, xl, yl, xr):
        return depth_from_disparity(xl, yl, xr, self.r["f"], self.r["B"], self.r["cx"], self.r["cy"])

    def disparity_guess(self, pts):
        L, R = self.rect("left"), self.rect("right")
        out = [ncc_row(L, R, x, y) for x, y in pts]
        d = np.array([o[0] for o in out]); s = np.array([o[1] for o in out])
        good = np.isfinite(d) & (s > 0.6)
        return (float(np.median(d[good])) if good.any() else float(np.nanmedian(d))), d.tolist(), s.tolist()

    def ray_left(self, pts_rect):
        """Rectified-left pixels -> unit-depth rays in the ORIGINAL left camera frame (for the Module 2 method)."""
        f, cx, cy = self.r["f"], self.r["cx"], self.r["cy"]
        q = np.c_[(pts_rect[:, 0] - cx) / f, (pts_rect[:, 1] - cy) / f, np.ones(len(pts_rect))]
        rays = q @ self.r["R1"]          # R1^T q, row-wise
        return rays / rays[:, 2:3]

    # --------------------------------------------------------------
    # polygons (rectangle, triangle, ...)
    # --------------------------------------------------------------
    def measure_polygon(self, rough_rect, refine=True):
        GL, GR = self.rect("left", True), self.rect("right", True)
        rough_rect = np.asarray(rough_rect, float)
        d0, d_each, scores = self.disparity_guess(rough_rect)
        if refine:
            cl, info_l = refine_polygon(GL, rough_rect)
            cr, info_r = refine_polygon(GR, cl - [d0, 0])
        else:  # clicks only: the right corner is the NCC match on the same row
            cl, info_l = rough_rect, None
            cr = cl - np.c_[np.array(d_each), np.zeros(len(cl))]
            info_r = None
        P, d = self.triangulate(cl[:, 0], cl[:, 1], cr[:, 0])
        n = len(P)
        edges = [float(np.linalg.norm(P[(i + 1) % n] - P[i])) for i in range(n)]
        return dict(corners_left=cl.tolist(), corners_right=cr.tolist(), disparity_px=d.tolist(),
                    row_mismatch_px=(cl[:, 1] - cr[:, 1]).tolist(), points_mm=P.tolist(), Z_mm=P[:, 2].tolist(),
                    edges_mm=edges, ncc_guess=dict(d0=d0, d_each=d_each, scores=scores),
                    fit_left=info_l, fit_right=info_r)

    # --------------------------------------------------------------
    # circles
    # --------------------------------------------------------------
    def measure_circle(self, rough_rect_rim, refine=True):
        GL, GR = self.rect("left", True), self.rect("right", True)
        rim = np.asarray(rough_rect_rim, float)
        e0, _ = fit_ellipse_robust(rim, iters=1) if len(rim) >= 5 else (None, None)
        el, info_l = refine_ellipse(GL, e0) if refine else (e0, None)
        pts, _ = ellipse_points(el, 24)
        d0, _, _ = self.disparity_guess(pts)
        er0 = (el[0] - d0, el[1], el[2], el[3], el[4])
        er, info_r = refine_ellipse(GR, er0) if refine else (er0, None)
        cy, b = el[1], max(el[2], el[3])
        rows = np.arange(cy - CIRCLE_ROWS * b, cy + CIRCLE_ROWS * b, 2.0)
        XL, YL, XR = [], [], []
        for y in rows:
            l1, l2 = ellipse_row_x(el, y)
            r1, r2 = ellipse_row_x(er, y)
            if np.isfinite([l1, l2, r1, r2]).all():
                XL += [l1, l2]; YL += [y, y]; XR += [r1, r2]
        P, d = self.triangulate(np.array(XL), np.array(YL), np.array(XR))
        circ = fit_circle_3d(P)
        # what the image ellipse alone would suggest at the circle's depth (NOT used as the answer)
        ell_major = 2 * max(el[2], el[3]) * circ["centre"][2] / self.r["f"]
        return dict(ellipse_left=list(el), ellipse_right=list(er), rim_points_mm=P.tolist(), n_rim_points=len(P),
                    disparity_px=d.tolist(), circle=circ, diameter_mm=circ["diameter_mm"], Z_centre_mm=circ["centre"][2],
                    image_ellipse_major_mm=float(ell_major), fit_left=info_l, fit_right=info_r)

    # --------------------------------------------------------------
    # the web demo entry point
    # --------------------------------------------------------------
    def measure_clicks(self, shape, clicks_rect, refine=True):
        clicks_rect = np.asarray(clicks_rect, float)
        if shape == "circle":
            if len(clicks_rect) < 5:
                raise ValueError("Click at least 5 points on the rim.")
            return self.measure_circle(clicks_rect, refine)
        if len(clicks_rect) < 3:
            raise ValueError("Click at least 3 corners, in order around the outline.")
        return self.measure_polygon(clicks_rect, refine)


# ------------------------------------------------------------------
# Module 2 baseline on the same outline
# ------------------------------------------------------------------
def module2_size(S, pts_rect, Z_tape, shape):
    rays = S.ray_left(np.asarray(pts_rect, float))
    P = rays * Z_tape
    if shape == "circle":
        q = P[:, :2]
        A = np.c_[2 * q, np.ones(len(q))]
        s = np.linalg.lstsq(A, (q ** 2).sum(1), rcond=None)[0]
        return dict(diameter_mm=float(2 * np.sqrt(s[2] + s[0] ** 2 + s[1] ** 2)))
    n = len(P)
    return dict(edges_mm=[float(np.linalg.norm(P[(i + 1) % n] - P[i])) for i in range(n)])


def summarise_rectangle(edges):
    """Corners in order TL, TR, BR, BL -> edges top, right, bottom, left."""
    top, right, bottom, left = edges
    return dict(width_mm=(top + bottom) / 2, height_mm=(left + right) / 2, top_mm=top, bottom_mm=bottom, left_mm=left, right_mm=right)


def measure_pair(pid, model=None, save_overlay=True):
    p = C.pair(pid)
    S = StereoPair(pid, model)
    ann = p["annotation"]
    out = dict(id=pid, label=p["label"], shape=p["shape"], truth=p["truth"], tape_Z_mm=p["tape_Z_mm"],
               rectified=dict(f_px=S.r["f"], baseline_mm=S.r["B"], cx=S.r["cx"], cy=S.r["cy"]))
    if p["shape"] == "circle":
        rim = S.to_rect(ann["rim"])
        m = S.measure_circle(rim)
        out.update(m)
        out["estimate"] = dict(diameter_mm=m["diameter_mm"])
        # the bottom of the rim is where the tape was measured to (front face, at the floor)
        P = np.array(m["rim_points_mm"])
        out["Z_bottom_mm"] = float(np.median(P[P[:, 1] > np.percentile(P[:, 1], 80), 2]))
        el = m["ellipse_left"]
        pts, _ = ellipse_points(el, 120)
        out["module2"] = module2_size(S, pts, p["tape_Z_mm"], "circle")
        err = lambda est, tru: 100 * (est - tru) / tru
        out["errors_pct"] = dict(diameter=err(m["diameter_mm"], p["truth"]["diameter_mm"]))
        out["module2_errors_pct"] = dict(diameter=err(out["module2"]["diameter_mm"], p["truth"]["diameter_mm"]))
    else:
        rough = S.to_rect(ann["corners"])
        m = S.measure_polygon(rough)
        out.update(m)
        cl = np.array(m["corners_left"])
        m2 = module2_size(S, cl, p["tape_Z_mm"], p["shape"])
        if p["shape"] == "rectangle":
            est = summarise_rectangle(m["edges_mm"])
            est2 = summarise_rectangle(m2["edges_mm"])
            out["estimate"], out["module2"] = est, est2
            t = p["truth"]
            out["errors_pct"] = dict(width=100 * (est["width_mm"] - t["width_mm"]) / t["width_mm"],
                                     height=100 * (est["height_mm"] - t["height_mm"]) / t["height_mm"])
            out["module2_errors_pct"] = dict(width=100 * (est2["width_mm"] - t["width_mm"]) / t["width_mm"],
                                             height=100 * (est2["height_mm"] - t["height_mm"]) / t["height_mm"])
            out["Z_bottom_mm"] = float(np.mean(np.array(m["Z_mm"])[[2, 3]]))
            out["Z_top_mm"] = float(np.mean(np.array(m["Z_mm"])[[0, 1]]))
        else:
            # triangle given as apex, bottom-right, bottom-left -> edges: right side, base, left side
            t = p["truth"]["edges_mm"]
            e = m["edges_mm"]
            order = ann.get("edge_order", list(range(len(e))))
            est_edges = [e[i] for i in order]
            out["estimate"] = dict(edges_mm=est_edges, edge_names=p["truth"]["edge_names"])
            out["module2"] = dict(edges_mm=[m2["edges_mm"][i] for i in order])
            out["errors_pct"] = dict(edges=[100 * (a - b) / b for a, b in zip(est_edges, t)])
            out["module2_errors_pct"] = dict(edges=[100 * (a - b) / b for a, b in zip(out["module2"]["edges_mm"], t)])
            Z = np.array(m["Z_mm"])
            out["Z_bottom_mm"] = float(np.mean(Z[ann.get("bottom_corners", [1, 2])]))
    out["Z_error_pct"] = 100 * (out["Z_bottom_mm"] - p["tape_Z_mm"]) / p["tape_Z_mm"]
    if save_overlay:
        overlay(S, out)
    return out


def overlay(S, m):
    os.makedirs(OUT, exist_ok=True)
    L, R = S.rect("left", color=True).copy(), S.rect("right", color=True).copy()
    blue, orange = (214, 120, 42), (52, 104, 235)
    if m["shape"] == "circle":
        for im, e in ((L, m["ellipse_left"]), (R, m["ellipse_right"])):
            cv2.ellipse(im, ((e[0], e[1]), (2 * e[2], 2 * e[3]), e[4]), orange, 2, cv2.LINE_AA)
        pts = np.array(m["ellipse_left"][:2])
        box = [pts[0] - 2.2 * m["ellipse_left"][2], pts[1] - 2.2 * m["ellipse_left"][3], pts[0] + 2.2 * m["ellipse_left"][2], pts[1] + 2.2 * m["ellipse_left"][3]]
    else:
        for im, c in ((L, m["corners_left"]), (R, m["corners_right"])):
            c = np.array(c)
            cv2.polylines(im, [np.round(c * 4).astype(np.int32)], True, orange, 2, cv2.LINE_AA, shift=2)
            for q in c:
                cv2.circle(im, (int(round(q[0] * 4)), int(round(q[1] * 4))), 24, blue, 2, cv2.LINE_AA, shift=2)
        c = np.array(m["corners_left"])
        w, h = np.ptp(c[:, 0]), np.ptp(c[:, 1])
        box = [c[:, 0].min() - 0.6 * w, c[:, 1].min() - 0.35 * h, c[:, 0].max() + 0.6 * w, c[:, 1].max() + 0.35 * h]
    x0, y0 = int(max(0, box[0])), int(max(0, box[1]))
    x1, y1 = int(min(C.IMAGE_SIZE[0], box[2])), int(min(C.IMAGE_SIZE[1], box[3]))
    d = int(round(np.median(m["disparity_px"])))
    crops = [L[y0:y1, x0:x1], R[y0:y1, max(0, x0 - d):max(0, x0 - d) + (x1 - x0)]]
    h = min(c.shape[0] for c in crops); w = min(c.shape[1] for c in crops)
    pair = np.hstack([crops[0][:h, :w], np.full((h, 12, 3), 252, np.uint8), crops[1][:h, :w]])
    for yy in range(0, h, max(20, h // 12)):   # horizontal guide lines: rows match after rectification
        cv2.line(pair, (0, yy), (pair.shape[1], yy), (122, 175, 27), 1)
    cv2.imwrite(os.path.join(OUT, f"{m['id']}_overlay.jpg"), pair, [cv2.IMWRITE_JPEG_QUALITY, 88])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair")
    ap.add_argument("--model")
    a = ap.parse_args()
    ids = [a.pair] if a.pair else [p["id"] for p in C.pairs()]
    res = {}
    for pid in ids:
        m = measure_pair(pid, a.model)
        res[pid] = m
        e = m["estimate"]
        dims = ", ".join(f"{k} {v:.1f}" for k, v in e.items() if k.endswith("_mm") and not isinstance(v, list)) or \
            ", ".join(f"{v:.1f}" for v in e.get("edges_mm", []))
        print(f"{pid:10s} Z {m['Z_bottom_mm']:6.0f} mm (tape {m['tape_Z_mm']}, {m['Z_error_pct']:+.1f}%)  {dims}  "
              f"errors {m['errors_pct']}  Module 2: {m['module2_errors_pct']}")
    if not a.pair:
        C.save_json(dict(model=a.model or "chosen", pairs=res), os.path.join(OUT, "measurements.json"))


if __name__ == "__main__":
    main()
