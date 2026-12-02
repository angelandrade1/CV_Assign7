"""
README
------
Purpose
    Small helpers used by every Module 7 script: paths, the pair list (data/pairs.json), the checkerboard,
    the photo-mode camera model chosen by calibrate_stereo.py, and the chart colors shared with Modules 2-6.

Usage
    import m7_common as C
    pairs = C.pairs()                       # list of dicts, one per measured stereo pair (data/pairs.json)
    p = C.pair("alto")                      # one pair by its id
    gL, gR = C.gray(p["left"]), C.gray(p["right"])
    ok, corners = C.find_board(gL)          # 54 x 2 inner corners of the 9 x 6 board, sub-pixel
    K, dist = C.intrinsics()                # chosen photo-mode model (output/calibration/intrinsics.json)
    R, T = C.stereo("alto")                 # that pair's left -> right extrinsics (output/calibration/stereo_pairs.json)

Inputs   data/pairs.json, data/images/*.jpg, output/calibration/intrinsics.json, output/calibration/stereo_pairs.json
Outputs  none

Requirements: numpy, opencv-python
"""
import json
import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
IMAGES = os.path.join(DATA, "images")
OUT = os.path.join(HERE, "output")
CAL_DIR = os.path.join(OUT, "calibration")

# checkerboard: the Module 2 print, 9 x 6 inner corners, 25.0 mm squares
BOARD = (9, 6)
SQUARE_MM = 25.0
IMAGE_SIZE = (2576, 1932)          # iPhone 17 Pro, main 1x camera, Photo mode 4:3, as delivered

# chart styling (same as Modules 2-6)
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"


def board_points():
    """3-D board corners in mm (z = 0), in OpenCV's row-major order."""
    obj = np.zeros((BOARD[0] * BOARD[1], 3), np.float64)
    obj[:, :2] = np.mgrid[0:BOARD[0], 0:BOARD[1]].T.reshape(-1, 2) * SQUARE_MM
    return obj


def find_board(gray):
    """Inner corners of the board (54 x 2, float64) or (False, None). Sector-based detector, sub-pixel accuracy."""
    ok, c = cv2.findChessboardCornersSB(gray, BOARD, flags=cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
    return (True, c.reshape(-1, 2).astype(np.float64)) if ok else (False, None)


def board_pose(corners, K, dist):
    """Board-to-camera pose [R | t] (3 x 4, mm) by SQPnP, refined by Levenberg-Marquardt, and the RMS reprojection."""
    obj = board_points()
    ok, rv, tv = cv2.solvePnP(obj, corners, K, dist, flags=cv2.SOLVEPNP_SQPNP)
    rv, tv = cv2.solvePnPRefineLM(obj, corners, K, dist, rv, tv)
    R, _ = cv2.Rodrigues(rv)
    pr, _ = cv2.projectPoints(obj, rv, tv, K, dist)
    rms = float(np.sqrt(((pr.reshape(-1, 2) - corners) ** 2).sum(1).mean()))
    return np.hstack([R, tv.reshape(3, 1)]), rms


def pairs(calibration=False):
    """The measured pairs; with calibration=True also the calibration-only pairs, in file order."""
    ps = json.load(open(os.path.join(DATA, "pairs.json")))["pairs"]
    return ps if calibration else [p for p in ps if not p.get("calibration_only")]


def pair(pid):
    for p in pairs():
        if p["id"] == pid:
            return p
    raise KeyError(pid)


def image_path(name):
    return os.path.join(IMAGES, name)


def gray(name):
    g = cv2.imread(image_path(name), cv2.IMREAD_GRAYSCALE)
    if g is None:
        raise FileNotFoundError(image_path(name))
    return g


def color(name):
    return cv2.imread(image_path(name), cv2.IMREAD_COLOR)


def intrinsics(model=None):
    """K (3 x 3) and distortion (5,) of the chosen photo-mode model, or of a named alternative."""
    c = json.load(open(os.path.join(CAL_DIR, "intrinsics.json")))
    m = c["models"][model or c["chosen"]]
    return np.array(m["K"]), np.array(m["dist"])


def stereo(pid, model=None):
    """Per-pair extrinsics written by calibrate_stereo.py: R, T (left -> right camera, mm)."""
    s = json.load(open(os.path.join(CAL_DIR, "stereo_pairs.json")))
    key = model or s["chosen"]
    e = s["models"][key][pid]
    return np.array(e["R"]), np.array(e["T"])


def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else float(x))


def chart_style(plt):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
                         "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                         "legend.frameon": False})
