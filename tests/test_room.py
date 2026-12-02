"""
README
------
Purpose
    A synthetic room with an exactly known size (4.20 x 3.50 x 2.60 m, a door 0.90 x 2.03 m and a window
    1.20 x 1.00 m) is "filmed" by a camera walking a loop inside it, like the requested video: start in front of
    the board, walk around facing across the room, come back. Textured points on the walls, floor and ceiling are
    projected with the Module 6 video intrinsics and 0.5 px noise, tracks are kept while points stay in view,
    and the board is "detected" where it is in view. The same functions as the real video then run:
    reconstruct (essential matrix, PnP, triangulation, bundle adjustment), board_scale, room_dimensions,
    opening_size, and the Manhattan measurement used on the real video (well_measured, room_manhattan).
    PASS if every dimension is within 1 %.

Usage
    python tests/test_room.py       # writes output/tests/room_test.json

Requirements: numpy, opencv-python, scipy
"""
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "room"))
import m7_common as C  # noqa: E402
import room_dims as RD  # noqa: E402

W, D, H = 4.20, 3.50, 2.60            # x, z, y (y up), room from (0,0,0) to (W,H,D)
DOOR = dict(w=0.90, h=2.03)           # on the wall x = W, from z = 0.6 to 1.5, y = 0 to 2.03
WINDOW = dict(w=1.20, h=1.00)         # on the wall z = D, from x = 1.5 to 2.7, y = 0.95 to 1.95
SIZE = (1920, 1080)
rng = np.random.default_rng(11)


def room_points(n=5000):
    P = []
    for _ in range(n):
        f = rng.integers(6)
        u, v = rng.uniform(0, 1, 2)
        P.append([(0, v * H, u * D), (W, v * H, u * D), (u * W, v * H, 0), (u * W, v * H, D), (u * W, 0, v * D), (u * W, H, v * D)][f])
    return np.array(P, float)


def board_world():
    """The board on the wall z = 0, centered at x = 2.1, y = 1.35, facing into the room (+z)."""
    obj = C.board_points() / 1000.0
    origin = np.array([2.0, 1.45, 0.0])
    xw, yw = np.array([1.0, 0, 0]), np.array([0, -1.0, 0])        # board x right, board y down
    return origin + obj[:, :1] * xw + obj[:, 1:2] * yw


def look(Cw, target):
    z = target - Cw; z /= np.linalg.norm(z)
    up = np.array([0, 1.0, 0])
    y = -(up - (up @ z) * z); y /= np.linalg.norm(y)
    x = np.cross(y, z)
    R = np.vstack([x, y, z])
    return R, -R @ Cw


def trajectory(n=110):
    poses = []
    # 1) in front of the board (wall z = 0), about 1 m away, a small arc
    for a in np.linspace(-0.35, 0.35, 10):
        Cw = np.array([2.1 + 1.0 * np.sin(a), 1.35, 1.0 * np.cos(a)])
        poses.append(look(Cw, np.array([2.1, 1.35, 0.0])))
    # 2) a loop around the room, 0.8 m from the walls, looking across the room
    cx, cz, rx, rz = W / 2, D / 2, W / 2 - 0.8, D / 2 - 0.8
    for a in np.linspace(-np.pi / 2, 1.5 * np.pi, n):
        Cw = np.array([cx + rx * np.cos(a), 1.4 + 0.15 * np.sin(3 * a), cz + rz * np.sin(a)])
        tgt = np.array([cx - 1.4 * rx * np.cos(a), 1.3 + 0.3 * np.sin(2 * a), cz - 1.4 * rz * np.sin(a)])
        poses.append(look(Cw, tgt))
    # 3) back to the board
    for a in np.linspace(0.35, -0.35, 8):
        Cw = np.array([2.1 + 1.0 * np.sin(a), 1.35, 1.0 * np.cos(a)])
        poses.append(look(Cw, np.array([2.1, 1.35, 0.0])))
    return poses


def visible(R, t, K, X):
    Xc = X @ R.T + t
    z = Xc[:, 2]
    p = Xc @ K.T
    p = p[:, :2] / np.maximum(p[:, 2:3], 1e-9)
    ok = (z > 0.2) & (p[:, 0] > 5) & (p[:, 0] < SIZE[0] - 5) & (p[:, 1] > 5) & (p[:, 1] < SIZE[1] - 5)
    return ok, p


def main():
    K, _ = RD.video_intrinsics()
    P = room_points()
    B = board_world()
    cams = trajectory()
    keys, boards, last_seen = [], {}, {}
    ids = np.arange(len(P))
    gen = np.zeros(len(P), int)          # a track restarts (new id) after a gap, like a lost KLT track
    for k, (R, t) in enumerate(cams):
        ok, p = visible(R, t, K, P)
        for i in np.where(ok)[0]:
            if last_seen.get(i, -10) < k - 1:
                gen[i] += 1
            last_seen[i] = k
        sel = np.where(ok)[0]
        keys.append(dict(ids=sel * 100 + gen[sel], pts=p[sel] + rng.normal(0, 0.5, (len(sel), 2))))
        okb, pb = visible(R, t, K, B)
        if okb.all() and (B @ R.T + t)[:, 2].max() < 3.0:
            boards[k] = pb + rng.normal(0, 0.3, pb.shape)
    poses, points, info = RD.reconstruct(keys, K, verbose=False)
    s, sinfo = RD.board_scale(poses, boards, K)
    X = np.array(list(points.values())) * s
    room, planes = RD.room_dimensions(X, RD.camera_up(poses))
    # the door: corners seen from a keyframe that faces the wall x = W
    door_w = np.array([[W, 2.03, 0.6], [W, 2.03, 1.5], [W, 0.0, 1.5], [W, 0.0, 0.6]])
    win_w = np.array([[1.5, 1.95, D], [2.7, 1.95, D], [2.7, 0.95, D], [1.5, 0.95, D]])
    res = {}
    for name, Q, truth in (("door", door_w, DOOR), ("window", win_w, WINDOW)):
        best = None
        for k in sorted(poses):
            okq, pq = visible(*cams[k], K, Q)
            if okq.all():
                best = (k, pq); break
        if best:
            o = RD.opening_size(best[1], best[0], poses, planes, K, s)
            res[name] = dict(width_m=o["width_m"], height_m=o["height_m"], truth=truth)
    truth = dict(length_m=W, width_m=D, height_m=H)
    errs = {k: 100 * (room[k] - v) / v for k, v in truth.items()}
    # the measurement used on the real video: Manhattan walls from the well-measured points
    by_kf = {k: [int(i) for i in kf["ids"]] for k, kf in enumerate(keys)}
    good = RD.well_measured(points, by_kf, poses)
    path = np.array([RD.centre(*poses[k]) * s for k in sorted(poses)])
    man = RD.room_manhattan(np.array([points[p] for p in good]) * s, RD.camera_up(poses), path)
    for k, v in truth.items():
        errs[f"manhattan_{k}"] = 100 * (man[k] - v) / v
    for name, o in res.items():
        errs[f"{name}_width"] = 100 * (o["width_m"] - o["truth"]["w"]) / o["truth"]["w"]
        errs[f"{name}_height"] = 100 * (o["height_m"] - o["truth"]["h"]) / o["truth"]["h"]
    ok = all(abs(e) < 1.0 for e in errs.values()) and len(res) == 2
    print(f"[{'PASS' if ok else 'FAIL'}] synthetic room: {info['n_keyframes']} keyframes, {info['n_points']} points, "
          f"rms {info['rms_px']:.2f} px, scale from {sinfo['n_pairs']} board pairs (spread {sinfo['spread_pct']:.1f}%)")
    print(f"   length {room['length_m']:.3f} m (true {W}), width {room['width_m']:.3f} (true {D}), height {room['height_m']:.3f} "
          f"(true {H}, from {room['height_from']}); door {res.get('door')}; window {res.get('window')}")
    print("   errors %:", {k: round(v, 2) for k, v in errs.items()})
    C.save_json(dict(passed=ok, errors_pct=errs, room=room, manhattan=man, openings=res, sfm=info, scale=sinfo,
                     truth=dict(room=truth, door=DOOR, window=WINDOW)), os.path.join(C.OUT, "tests", "room_test.json"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
