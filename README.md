# CSc 8830 Computer Vision: Module 7

**Object size from calibrated stereo, and the dimensions of a room from a walking video**

Problem 1 re-implements the Module 2 size estimate with calibrated stereo. Five pairs of handheld phone photos show
a clarinet case, an alto and a tenor saxophone case, a coffee can and a cardboard triangle at 1.3 to 3 m.
A checkerboard on the floor gives each pair its own stereo calibration. The pairs are rectified, the object's
outline is found in both photos, the depth comes first (Z = fB/d), and then the size: width and height for the
rectangles, a circle fitted in 3-D for the can's diameter, and every edge of the triangle. Everything is compared
with tape measurements and with the Module 2 method (tape-measured Z) on the same outlines. Problem 3 reconstructs a
room from one handheld walking video by structure from motion: tracking, overlapping reconstructed stretches joined
and bundle-adjusted, the scale from the checkerboard on a wall, then walls, floor and ceiling. Known-answer tests on
synthetic scenes check both pipelines. No machine learning is used.

| Step | Script | What it does |
|---|---|---|
| 1 | [`calibrate_stereo.py`](calibrate_stereo.py) | Lens model chosen by cross-validation (Module 2's 25 photos plus the board in all 12 stereo photos), then each pair's R, T from the board seen in both photos (`cv2.stereoCalibrate`, intrinsics fixed) |
| 2 | [`stereo_measure.py`](stereo_measure.py) | **Problem 1.** Rectification, the outline refined in both photos (edge lines or an ellipse), disparity, Z = fB/d, X and Y; width and height, every polygon edge, a circle fitted in 3-D; the Module 2 method on the same outline |
| 3 | [`room/room_dims.py`](room/room_dims.py) | **Problem 3.** Walking video → tracking, structure from motion in overlapping stretches, global bundle adjustment, scale from the wall checkerboard, walls, floor and ceiling, the scale drift between board sightings, the door on the board's wall |
| 4 | [`validate.py`](validate.py) | Runs the steps and the tests, then the checks (lens-model sensitivity, Monte Carlo on the board corners, R, T recovered from the scene instead of the board) and writes `output/validation/summary.json` and every figure |
| tests | [`tests/test_stereo.py`](tests/test_stereo.py), [`tests/test_room.py`](tests/test_room.py) | Known-answer tests: 10 synthetic checks of the stereo functions, and a synthetic room filmed by a simulated walk |
| helper | [`m7_common.py`](m7_common.py) | Paths, the pair list, the checkerboard, the chosen camera model, chart style |

Each script starts with a README docstring that explains its method, inputs, options and outputs.
The theory, the derivations and the parts solved by hand (Problem 2, uncalibrated stereo) are in the PDF report.

## Repository layout

```
calibrate_stereo.py  stereo_measure.py  validate.py  m7_common.py
room/room_dims.py
tests/test_stereo.py  tests/test_room.py
requirements.txt               numpy, opencv-python, scipy, matplotlib
data/
  README.md                    the photos, the objects, the tape measurements, the room video (not committed)
  images/                      the 12 stereo photos, IMG_0498-IMG_0509 (2576 x 1932); 0498/0499 for calibration only
  pairs.json                   each pair: object, tape sizes, tape distance, outline marked by eye (plus the calibration-only pair)
  calib_module2/               Module 2's 25 checkerboard photos
  module2_calibration.json     Module 2's calibration as delivered
  video_calibration.json       Module 6's video-mode calibration (1920 x 1080), for the room
  room/room.json               the room's tape measurements, door and window corners
  references.json              the sources cited in the report
output/
  calibration/                 intrinsics.json (every lens model), stereo_pairs.json (R, T per pair), board_corners.json
  measurements/                measurements.json, one overlay per pair
  room/                        room.json, fig_room_plan.png, points.ply, keyframes/ (475 frames),
                               the tracking and reconstruction caches (*.npz, segments_IMG_0515/)
  tests/                       tests.json, room_test.json
  validation/                  summary.json, _cache.json, the charts and fig_pairs.jpg
  demo/                        half-size rectified photos and metadata for the web page's live demo
```

`output/` holds the results of my run, so you can review them without running anything.

## Setup

Python 3 (tested with Python 3.13.0 on macOS, Apple M4 Pro).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Run every command below from the repository root.

The room video (`IMG_0515.MOV`, 139 MiB) is **not in the repository**: it is over GitHub's 100 MiB file limit. No
command below needs it, because the tracking and the reconstruction are committed as caches in `output/room/`. Only
`room/room_dims.py --retrack` would track the video again (see [`data/README.md`](data/README.md)).

## Step 1: Calibration

```bash
python calibrate_stereo.py
```

The phone was handheld, so each pair has its own R and T. The board was found in all 25 Module 2 photos and all 12
pair photos (the corners are cached in `output/calibration/board_corners.json`; delete it to detect them again).
Four lens models were fitted and compared by cross-validation: each pair, and each fifth of the Module 2 photos, is
left out in turn, and the left-out boards are fitted by PnP. No tape measurement is used in the choice.

| Lens model | Fit RMS (px) | Cross-validated RMS (px) | fx (px) |
|---|---|---|---|
| **k1, k2, p1, p2, k3 (chosen)** | 0.766 | **0.848** | 1800.6 |
| k1, k2, p1, p2 | 0.977 | 1.045 | 1823.4 |
| k1, k2 | 0.989 | 1.044 | 1825.3 |
| k1 | 1.108 | 1.151 | 1830.5 |

Per pair, with the chosen model: baseline 138.1 to 143.7 mm (the floor tape marks were 150 mm apart), rotation
between the two photos 0.36° to 1.23°, stereo calibration RMS 0.27 to 0.42 px, board 1.08 to 1.15 m away.

## Step 2: Object size from calibrated stereo (Problem 1)

```bash
python stereo_measure.py                  # every pair -> output/measurements/
python stereo_measure.py --pair alto      # one pair, printed (rewrites only alto_overlay.jpg)
```

For each pair: rectification with the calibrated K, distortion, R and T (rows then match); the outline marked
roughly by eye on the left photo is moved to the right photo by normalized cross-correlation along the row, and
refined in both photos to the strongest dark-to-light edge along each edge's normal, with a robust line per edge
(corners are line intersections) or an ellipse for the can. Then Z = fB/d, X = (x − cx)Z/f, Y = (y − cy)Z/f. The can's
diameter comes from a circle fitted to its triangulated rim points in 3-D, not from the image ellipse. The "Module 2"
column puts the same outline at the tape-measured depth instead.

| Object | Tape Z | Stereo Z | Size: stereo | Tape | Error, stereo | Error, Module 2 method |
|---|---|---|---|---|---|---|
| Clarinet case | 1.30 m | 1.315 m (+1.2 %) | 359.3 x 192.4 mm | 350 x 200 | +2.7 %, −3.8 % | +0.8 %, −1.9 % |
| Coffee can | 1.50 m | 1.552 m (+3.4 %) | diameter 166.8 mm | 160 | +4.3 % | +2.1 % |
| Cardboard triangle | 1.50 m | 1.521 m (+1.4 %) | 182.9, 220.4, 223.2 mm | 180, 215, 215 | +1.6 %, +2.5 %, +3.8 % | +0.2 %, +2.9 %, +4.2 % |
| Alto saxophone case | 2.00 m | 2.188 m (+9.4 %) | 292.1 x 679.0 mm | 260 x 610 | +12.3 %, +11.3 % | −1.9 %, +1.6 % |
| Tenor saxophone case | 3.00 m | 3.744 m (+24.8 %) | 406.8 x 1068.9 mm | 320 x 850 | +27.1 %, +25.8 % | +1.4 %, +0.4 % |

Rectangles are width x height (width = mean of the top and bottom edges, height = mean of the sides). Triangle
edges are base, right side, left side. Over the 10 measurements: mean absolute error 9.5 % (median 4.0 %, worst
27.1 %); at 1.3 to 1.5 m the mean is 3.1 %. The Module 2 method on the same outlines averages 1.7 %, but it is
given the true distance.

The depth error grows with distance. The checks in `validate.py` (`output/validation/summary.json`):

* **Disparity.** The disparity that the tape distance implies is larger than the measured one by 2.2 px (clarinet),
  2.4 px (triangle), 5.6 px (can), 10.9 px (alto) and 16.6 px (tenor). With fB = 252,395 px·mm, a fixed disparity
  error of 1 px moves Z by 0.40 % at 1 m and 1.19 % at 3 m. The alto's and tenor's shortfalls equal a turn of the
  right camera by 0.35° and 0.53°.
* **Monte Carlo** (300 runs, 0.3 px noise on the board corners, stereo calibration redone each time): Z varies by
  0.6 % (clarinet) to 4.1 % (tenor), one standard deviation.
* **R, T from the scene instead of the board** (Problem 2's method: 798 to 880 RANSAC inliers among 1,332 to 1,489
  SIFT matches per pair, the board used only for the scale): Z errors +0.6 % (clarinet), +1.8 % (triangle), +2.4 %
  (can), +7.0 % (alto), +20.2 % (tenor). The same trend. These values depend on which matches RANSAC keeps; see
  [Rerunning](#rerunning-in-a-fresh-environment).
* **Lens model.** The far pairs depend strongly on it: the tenor's depth error is −60.9 % (k1, k2, p1, p2), +32.3 %
  (k1, k2), +11.7 % (k1), +24.8 % (chosen) and +3.0 % with no distortion at all; the clarinet's stays within ±3.2 %.

![Every pair rectified, with the fitted outline in both photos and rows that match](output/validation/fig_pairs.jpg)

![Depth error against distance, with the error curves for a constant disparity shortfall of 5, 10 and 15 px](output/validation/chart_depth_error.png)

![Size error of every measurement: stereo and the Module 2 method](output/validation/chart_size_error.png)

![Depth error of each pair with each lens model](output/validation/chart_lens_models.png)

The same functions run the live demo on the course web page (`StereoPair.measure_clicks` in `stereo_measure.py`);
the web app itself is not part of this repository.

## Step 3: The dimensions of a room from a video (Problem 3)

```bash
python room/room_dims.py                  # from the cached tracks and stretches: global bundle adjustment again, then the room
python room/room_dims.py --measure-only   # reuse the saved reconstruction too; redo scale, walls and openings
```

One handheld walk around the room (`IMG_0515.MOV`, 116 s, 1920 x 1080, 30 fps) with the checkerboard taped on a
wall. Lucas-Kanade tracking of every frame, with a forward-backward check, gave 475 keyframes; the board was found
in 46 of them (it is searched for in keyframes 1 to 8 and then in every third keyframe).
Overlapping stretches of 60 keyframes were reconstructed independently (essential matrix, PnP, triangulation,
bundle adjustment); 17 of 18 were joined (one, keyframes 400 to 460, was rejected because 33 of its keyframes could
only be placed by rotation), and a global bundle adjustment refined all 475 cameras and 16,253 points (2.67 px RMS).
The walls are found as the strongest peaks of the point histograms in two perpendicular directions.

| Dimension | From the video | Tape | Error |
|---|---|---|---|
| Room length | 3.541 m | 4.039 m | −12.3 % |
| Room width | 2.361 m | 3.759 m | −37.2 % |
| Ceiling height | 0.891 m | 2.070 m | −57.0 % |
| **Closed door width** (on the board's wall) | **0.789 m** | **0.762 m** | **+3.5 %** |

**The room as a whole is not measured correctly.** The reconstruction's scale is not carried around the room: the
board's three sightings give 0.0316, 0.0137 and 0.0075 m per reconstruction unit (keyframes 1-50, 218-275 and
464-473), a 4.2x drift, so a single scale cannot fit the whole walk. Where the board fixes the scale, the result is
close: the closed door's width, measured in two board-anchored stretches (keyframes 225-285 and 250-310: 0.777 and
0.801 m) by intersecting its corners' rays with the board's wall plane, is 0.789 m against 0.762 m. The window and
the open doorway are not measured; the reasons are in `data/room/room.json` and `output/room/room.json`. The synthetic
room in `tests/test_room.py` (4.20 x 3.50 x 2.60 m, with a door and a window) is recovered within 0.46 % in every
dimension by the same functions, so the code itself works on a walk that has the parallax it needs.

![Plan view: reconstructed points, the camera path and the fitted walls](output/room/fig_room_plan.png)

## Tests

```bash
python tests/test_stereo.py        # writes output/tests/tests.json
python tests/test_room.py          # writes output/tests/room_test.json
```

`test_stereo.py`: 10 of 10 checks pass (exact depth from disparity; stereo calibration from one synthetic board;
a tilted rectangle, triangle and circle measured to within 0.05 %; corner and ellipse refinement on rendered,
blurred, noisy images; NCC disparity within 0.1 px; the disparity-offset error model; the 3-D circle fit).
`test_room.py` passes: length, width and height within 0.06 %, the door and window within 0.06 %, and the
histogram-based room measurement used on the real video within 0.46 %.

## All steps at once

```bash
python validate.py                 # steps 2-3, the tests and the checks again, then the summary and figures
python validate.py --rerun         # also step 1 and tests/test_room.py
python validate.py --figures-only  # summary and figures from the saved outputs only
```

`validate.py` without `--rerun` skips step 1 and the room test when their outputs exist.

Times on an Apple M4 Pro: `validate.py` 51 s, `validate.py --rerun` 94 s, `--figures-only` 1 s;
`calibrate_stereo.py` 1 s (14 s after deleting `board_corners.json`), `stereo_measure.py` 1 s, `room/room_dims.py`
44 s (`--measure-only` 2 s), `tests/test_room.py` 39 s, `tests/test_stereo.py` under 1 s.

### Rerunning in a fresh environment

I reran every command above from a copy of this repository in a new virtual environment made from
`requirements.txt` (Python 3.13.0, OpenCV 5.1.0, NumPy 2.5.5, SciPy 1.18.1, matplotlib 3.11.2) and compared every
output file with the committed one:

| Result | Committed | Rerun |
|---|---|---|
| Lens model, cross-validated RMS | k5, 0.848 px | the same |
| Size errors of all 12 measurements | see the table above | within 0.012 percentage points |
| Mean / median / worst size error | 9.52 / 4.05 / 27.13 % | 9.52 / 4.04 / 27.13 % |
| Room length / width / height / door width | 3.541 / 2.361 / 0.891 / 0.789 m | the same |
| Room reconstruction RMS | 2.67 px | 2.72 px |
| Scene-based check, Z error: clarinet, triangle, can, alto, tenor | +0.6, +1.8, +2.4, +7.0, +20.2 % | −1.4, −0.9, +2.0, +10.7, +12.4 % |
| Known-answer tests | 10/10, room test passed | the same |

The scene-based check uses SIFT and RANSAC (`cv2.findFundamentalMat`), which keep different matches with this
OpenCV version (781 to 897 inliers instead of 637 to 880), so its numbers move; the check still shows the depth
error growing with distance. The charts differ only in how matplotlib renders the text (the plotted values are the
same), and the overlays after `--rerun` by a few gray levels, because the recomputed calibration differs in the
sixth significant digit.
