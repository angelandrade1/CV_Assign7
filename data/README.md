# Data

## Problem 1: stereo pairs (`images/`, `pairs.json`)
Twelve photos, IMG_0498 to IMG_0509, unchanged (iPhone 17 Pro, main 1x camera, Photo mode 4:3, 2576 x 1932), taken with the phone on a gimbal at floor level. Each pair: left photo, then the phone moved
about 15 cm to the right between two tape marks on the floor. The 9 x 6 checkerboard (25 mm squares, the board from Module 2) stood on the floor about 1.1 m away in every pair; 
it gives each pair's stereo calibration. `pairs.json`
holds, per pair, the object, its tape measurements, the tape distance and the rough outline marked by eye on the left photo (the code refines it).
IMG_0498 / 0499 are used only for the camera calibration (the board seen in both photos); nothing is measured in them.

| Pair | Object | Truth (mm) | Tape distance |
|---|---|---|---|
| IMG_0500 / 0501 | Clarinet case (on its side, not like from Module 2) | 350 x 200 | 1.30 m |
| IMG_0502 / 0503 | Alto saxophone case | 260 x 610 | 2.00 m |
| IMG_0504 / 0505 | Tenor saxophone case (leaning on the end door) | 320 x 850 | 3.00 m (door 3.33 m) |
| IMG_0506 / 0507 | Coffee can, round end | diameter 160 | 1.50 m |
| IMG_0508 / 0509 | Cardboard triangle | 180, 215, 215 | 1.50 m |

## Calibration
- `calib_module2/`: Module 2's 25 checkerboard photos (same phone, same mode), reused to fit the lens model.
  `calibrate_stereo.py` reads them (and the pair photos) only when `output/calibration/board_corners.json` is missing.
- `module2_calibration.json`: Module 2's calibration as delivered (for comparison).
- `video_calibration.json`: Module 6's video-mode calibration (1920 x 1080, 30 fps), for Problem 3.

## Problem 3: the room (`room/`)
`room/room.json` holds the video's file name (`IMG_0515.MOV`), the tape measurements of the room, the doors and the window, and the door and window corners marked on keyframes.

The recording itself is **not in this repository**: it is 139 MiB, over GitHub's 100 MiB file limit. No step needs it:
`room/room_dims.py` reads the tracking, every reconstructed stretch and the joined reconstruction from the caches in
`output/room/`, and the 475 keyframes are saved as JPGs in `output/room/keyframes/`. Only
`room/room_dims.py --retrack` (tracking the video again from scratch) needs the original file in `data/room/`.

## `references.json`
Every cited source with a link. `validate.py` copies it into `output/validation/summary.json`.
