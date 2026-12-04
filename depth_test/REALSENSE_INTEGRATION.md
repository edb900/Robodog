# RealSense integration for the current newtest programs

Built against the uploaded Robodog-main(1).zip. Merge this update's `pidog`
folder into your existing Robodog repository and replace the matching files.
This is an update package, not a complete repository: keep your existing
PiDog library, voice programs, Vosk models, YOLO weights, and calibration files.
Run programs from `pidog/newtest` in the Python environment where RealSense,
OpenCV, Ultralytics, PiDog, and the existing voice dependencies work.

## Updated files

| File | Change |
| --- | --- |
| realsense_camera.py | Shared aligned color/depth capture, torso sampling, overlay, fresh-depth gate |
| robodog_main_v1.py | Optional RealSense input; metric overlays; depth checks before and during approach |
| body_alignment_v6.py | Depth attached to pose detections; optional RealSense input; forward-depth gate |
| head_tracking_v4.py | Optional RealSense input and torso depth overlay |
| camera_tracking_v3.py | Motor-free preview with optional RealSense input and depth overlay |
| camera_proximity_calibration.py | Additional measured `realsense_torso_depth_m` CSV column |
| tests/test_realsense_integration.py | Nine hardware-free tests including actual detector and forward-cycle functions |

The unqualified `robodog_main_v1.py` is the active entry point. Its content in
the upload matched `robodog_main_v1 copy 4.py` apart from the final newline.
Older versions and backup copies are not updated. The main program continues
to import `voice_commands_v7.py`; voice-only and clap-only scripts have no camera
frame association and are left unchanged. Do not run a separate voice/clap
program concurrently with the integrated main program.

## First test: preview only

Close any other program using the RealSense camera. From `pidog/newtest`:

```bash
python3 camera_tracking_v3.py --realsense --model yolo11n-pose.pt --imgsz 320
```

This existing preview selects a person automatically and keeps its original
keyboard controls (it does not use the standalone preview's S selection key).
Look for `Torso Z: 1.25 m / 125 cm` near the shoulder/hip center.
The original tracking modes and drawing remain available.

## Main voice recall

```bash
python3 robodog_main_v1.py --realsense --model yolo11n-pose.pt --stop-cm 60 --supervised
```

This controls real motors after the existing inspection prompt. Say “Come here”
or press G for recall. SPACE stops; R rearms after inspection; Q quits.
You may use the existing exported pose model instead of the .pt model.
The same --stop-cm threshold is applied separately to ultrasonic clearance and
torso depth. The first failing check stops the approach. Reaching the torso
threshold reports a RealSense stop reason and requires the existing rearm/resume
flow; it is not silently treated as an obstacle-free path.

RealSense mode requires walking inference: --no-walk-preview and
--legacy-straight are rejected. The walking detection interval is reduced from
0.70 s to 0.10 s plus inference time. If the Pi cannot supply a usable pose/depth
result within 0.8 s, forward movement stops. This has not been benchmarked on
hardware. Missing shoulders/hips can therefore prevent approach even while
lower-body tracking still succeeds.

## Other latest programs

```bash
python3 head_tracking_v4.py --realsense --model yolo11n-pose.pt --preview
python3 body_alignment_v6.py --realsense --model yolo11n-pose.pt --preview
python3 camera_proximity_calibration.py --realsense --model yolo11n-pose.pt
```

Head/body preview modes disable motors but retain their existing PiDog import
requirements. For body movement, omit --preview and follow its existing B/C/G
arming/confirmation controls. --demo-approach is rejected with RealSense because
that legacy path does not maintain person-depth association.
Omitting --realsense keeps the existing USB camera and ultrasonic behavior.
The SDK is imported only when --realsense is selected.

## Measurement and limits

- Depth and color streams are aligned at 640x480, 30 FPS. The SDK stream profile
  must be supported by the connected camera, as in your working base code.
- All four shoulders/hips must have confidence >= 0.5 and lie inside the image.
  Their average position defines the depth sample center.
- A 7x7 patch uses the median positive valid depth, multiplied by the sensor's
  reported scale. At least half the patch must contain valid values.
- The reading is optical-axis Z, not diagonal Euclidean range, and is measured
  from the camera rather than the robot's nose. Calibrate the stop threshold
  for the camera mounting offset and real stopping distance.
- Color/depth data stay together in each captured frame, including copies used
  by the existing latest-frame threads. No old distance is reused after a new
  invalid pose, invalid depth, or multiple-person detection.
- Invalid or stale target depth blocks forward movement. It does not replace
  ultrasonic obstacle checking, provide side/rear clearance, or detect stairs.
- The existing head-search/body-alignment logic assumes the active camera moves
  with the commanded head. A body-fixed RealSense requires changes to that
  search/bearing logic before live operation. Preview can be tested independently.
- The shared frame wrapper preserves metadata for `.copy()`; perform depth
  sampling before resizing/flipping/warping the image.

## Validation

```bash
python3 -m unittest discover -s tests -v
```

Nine tests passed with synthetic depth and mocked camera/robot interfaces:
alignment and shutdown, frame/depth pairing, scale conversion, median rejection
of outliers, invalid/sparse depth, missing landmarks, stale/multiple-target gates,
actual detector integration, and forward stopping on depth loss.
All changed Python files parsed successfully. RealSense streaming, Pi inference
latency, voice recognition, servo behavior, and physical stopping remain to be
tested on your hardware.
