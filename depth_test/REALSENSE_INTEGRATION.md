# Leg-based RealSense following

Merge these updated files into the folder containing robodog_main_v1.py. Retain voice_commands_v7.py, the English Vosk model folder, and your YOLO pose model.

Preview and main tracking now use knees, ankles, or shins. No facial or shoulder target fallback. The original leg plausibility checks in body_alignment_v6 remain: body movement requires a knee/ankle pair plus a plausible shin and at least three valid lower-leg landmarks. Weaker leg evidence may aim the robot head but cannot authorize approach. This change tracks the person's legs; it does not disable the robot's head servos or head-search behavior.

RealSense samples a 5x5 patch at each confident visible shin midpoint. The nearer valid shin median is used for person depth, avoiding the gap between legs. Zero/sparse depth is rejected. Leg depth is camera-forward Z, not ground-plane range. The internal torso_center/torso_depth_m keys are retained for compatibility but now carry leg measurements in active programs. The calibration CSV column is realsense_leg_depth_m.

The centered defaults and /dev/video6 regular camera default remain. --realsense uses SDK aligned depth/color. Missing or stale depth blocks forward motion; ultrasonic turn checks remain. No fallback to ultrasonic for person distance.

Preview:
sudo "$(which python)" camera_tracking_v3.py --realsense --model yolo11n-pose.pt --imgsz 320

Main (close preview first):
sudo "$(which python)" robodog_main_v1.py --realsense --model yolo11n-pose.pt --stop-cm 60 --supervised

Camera must move with the head for the existing search to work. Hardware testing is still required. Software tests use synthetic frames and mocked hardware.

## Movement code is the original

All movement settings and logic are back to your original working code: gait speed 98 for forward and turn (BODY_TURN_SPEED), one gait step per approach cycle, 0.2 s stationary range polling, the original turn gyro integration, the original idle/walk preview loop, and walk preview on by default. The `--walk-speed`, `--turn-speed` and `--steps-per-cycle` options are removed.

What stays from the RealSense work:
- RealSense capture (`--realsense`) and leg/knee pose tracking.
- Forward motion is gated by the closest object in a forward depth corridor (`closest_object()` and `TargetDepthGate` in realsense_camera.py), fed by the capture thread every frame. `--stop-cm` accepts 30-150 with --realsense (default 30; 45 otherwise).
- Depth older than 0.25 s, or no usable depth, blocks forward motion; an object that vanishes while close is treated as inside the camera's minimum range. Reaching the stop distance ends the approach normally.
- Ultrasonic is still used for turn clearance.

Motor-free depth preview, which draws the corridor and prints the closest reading:
sudo "$(which python)" depth_sense_test.py --model yolo11n-pose.pt --imgsz 320

Run:
sudo "$(which python)" robodog_main_v1.py --realsense --model yolo11n-pose.pt --stop-cm 30 --supervised

Hardware-free tests pass; physical movement needs testing on the Pi.
