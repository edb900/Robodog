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

## Motion timing update and standalone depth test

Integrated main defaults to forward speed 70 and turn speed 65 with --realsense; regular camera mode retains 98. Override with --walk-speed and --turn-speed (30-98). These are trial tuning values, not hardware-validated stability guarantees. Existing visual pauses, emergency stops, 50-degree absolute rotation guard, and 5-degree reverse rotation guard remain. Turn integration now uses trapezoidal sampling and rejects invalid gyro rates or sampling gaps over 0.30 seconds. This does not correct an incorrect gyro axis, sign, slipping feet, or excess camera load.

Close other camera applications and run the motor-free depth preview:
sudo "$(which python)" depth_sense_test.py --model yolo11n-pose.pt --imgsz 320

The test shows color and aligned depth side by side, leg distance in m/cm, and frame age after inference. Values are measured camera-forward Z at the shin, not a distance estimated from person size. Black depth pixels have no reading. A STALE label means the frame exceeds the 0.8-second motion freshness limit. It labels multiple people without choosing a follow target. Q or Escape exits. Only realsense_camera.py and the working YOLO pose model are needed alongside the test; no robot modules are imported.

Run integrated main:
sudo "$(which python)" robodog_main_v1.py --realsense --model yolo11n-pose.pt --stop-cm 60 --supervised --walk-speed 70 --turn-speed 65

Validation: 16 hardware-free tests and syntax checks passed. Physical movement and camera preview require testing on the Pi.
