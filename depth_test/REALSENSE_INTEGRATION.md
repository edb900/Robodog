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

## Closest-object stop (30 cm) update

Forward motion is now gated by the closest object in a forward depth corridor, not by the shin keypoints. YOLO still finds the legs/knees and drives alignment and turning, but a missed keypoint, a low-confidence frame or a second person in view no longer cancels the approach.

- `closest_object()` in realsense_camera.py reads the aligned depth image inside `CLOSEST_ROI` (centre 50% of the width, 15-70% of the height, so the floor at the bottom of the image is ignored) and takes the 1st percentile of valid depth. A few flying pixels cannot trigger a stop.
- `TargetDepthGate.observe_frame()` is fed by the capture thread on every frame. `check()` stops if any of the last 3 frames is at or below `--stop-cm`.
- Depth older than 0.25 s, or a corridor with no usable depth, blocks forward motion.
- If a close reading (under about 70 cm) is followed by no depth at all, it is treated as "object inside the camera's minimum range" and the robot stops.
- `--stop-cm` accepts 30-150 with `--realsense` (default 30). Ultrasonic is still used only for turn clearance.

Tune with the motor-free preview. It draws the corridor (magenta) and prints the closest reading:
sudo "$(which python)" depth_sense_test.py --model yolo11n-pose.pt --imgsz 320

Run:
sudo "$(which python)" robodog_main_v1.py --realsense --model yolo11n-pose.pt --stop-cm 30 --supervised

Hardware to verify: the RealSense's minimum range (about 20-30 cm depending on the model and resolution) is at the same distance as the 30 cm target, the distance is measured from the camera, not the front of the body, and the gait takes a few more centimetres to stop. Check real stopping distance with a ruler and raise `--stop-cm` if it overshoots.

## Faster gait update

The servo speed is capped at 100 by robot_hat (the old default was 98), so most of the gain comes from walking more and standing less:
- Forward and turn speed default to 100 (`--walk-speed`, `--turn-speed`, range 30-100).
- Up to `--steps-per-cycle` (default 4) gait steps are queued back to back in one cycle, so the gait runs continuously instead of one step then a stop for range polling and pose checks. One extra step is allowed per `--step-headroom-cm` (default 25 cm) of open range above stop + 15 cm; near the target it drops to a single step.
- Depth is checked about every 50 ms during the chain and a stop cancels the queued steps. If gyro heading drift passes 15 degrees it stops and re-checks the person visually.
- Standing range polling is 0.05 s with --realsense, no YOLO runs just to refresh depth, and walking-preview inference is off by default with --realsense (`--walk-preview` turns it on).
- Reaching the stop distance ends the approach normally instead of raising an abort.

Tuning: lower `--steps-per-cycle` (or raise `--step-headroom-cm`) if it overshoots the stop distance or drifts; lower `--walk-speed` if the camera shakes or the legs lose the person.

Run:
sudo "$(which python)" robodog_main_v1.py --realsense --model yolo11n-pose.pt --stop-cm 30 --supervised

Hardware-free tests pass; gait timing needs a trial on the Pi.
