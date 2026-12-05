# RealSense person distance update

Merge this archive into the existing Robodog repository; it contains updated newtest files, not model weights or the full repository.

With --realsense, camera_tracking_v3.py shows Person depth in meters and centimeters. robodog_main_v1.py and body_alignment_v6.py use aligned torso depth for forward approach distance, instead of ultrasonic range. Without --realsense, the original ultrasonic approach remains.

Distance is forward camera Z, measured by the median valid depth in a 7x7 patch at the center of the detected shoulders and hips. It is not a ground-plane or Euclidean range. Both shoulders and hips must be confidently visible. No valid torso, ambiguous people, or depth older than 0.8 seconds blocks forward approach; there is no ultrasonic fallback for person distance. Multiple people may have individual preview labels, but autonomous approach requires exactly one valid person.

Ultrasonic turn-clearance checks remain separate. This does not implement depth-based obstacle avoidance. Existing supervised standing/rotation behavior remains. The camera must move with the head for the existing head-search logic to work.

Activate the environment containing the working pyrealsense2-extended installation, then:

```bash
cd ~/Robodog/pidog/newtest
python camera_tracking_v3.py --realsense --model yolo11n-pose.pt --imgsz 320
```

Close preview before starting the robot program:

```bash
python robodog_main_v1.py --realsense --model yolo11n-pose.pt --stop-cm 60 --supervised
```

The existing local pose model can be used instead. G/voice recall starts the approach; Space stops, R rearms, Q quits. Keep a single stationary person and clear turning space for supervised testing. Low camera placement that crops shoulders/hips will prevent approach. Slow inference may trigger the freshness stop; do not relax it to hide a performance issue.

Validation: 11 hardware-free tests cover aligned samples, invalid depth, source selection, original camera behavior, and stopping on depth loss. Python compilation passed. No physical robot or camera test was possible here.

Run tests from newtest: python -m unittest discover -s tests -v

Centering update: camera_tracking_v3, head_tracking_v4, and body_alignment_v6 now default to zero camera-center offsets. robodog_main_v1 inherits zero horizontal offset from body_alignment_v6. At 640x480 the reference is (320,240). Existing manual offset controls and --forward-offset-x remain available; omit custom offsets for the true feed center.

Regular video now defaults to /dev/video6 in preview, head tracking, body alignment, integrated main (through body alignment), calibration, and the capture helper. Calibration --camera accepts a device path or numeric index.

With --realsense, the SDK opens both color (bgr8) and metric depth (z16) and aligns depth to color; it does not open Linux video nodes individually. The /dev/video4 screenshot appears to show infrared illumination, not metric depth. The /dev/video2 screenshot alone cannot confirm its stream format. Close other camera viewers before running the program.
