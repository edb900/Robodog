# Unsupervised fault-to-listening mode

Based on the uploaded Robodog-edb900-depth.zip, depth_test folder. This patch changes only the main controller and its tests; it preserves your closest-object depth processing, leg steering, gait speeds, and stopping thresholds.

## Install

Copy depth_test/robodog_main_v1.py from this ZIP over ~/Robodog/depth_test/robodog_main_v1.py. Keep all existing helper modules, speech models and YOLO weights. Tests and this guide are optional on the Pi.

## Run

source ~/robodog-env/bin/activate
cd ~/Robodog/depth_test
sudo "$(which python)" robodog_main_v1.py --realsense --model yolo11n-pose.pt --stop-cm 60 --unsupervised

Use --unsupervised instead of --supervised, never both. --unsupervised skips the startup Enter prompt. --supervised keeps the original manual fault rearm and startup prompt.

## Behavior

When a command raises a fault, the controller stops the body and head, records the error, discards queued commands and speech results spanning the fault, and waits up to 3 seconds for both servo groups to report idle. It then displays LISTENING and accepts a new command. It never repeats the failed action, automatically stands, or starts walking during recovery. Posture is marked unknown so the next motion command performs its existing preparation. Repeat a voice command if the program says it discarded speech spanning a fault.

Intentional voice Stop/Stay remains stopped until Resume or R. Keyboard Space retains manual R rearm. Shutdown never rearms. A failed stop command, unavailable servo status, or servos that remain busy keeps the fault latched. Startup failures, camera-thread failures that exit the UI, and microphone failures that stop the listening thread are not restarted by this mode. It handles command/movement faults, not automatic device reconnection.

Returning to LISTENING does not fix an IMU, depth or motor fault. A new command may stop again if the underlying problem remains. The existing forward depth and turn monitoring are still active. This mode is command recovery, not full environmental obstacle avoidance or proof that the robot is physically balanced.

Validation: 18 hardware-free tests passed, covering successful recovery without motion, supervised behavior, stationary waiting/timeouts, motor-stop errors, servo-status errors, shutdown, intentional Stop/Resume, and stale speech rejection. Two old test fixtures were corrected to include leg_pose and BODY_WALK_SPEED used by your uploaded code. Python syntax checked; no physical hardware test was performed.

Run tests from depth_test:
python -m unittest discover -s tests -v
