# Integrated depth update
Copy these files over the corresponding files in your active depth_test directory. Keep your existing models and voice_commands_v7.py. Only this directory is affected.

Motor-free test: `sudo "$(which python)" depth_sense_test.py --model yolo11n-pose.pt --imgsz 416`

Supervised main: `sudo "$(which python)" robodog_main_v1.py --realsense --model yolo11n-pose.pt --imgsz 416 --stop-cm 60 --steps-per-cycle 1 --walk-speed 70 --turn-speed 65 --supervised`

Use your existing model path if different. Add --allow-backward only after confirming clear rear space; camera cannot see behind. Forward/backward commands perform one gait cycle per utterance. Stop/stay stop movement; resume rearms intentional stops only. SPACE stops, R rearms after inspection, Q quits. Existing turn/posture commands are preserved. If 416 is too slow use 320. Walking preview remains optional (--walk-preview). Default RealSense is enabled. The 60 cm trial threshold is measured from camera, not nose or feet. Turn correction still uses ultrasonic in some cases. A shin with valid metric depth can be accepted after three consistent observations; no detection means no autonomous approach. Depth is not proof of identity or collision-free motion. Verify physically before increasing gait speed or reducing stop distance.
