#!/usr/bin/env python3

from realsense_camera import open_capture, leg_depth as torso_depth, draw_depth, TargetDepthGate, leg_pose
USE_REALSENSE = False
target_depth_gate = TargetDepthGate()

import cv2 as cv
import numpy as np
import time
import threading
import argparse

from ultralytics import YOLO
from pidog import Pidog


# ==========================================
# 1. GENERAL CONFIGURATION
# ==========================================

ENABLE_HEAD_MOVEMENT = True

CAMERA_DEVICE = "/dev/video6"

MODEL_NAME = "yolov8n-pose.pt"
TRACKER = "bytetrack.yaml"
SKIP_BUSY_INFERENCE = True

FRAME_WIDTH = 640
FRAME_HEIGHT = 480

IMAGE_SIZE = 320

MIN_CONFIDENCE = 0.40
KEYPOINT_CONFIDENCE = 0.50


# ==========================================
# 2. CAMERA CALIBRATION
# ==========================================

CENTER_OFFSET_X = 0.0
CENTER_OFFSET_Y = 0.0

# Smaller adaptive center region
MIN_TOLERANCE = 0.04
MAX_TOLERANCE = 0.10

VERTICAL_TOLERANCE = 0.06

FAR_PERSON_SIZE = 0.25
CLOSE_PERSON_SIZE = 0.85


# ==========================================
# 3. HEAD SERVO CONFIGURATION
# ==========================================

HEAD_SPEED = 50

MIN_YAW = -35
MAX_YAW = 35

MIN_PITCH = -20
MAX_PITCH = 20

HEAD_ROLL = 0

YAW_SIGN = -1
PITCH_SIGN = -1

# Balanced proportional feedback
KP_YAW = 7.0
KP_PITCH = 6.0

# Reduce overshooting
MAX_YAW_STEP = 4.0
MAX_PITCH_STEP = 3.0

SERVO_UPDATE_INTERVAL = 0.15

# Smooth camera measurement fluctuations
SMOOTHING_FACTOR = 0.60

REQUIRED_CONFIRMATIONS = 2

TARGET_LOST_TIMEOUT = 0.5
MAX_FRAME_AGE = 0.45
HYSTERESIS_RATIO = 0.55
SETTLE_AFTER_MOVE = 0.08
SEARCH_ENABLED = False  # Press F to enable supervised head-only recovery.
SEARCH_WINDOW = 1.5
SEARCH_MAX_DEGREES = 8.0
SEARCH_STEP = 2.0
SEARCH_EDGE_ERROR = 0.45



# ==========================================
# 4. YOLO POSE KEYPOINTS
# ==========================================

NOSE = 0

LEFT_EYE = 1
RIGHT_EYE = 2

LEFT_EAR = 3
RIGHT_EAR = 4


# ==========================================
# 5. GLOBAL VARIABLES
# ==========================================

my_dog = None

current_yaw = 0.0
current_pitch = 0.0

tracking_enabled = False


# ==========================================
# 6. LIMIT VALUES
# ==========================================

def clamp(value, minimum, maximum):
    return max(
        minimum,
        min(value, maximum)
    )


# ==========================================
# 7. INITIALIZE ROBOT
# ==========================================

def initialize_robot():
    global my_dog
    print("\nInitializing PiDog...")
    my_dog = Pidog()
    time.sleep(0.5)
    my_dog.body_stop()
    # Initialize neutral head position.
    # No explicit leg movement commands.
    my_dog.head_move(
        [[0, 0, 0]],
        immediately=True,
        speed=HEAD_SPEED
    )
    my_dog.wait_all_done()
    print("Head controller initialized.")
    print("Leg navigation disabled.")
    input(
        "Check robot stability and head clearance. "
        "Press Enter to continue..."
    )


# ==========================================
# 8. MOVE HEAD
# ==========================================

def move_head(yaw, pitch):
    global current_yaw
    global current_pitch
    yaw = float(
        clamp(yaw, MIN_YAW, MAX_YAW)
    )
    pitch = float(
        clamp(pitch, MIN_PITCH, MAX_PITCH)
    )
    if ENABLE_HEAD_MOVEMENT:
        # Prevent movement commands from
        # accumulating in the servo queue.
        if not my_dog.is_head_done():
            return False
        my_dog.head_move(
            [[yaw, HEAD_ROLL, pitch]],
            immediately=False,
            speed=HEAD_SPEED
        )
    current_yaw = yaw
    current_pitch = pitch
    return True


# ==========================================
# 9. RESET HEAD
# ==========================================

def reset_head():
    global current_yaw
    global current_pitch
    if ENABLE_HEAD_MOVEMENT:
        my_dog.head_stop()
        my_dog.head_move(
            [[0, 0, 0]],
            immediately=True,
            speed=HEAD_SPEED
        )
        my_dog.wait_head_done()
    current_yaw = 0.0
    current_pitch = 0.0
    print("Head returned to neutral.")


# ==========================================
# 10. VALIDATE POSE KEYPOINT
# ==========================================

def valid_keypoint(points, confidence, index):
    if points is None:
        return False
    if confidence is None:
        return False
    if index >= len(points):
        return False
    if index >= len(confidence):
        return False
    x, y = points[index]
    if not np.isfinite(x):
        return False
    if not np.isfinite(y):
        return False
    if not np.isfinite(confidence[index]):
        return False
    if x <= 0 or y <= 0:
        return False
    return confidence[index] >= KEYPOINT_CONFIDENCE


# ==========================================
# 11. GET FACE POSITION
# ==========================================

def get_head_position(points, confidence):
    # Priority 1: midpoint between eyes
    if (
        valid_keypoint(
            points, confidence, LEFT_EYE
        )
        and valid_keypoint(
            points, confidence, RIGHT_EYE
        )
    ):
        position = (
            points[LEFT_EYE]
            + points[RIGHT_EYE]
        ) / 2
        return position, "EYES"
    # Priority 2: midpoint between ears
    if (
        valid_keypoint(
            points, confidence, LEFT_EAR
        )
        and valid_keypoint(
            points, confidence, RIGHT_EAR
        )
    ):
        position = (
            points[LEFT_EAR]
            + points[RIGHT_EAR]
        ) / 2
        return position, "EARS"
    # Priority 3: nose
    if valid_keypoint(
        points, confidence, NOSE
    ):
        return points[NOSE], "NOSE"
    return None, "FACE NOT VISIBLE"


# ==========================================
# 12. ADAPTIVE ALIGNMENT TOLERANCE
# ==========================================

def calculate_tolerance(box, width, height):
    x1, y1, x2, y2 = box
    person_width = max(1, x2 - x1)
    person_height = max(1, y2 - y1)
    size_ratio = max(
        person_width / width,
        person_height / height
    )
    proximity = clamp(
        (size_ratio - FAR_PERSON_SIZE)
        / (CLOSE_PERSON_SIZE - FAR_PERSON_SIZE),
        0.0,
        1.0
    )
    # Close person = narrow center region.
    # Far person = slightly wider region.
    tolerance = (
        MAX_TOLERANCE
        - proximity
        * (MAX_TOLERANCE - MIN_TOLERANCE)
    )
    return tolerance


# ==========================================
# 13. PROPORTIONAL HEAD CONTROLLER
# ==========================================

class AxisControl:
    """Schmitt-trigger deadband with correction proportional to excess error."""
    def __init__(self):
        self.active = False
        self.direction = 0
    def reset(self):
        self.active = False
        self.direction = 0
    def correction(self, error, outer, gain, sign, limit):
        inner = outer * HYSTERESIS_RATIO
        direction = 1 if error > 0 else -1
        if self.active and (abs(error) <= inner or direction != self.direction):
            self.reset()
            return 0.0
        if not self.active:
            if abs(error) <= outer:
                return 0.0
            self.active = True
            self.direction = direction
        excess = max(0.0, abs(error) - inner)
        return clamp(sign * direction * gain * excess, -limit, limit)


yaw_control = AxisControl()
pitch_control = AxisControl()


def reset_feedback():
    yaw_control.reset()
    pitch_control.reset()


def update_head(error_x, error_y, deadband_x, deadband_y):
    yaw_change = yaw_control.correction(error_x, deadband_x, KP_YAW,
                                         YAW_SIGN, MAX_YAW_STEP)
    pitch_change = pitch_control.correction(error_y, deadband_y, KP_PITCH,
                                             PITCH_SIGN, MAX_PITCH_STEP)
    if abs(yaw_change) < 0.1 and abs(pitch_change) < 0.1:
        return "CENTERED - HOLDING"
    yaw = clamp(current_yaw + yaw_change, MIN_YAW, MAX_YAW)
    pitch = clamp(current_pitch + pitch_change, MIN_PITCH, MAX_PITCH)
    if abs(yaw-current_yaw) < 0.1 and abs(pitch-current_pitch) < 0.1:
        return "SERVO LIMIT - HOLDING"
    return "TRACKING FACE" if move_head(yaw, pitch) else "WAITING FOR SERVO"


class LatestCamera:
    """Single-slot camera buffer; capture thread owns read and release."""
    def __init__(self, cap):
        self.cap = cap
        self.lock = threading.Lock()
        self.halt = threading.Event()
        self.latest = None
        self.failed = False
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()
    def run(self):
        sequence = 0
        try:
            while not self.halt.is_set():
                captured = time.monotonic()
                ok, frame = self.cap.read()
                with self.lock:
                    if not ok:
                        self.failed = True
                        return
                    sequence += 1
                    self.latest = (sequence, captured, frame)
                if USE_REALSENSE:
                    target_depth_gate.observe_frame(frame)
        except Exception:
            with self.lock:
                self.failed = True
        finally:
            self.cap.release()
    def get(self):
        with self.lock:
            return self.latest, self.failed
    def close(self):
        self.halt.set()
        self.thread.join(timeout=2)
        if self.thread.is_alive():
            print("Camera capture did not exit promptly.")


# ==========================================
# 14. DRAW READABLE TEXT
# ==========================================

def draw_text(
    frame,
    text,
    position,
    color=(0, 255, 255)
):
    cv.putText(
        frame,
        text,
        position,
        cv.FONT_HERSHEY_SIMPLEX,
        0.50,
        (0, 0, 0),
        3
    )
    cv.putText(
        frame,
        text,
        position,
        cv.FONT_HERSHEY_SIMPLEX,
        0.50,
        color,
        1
    )


# ==========================================
# 15. DETECT PEOPLE AND FACES
# ==========================================

def detect_people(model, frame):
    results = model.track(
        frame,
        persist=True,
        tracker=TRACKER,
        classes=[0],
        conf=MIN_CONFIDENCE,
        imgsz=IMAGE_SIZE,
        device="cpu",
        verbose=False
    )
    people = []
    for result in results:
        if result.boxes is None:
            continue
        points = None
        confidence = None
        if result.keypoints is not None:
            points = (
                result.keypoints.xy
                .cpu()
                .numpy()
            )
            if result.keypoints.conf is not None:
                confidence = (
                    result.keypoints.conf
                    .cpu()
                    .numpy()
                )
        for index, box in enumerate(result.boxes):
            x1, y1, x2, y2 = map(
                int,
                box.xyxy[0]
            )
            track_id = None
            if box.id is not None:
                track_id = int(box.id[0])
            person_points = None
            person_confidence = None
            if (
                points is not None
                and index < len(points)
            ):
                person_points = points[index]
            if (
                confidence is not None
                and index < len(confidence)
            ):
                person_confidence = confidence[index]
            position, source, _, _ = leg_pose(person_points, person_confidence, (x1, y1, x2, y2))
            people.append({
                **torso_depth(frame, person_points, person_confidence),
                "id": track_id,
                "box": (x1, y1, x2, y2),
                "confidence": float(box.conf[0]),
                "position": position,
                "source": source
            })
    if USE_REALSENSE:
        target_depth_gate.update(people)
    return people


# ==========================================
# 16. MAIN PROGRAM
# ==========================================

def configure():
    global USE_REALSENSE
    global HEAD_SPEED, KP_YAW, KP_PITCH, MAX_YAW_STEP, MAX_PITCH_STEP
    global SERVO_UPDATE_INTERVAL, SMOOTHING_FACTOR, SETTLE_AFTER_MOVE
    global MODEL_NAME, IMAGE_SIZE, TRACKER, SKIP_BUSY_INFERENCE, ENABLE_HEAD_MOVEMENT
    parser = argparse.ArgumentParser(description="PiDog V4 visual head tracking")
    parser.add_argument("--fast", action="store_true", help="Experimental faster servo profile")
    parser.add_argument("--model", default=MODEL_NAME, help="Pose model path, including exported NCNN model")
    parser.add_argument("--imgsz", type=int, default=IMAGE_SIZE, choices=[256, 320, 416])
    parser.add_argument("--tracker", default=TRACKER, choices=["bytetrack.yaml", "botsort.yaml"])
    parser.add_argument("--infer-while-moving", action="store_true", help="Keep inference active during servo settling for comparison")
    parser.add_argument("--preview", action="store_true", help="Disable robot initialization and servo commands")
    parser.add_argument("--realsense", action="store_true", help="Use aligned RealSense color/depth")
    args = parser.parse_args()
    USE_REALSENSE = args.realsense
    target_depth_gate.enabled = USE_REALSENSE
    MODEL_NAME, IMAGE_SIZE, TRACKER = args.model, args.imgsz, args.tracker
    SKIP_BUSY_INFERENCE = not args.infer_while_moving
    ENABLE_HEAD_MOVEMENT = not args.preview
    if args.fast:
        HEAD_SPEED = 60
        KP_YAW, KP_PITCH = 8.0, 7.0
        MAX_YAW_STEP, MAX_PITCH_STEP = 5.0, 4.0
        SERVO_UPDATE_INTERVAL = 0.10
        SMOOTHING_FACTOR = 0.70
        SETTLE_AFTER_MOVE = 0.03
    print(f"Profile: {'FAST (experimental)' if args.fast else 'BALANCED'} | Tracker: {TRACKER} | Model: {MODEL_NAME}")


def main():
    global tracking_enabled
    global CENTER_OFFSET_X
    global CENTER_OFFSET_Y
    global YAW_SIGN
    global PITCH_SIGN
    global SEARCH_ENABLED
    configure()
    print("================================")
    print("    PIDOG HEAD TRACKING V4")
    print("================================")
    print("Loading YOLO Pose model...")
    model = YOLO(MODEL_NAME, task="pose")
    print("Model loaded.")
    # ======================================
    # INITIALIZE CAMERA
    # ======================================
    cap = open_capture(CAMERA_DEVICE, USE_REALSENSE)
    if not cap.isOpened():
        print("ERROR: Camera unavailable.")
        cap.release()
        return
    cap.set(
        cv.CAP_PROP_FRAME_WIDTH,
        FRAME_WIDTH
    )
    cap.set(
        cv.CAP_PROP_FRAME_HEIGHT,
        FRAME_HEIGHT
    )
    cap.set(
        cv.CAP_PROP_BUFFERSIZE,
        1
    )
    # ======================================
    # TRACKING VARIABLES
    # ======================================
    target_id = None
    has_target = False
    smoothed_position = None
    previous_source = None
    confirmation_count = 0
    last_target_seen = 0.0
    last_servo_update = 0.0
    last_print = 0.0
    frame_count = 0
    inference_count = 0
    inference_seconds = 0.0
    skipped_frames = 0
    start_time = time.monotonic()
    action = "TRACKING PAUSED"
    camera = None
    last_sequence = -1
    fresh_after = 0.0
    waiting_for_servo = False
    search_travel = 0.0
    search_direction = 0
    search_armed = False
    try:
        if ENABLE_HEAD_MOVEMENT:
            initialize_robot()
        else:
            print("Simulation mode: motors disabled.")
        camera = LatestCamera(cap)
        start_time = time.monotonic()
        print("\nKeyboard controls:")
        print("T - Enable/pause automatic tracking")
        print("J/L - Manual yaw")
        print("I/K - Manual pitch")
        print("X - Reverse yaw direction")
        print("Y - Reverse pitch direction")
        print("A/D - Adjust horizontal center")
        print("W/S - Adjust vertical center")
        print("R - Reset head")
        print("F - Toggle bounded head search (off by default)")
        print("Q - Quit")
        print("\nAutomatic tracking starts PAUSED.")
        while True:
            # ==================================
            # CAPTURE CAMERA FRAME
            # ==================================
            item, failed = camera.get()
            if failed:
                raise RuntimeError("Camera capture failed")
            if item is None:
                if time.monotonic() - start_time > 5:
                    raise RuntimeError("Camera did not deliver a frame")
                time.sleep(0.005)
                continue
            sequence, captured, original = item
            if time.monotonic() - captured > 2:
                raise RuntimeError("Camera stalled")
            if sequence == last_sequence:
                time.sleep(0.005)
                continue
            last_sequence = sequence
            frame = original.copy()
            frame_count += 1
            height, width = frame.shape[:2]
            center_x = (
                width / 2
                + width * CENTER_OFFSET_X
            )
            center_y = (
                height / 2
                + height * CENTER_OFFSET_Y
            )
            # ==================================
            # DETECT PEOPLE
            # ==================================
            # Check servo completion BEFORE expensive inference, so the next
            # eligible image is captured after movement and settling.
            now = time.monotonic()
            if waiting_for_servo and (not ENABLE_HEAD_MOVEMENT or my_dog.is_head_done()):
                waiting_for_servo = False
                fresh_after = now + SETTLE_AFTER_MOVE
            eligible = (not waiting_for_servo and captured >= fresh_after
                        and now - captured <= MAX_FRAME_AGE)
            inferred = eligible or not SKIP_BUSY_INFERENCE
            if inferred:
                began = time.monotonic()
                people = detect_people(model, frame)
                inference_seconds += time.monotonic() - began
                inference_count += 1
            else:
                people = []
                skipped_frames += 1
            now = time.monotonic()
            frame_age = now - captured
            fresh = inferred and eligible and frame_age <= MAX_FRAME_AGE
            # Only use people with valid
            # facial keypoints.
            valid_people = [
                person
                for person in people
                if person["position"] is not None
            ]
            # ==================================
            # FIND EXISTING TRACKING TARGET
            # ==================================
            target = None
            if fresh and has_target and target_id is not None:
                for person in valid_people:
                    if person["id"] == target_id:
                        target = person
                        break
            # If the tracker temporarily does not
            # provide an ID, support single-person
            # tracking using valid face keypoints.
            if (
                fresh
                and has_target
                and target_id is None
                and len(people) == 1
                and len(valid_people) == 1
            ):
                target = valid_people[0]
                target_id = target["id"]
            # ==================================
            # AUTOMATIC TARGET REACQUISITION
            # ==================================
            if target is None and fresh:
                time_since_seen = (
                    now - last_target_seen
                )
                # Wait briefly for the original
                # tracking ID before releasing it.
                if (
                    not has_target
                    or time_since_seen
                    >= TARGET_LOST_TIMEOUT
                ):
                    has_target = False
                    target_id = None
                    # Automatically acquire a target
                    # only when exactly one person
                    # is visible.
                    if (
                        len(people) == 1
                        and len(valid_people) == 1
                    ):
                        target = valid_people[0]
                        target_id = target["id"]
                        has_target = True
                        smoothed_position = None
                        previous_source = None
                        confirmation_count = 0
                        print(
                            f"Target acquired: {target_id}"
                        )
            if len(people) > 1:
                search_armed = False
            if len(people) != 1 or not fresh:
                target = None
            # ==================================
            # INITIALIZE FRAME VALUES
            # ==================================
            error_x = 0.0
            error_y = 0.0
            tolerance = MAX_TOLERANCE
            source = "NONE"
            raw_position = None
            # ==================================
            # PROCESS FACE POSITION
            # ==================================
            if target is not None:
                last_target_seen = captured
                search_travel = 0.0
                search_armed = True
                raw_position = target["position"]
                source = target["source"]
                # Reset smoothing when switching
                # between different facial landmarks.
                if source != previous_source:
                    smoothed_position = None
                    confirmation_count = 0
                    previous_source = source
                    reset_feedback()
                # Smooth face coordinates.
                if smoothed_position is None:
                    smoothed_position = (
                        raw_position.astype(float)
                    )
                else:
                    smoothed_position = (
                        SMOOTHING_FACTOR
                        * raw_position
                        + (1 - SMOOTHING_FACTOR)
                        * smoothed_position
                    )
                confirmation_count = min(
                    confirmation_count + 1,
                    REQUIRED_CONFIRMATIONS
                )
                # Calculate adaptive center region.
                tolerance = calculate_tolerance(
                    target["box"],
                    width,
                    height
                )
                # Horizontal and vertical errors.
                error_x = (
                    smoothed_position[0] - center_x
                ) / (width / 2)
                error_y = (
                    smoothed_position[1] - center_y
                ) / (height / 2)
                search_direction = (1 if error_x > 0 else -1) if abs(error_x) >= SEARCH_EDGE_ERROR else 0
                deadband_x = 2 * tolerance
                deadband_y = 2 * VERTICAL_TOLERANCE
                # ==============================
                # AUTOMATIC HEAD MOVEMENT
                # ==============================
                if not tracking_enabled:
                    action = "TRACKING PAUSED"
                elif (
                    confirmation_count
                    < REQUIRED_CONFIRMATIONS
                ):
                    action = "CONFIRMING TARGET"
                elif (
                    now - last_servo_update
                    >= SERVO_UPDATE_INTERVAL
                ):
                    action = update_head(
                        error_x,
                        error_y,
                        deadband_x,
                        deadband_y
                    )
                    last_servo_update = now
                    if action == "TRACKING FACE":
                        waiting_for_servo = True
                        smoothed_position = None
            # ==================================
            # HANDLE TEMPORARY TARGET LOSS
            # ==================================
            else:
                if fresh:
                    smoothed_position = None
                    confirmation_count = 0
                    previous_source = None
                    reset_feedback()
                # IMPORTANT:
                # Do not disable tracking_enabled.
                # Hold the head and automatically
                # recover when the face reappears.
                if not tracking_enabled:
                    action = "TRACKING PAUSED"
                elif not fresh:
                    action = "WAITING FOR FRESH FRAME"
                elif len(people) > 1:
                    search_armed = False
                    action = "MULTIPLE PEOPLE - HOLD"
                elif len(people) == 1:
                    action = "REACQUIRING - HOLD HEAD"
                else:
                    action = "NO PERSON - HOLD HEAD"
                    # Only search briefly in the last observed edge direction.
                    # No blind sweeping or leg commands.
                    if (SEARCH_ENABLED and search_armed and search_direction
                            and now - last_target_seen <= SEARCH_WINDOW
                            and search_travel < SEARCH_MAX_DEGREES
                            and now - last_servo_update >= SERVO_UPDATE_INTERVAL):
                        step = min(SEARCH_STEP, SEARCH_MAX_DEGREES - search_travel)
                        next_yaw = clamp(current_yaw + YAW_SIGN * search_direction * step,
                                         MIN_YAW, MAX_YAW)
                        actual_step = abs(next_yaw - current_yaw)
                        if actual_step >= 0.1 and move_head(next_yaw, current_pitch):
                            search_travel += actual_step
                            last_servo_update = now
                            waiting_for_servo = True
                            action = "BOUNDED SEARCH"
                        elif actual_step < 0.1:
                            search_armed = False
            # ==================================
            # CALCULATE ALIGNMENT REGION
            # ==================================
            left_boundary = int(
                clamp(
                    center_x - width * tolerance,
                    0,
                    width - 1
                )
            )
            right_boundary = int(
                clamp(
                    center_x + width * tolerance,
                    0,
                    width - 1
                )
            )
            upper_boundary = int(
                clamp(
                    center_y
                    - height * VERTICAL_TOLERANCE,
                    0,
                    height - 1
                )
            )
            lower_boundary = int(
                clamp(
                    center_y
                    + height * VERTICAL_TOLERANCE,
                    0,
                    height - 1
                )
            )
            # ==================================
            # DRAW ALIGNMENT REGION
            # ==================================
            overlay = frame.copy()
            cv.rectangle(
                overlay,
                (left_boundary, upper_boundary),
                (right_boundary, lower_boundary),
                (0, 255, 0),
                -1
            )
            frame = cv.addWeighted(
                overlay,
                0.12,
                frame,
                0.88,
                0
            )
            cv.rectangle(
                frame,
                (left_boundary, upper_boundary),
                (right_boundary, lower_boundary),
                (255, 0, 0),
                2
            )
            cv.rectangle(frame,
                         (int(center_x-width*tolerance*HYSTERESIS_RATIO),
                          int(center_y-height*VERTICAL_TOLERANCE*HYSTERESIS_RATIO)),
                         (int(center_x+width*tolerance*HYSTERESIS_RATIO),
                          int(center_y+height*VERTICAL_TOLERANCE*HYSTERESIS_RATIO)),
                         (0, 255, 0), 1)
            # Horizontal crosshair
            cv.line(
                frame,
                (0, int(center_y)),
                (width - 1, int(center_y)),
                (0, 255, 255),
                1
            )
            # Vertical crosshair
            cv.line(
                frame,
                (int(center_x), 0),
                (int(center_x), height - 1),
                (0, 255, 255),
                1
            )
            # ==================================
            # DRAW PERSON DETECTIONS
            # ==================================
            for person in people:
                x1, y1, x2, y2 = person["box"]
                if person is target:
                    color = (0, 255, 0)
                    label = (
                        f"Target {person['id']} "
                        f"{person['confidence']:.2f}"
                    )
                else:
                    color = (0, 165, 255)
                    label = (
                        f"Person {person['id']} "
                        f"{person['confidence']:.2f}"
                    )
                cv.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2
                )
                draw_text(
                    frame,
                    label,
                    (x1, max(y1 - 10, 20)),
                    color
                )
            # ==================================
            # DRAW RAW FACE POSITION
            # ==================================
            if raw_position is not None:
                raw_x, raw_y = map(
                    int,
                    raw_position
                )
                cv.circle(
                    frame,
                    (raw_x, raw_y),
                    5,
                    (0, 0, 255),
                    -1
                )
            # ==================================
            # DRAW SMOOTHED FACE POSITION
            # ==================================
            if target is not None and smoothed_position is not None:
                target_x, target_y = map(
                    int,
                    smoothed_position
                )
                cv.circle(
                    frame,
                    (target_x, target_y),
                    8,
                    (255, 255, 0),
                    2
                )
                cv.line(
                    frame,
                    (int(center_x), int(center_y)),
                    (target_x, target_y),
                    (255, 255, 0),
                    2
                )
            # ==================================
            # CALCULATE FPS
            # ==================================
            elapsed = (
                time.monotonic() - start_time
            )
            fps = frame_count / max(
                elapsed,
                0.001
            )
            # ==================================
            # DISPLAY SYSTEM INFORMATION
            # ==================================
            display_lines = [
                f"Vision FPS: {inference_count / max(elapsed, .001):.1f}",
                f"Inference: {1000 * inference_seconds / max(inference_count, 1):.0f} ms",
                f"People: {len(people)}",
                f"Target ID: {target_id}",
                f"Source: {source}",
                f"Tracking: {tracking_enabled}",
                f"Yaw: {current_yaw:.1f}",
                f"Pitch: {current_pitch:.1f}",
                f"X error: {error_x:.2f}",
                f"Y error: {error_y:.2f}",
                f"Offset X: {CENTER_OFFSET_X:.2f}",
                f"Offset Y: {CENTER_OFFSET_Y:.2f}",
                f"Tolerance: {tolerance * 100:.1f}%",
                f"Frame age: {frame_age*1000:.0f} ms",
                f"Search: {SEARCH_ENABLED}"
            ]
            # Dark information panel for readability.
            info_overlay = frame.copy()
            cv.rectangle(
                info_overlay,
                (0, 0),
                (230, 310),
                (0, 0, 0),
                -1
            )
            frame = cv.addWeighted(
                info_overlay,
                0.35,
                frame,
                0.65,
                0
            )
            for index, text in enumerate(
                display_lines
            ):
                draw_text(
                    frame,
                    text,
                    (10, 20 + index * 20)
                )
            # ==================================
            # DISPLAY ACTION STATUS
            # ==================================
            if action.startswith("CENTERED"):
                action_color = (0, 255, 0)
            elif action == "TRACKING FACE":
                action_color = (0, 255, 0)
            elif action == "TRACKING PAUSED":
                action_color = (0, 165, 255)
            else:
                action_color = (0, 255, 255)
            cv.rectangle(
                frame,
                (0, height - 40),
                (width - 1, height - 1),
                (0, 0, 0),
                -1
            )
            cv.putText(
                frame,
                action,
                (10, height - 13),
                cv.FONT_HERSHEY_SIMPLEX,
                0.65,
                action_color,
                2
            )
            # ==================================
            # TERMINAL OUTPUT
            # ==================================
            if now - last_print >= 0.5:
                print(
                    f"Tracking: {tracking_enabled} | "
                    f"Target: {target_id} | "
                    f"Source: {source} | "
                    f"Yaw: {current_yaw:.1f} | "
                    f"Pitch: {current_pitch:.1f} | "
                    f"X error: {error_x:.2f} | "
                    f"Y error: {error_y:.2f} | "
                    f"{action}",
                    flush=True
                )
                last_print = now
            # ==================================
            # DISPLAY CAMERA WINDOW
            # ==================================
            if USE_REALSENSE:
                draw_depth(frame, [target] if target is not None else [])
            cv.imshow(
                "PiDog Head Tracking V4",
                frame
            )
            # ==================================
            # KEYBOARD CONTROLS
            # ==================================
            key = cv.waitKey(1) & 0xFF
            reset_tracking = False
            # Quit
            if key == ord("q"):
                break
            # Enable or pause tracking
            elif key == ord("t"):
                tracking_enabled = (
                    not tracking_enabled
                )
                reset_tracking = True
                if tracking_enabled:
                    print(
                        "\nAutomatic tracking enabled."
                    )
                else:
                    if ENABLE_HEAD_MOVEMENT:
                        my_dog.head_stop()
                    print(
                        "\nAutomatic tracking paused."
                    )
            # Manual negative yaw
            elif key == ord("j"):
                tracking_enabled = False
                move_head(
                    current_yaw - 5,
                    current_pitch
                )
                reset_tracking = True
            # Manual positive yaw
            elif key == ord("l"):
                tracking_enabled = False
                move_head(
                    current_yaw + 5,
                    current_pitch
                )
                reset_tracking = True
            # Manual positive pitch
            elif key == ord("i"):
                tracking_enabled = False
                move_head(
                    current_yaw,
                    current_pitch + 5
                )
                reset_tracking = True
            # Manual negative pitch
            elif key == ord("k"):
                tracking_enabled = False
                move_head(
                    current_yaw,
                    current_pitch - 5
                )
                reset_tracking = True
            # Reverse yaw direction
            elif key == ord("x"):
                tracking_enabled = False
                YAW_SIGN *= -1
                reset_tracking = True
                print(f"YAW_SIGN = {YAW_SIGN}")
            # Reverse pitch direction
            elif key == ord("y"):
                tracking_enabled = False
                PITCH_SIGN *= -1
                reset_tracking = True
                print(f"PITCH_SIGN = {PITCH_SIGN}")
            # Shift camera center left
            elif key == ord("a"):
                tracking_enabled = False
                CENTER_OFFSET_X = clamp(
                    CENTER_OFFSET_X - 0.01,
                    -0.25,
                    0.25
                )
                reset_tracking = True
                print(
                    f"Offset X: {CENTER_OFFSET_X:.2f}"
                )
            # Shift camera center right
            elif key == ord("d"):
                tracking_enabled = False
                CENTER_OFFSET_X = clamp(
                    CENTER_OFFSET_X + 0.01,
                    -0.25,
                    0.25
                )
                reset_tracking = True
                print(
                    f"Offset X: {CENTER_OFFSET_X:.2f}"
                )
            # Shift camera center upward
            elif key == ord("w"):
                tracking_enabled = False
                CENTER_OFFSET_Y = clamp(
                    CENTER_OFFSET_Y - 0.01,
                    -0.25,
                    0.25
                )
                reset_tracking = True
                print(
                    f"Offset Y: {CENTER_OFFSET_Y:.2f}"
                )
            # Shift camera center downward
            elif key == ord("s"):
                tracking_enabled = False
                CENTER_OFFSET_Y = clamp(
                    CENTER_OFFSET_Y + 0.01,
                    -0.25,
                    0.25
                )
                reset_tracking = True
                print(
                    f"Offset Y: {CENTER_OFFSET_Y:.2f}"
                )
            elif key == ord("f"):
                SEARCH_ENABLED = not SEARCH_ENABLED
                tracking_enabled = False
                reset_tracking = True
                print(f"Bounded search: {SEARCH_ENABLED}; press T to resume")
            # Reset head position
            elif key == ord("r"):
                tracking_enabled = False
                reset_head()
                reset_tracking = True
            # Clear old target information after
            # changing modes or calibration.
            if reset_tracking:
                reset_feedback()
                search_armed = False
                search_direction = 0
                search_travel = 0.0
                waiting_for_servo = True
                target_id = None
                has_target = False
                smoothed_position = None
                previous_source = None
                confirmation_count = 0
                last_target_seen = 0.0
                last_servo_update = 0.0
                if tracking_enabled:
                    action = "ACQUIRING TARGET"
                else:
                    action = "TRACKING PAUSED"
    except KeyboardInterrupt:
        print("\nHead tracking stopped.")
    finally:
        tracking_enabled = False
        if camera is not None:
            camera.close()
        else:
            cap.release()
        cv.destroyAllWindows()
        if my_dog is not None:
            try:
                my_dog.body_stop()
            finally:
                my_dog.close()
        elapsed = (
            time.monotonic() - start_time
        )
        fps = frame_count / max(
            elapsed,
            0.001
        )
        print("\n================================")
        print("          TEST SUMMARY")
        print("================================")
        print(f"Frames displayed: {frame_count}")
        print(f"Frames inferred: {inference_count}")
        print(f"Skipped busy/stale frames: {skipped_frames}")
        print(f"Vision FPS: {inference_count / max(elapsed, .001):.2f}")
        print(f"Mean inference + tracking: {1000 * inference_seconds / max(inference_count, 1):.1f} ms")
        print(f"Display FPS: {fps:.2f}")
        print("\nFinal calibration:")
        print(
            f"CENTER_OFFSET_X = "
            f"{CENTER_OFFSET_X:.2f}"
        )
        print(
            f"CENTER_OFFSET_Y = "
            f"{CENTER_OFFSET_Y:.2f}"
        )
        print(f"YAW_SIGN = {YAW_SIGN}")
        print(f"PITCH_SIGN = {PITCH_SIGN}")
        print("Program finished.")


# ==========================================
# 17. START PROGRAM
# ==========================================

if __name__ == "__main__":
    main()
