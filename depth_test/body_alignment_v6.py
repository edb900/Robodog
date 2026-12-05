#!/usr/bin/env python3

from realsense_camera import open_capture, leg_depth as torso_depth, draw_depth, TargetDepthGate, leg_pose
USE_REALSENSE = False
target_depth_gate = TargetDepthGate()

import cv2 as cv
import numpy as np
import time
import threading
import argparse
import math
from pathlib import Path

from ultralytics import YOLO
from pidog import Pidog


# ==========================================
# 1. GENERAL CONFIGURATION
# ==========================================

ENABLE_HEAD_MOVEMENT = True

CAMERA_DEVICE = "/dev/video6"

MODEL_NAME = str(Path(__file__).resolve().parent / "yolov8n-pose_ncnn_model")
TRACKER = "bytetrack.yaml"
SKIP_BUSY_INFERENCE = True

FRAME_WIDTH = 640
FRAME_HEIGHT = 480

IMAGE_SIZE = 320

MIN_CONFIDENCE = 0.40
KEYPOINT_CONFIDENCE = 0.35
HUMAN_CONFIRMATIONS = 3
LOWER_SOURCES = ("KNEES", "ANKLES", "SHIN")
PARTIAL_PITCH_SCALE = 0.35
CAMERA_HFOV = 0.0  # Optional calibrated horizontal FOV; 0 retains V5 yaw trigger.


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

# Body turning is opt-in and limited to supervised tests.
BODY_TRIGGER = 15.0
BODY_RELEASE = 8.0
BODY_DWELL = 0.25
BODY_COOLDOWN = 0.5
BODY_BURST_REST = 2.0
AUTO_RECOVER_TURNS = False
SUPERVISED_TURNS = False
AUTO_REACQUIRE_TURNS = False
AUTO_REACQUIRE_APPROACH = False
DEMO_APPROACH = False
DEMO_MAX_SECONDS = 25.0
DEMO_MAX_CYCLES = 16
APPROACH_LOSS_TIMEOUT = 5.0
APPROACH_ALIGN_ERROR = 0.22  # normalized horizontal error with neutral head
APPROACH_STOP_CM = 45.0
APPROACH_RESUME_CM = 60.0
forward_seen = 0.0
forward_target_ok = False
BODY_MAX_CYCLES = 3
BODY_CLEARANCE_CM = 60.0
BODY_RESUME_CM = 70.0
CLEARANCE_CONFIRMATIONS = 3
SENSOR_FAULT_TIMEOUT = 10.0  # continuous invalid readings, not intermittent misses
ARM_WAIT_TIMEOUT = 30.0
PREPARE_CLEARANCE_TIMEOUT = 20.0
CLEARANCE_POLL_INTERVAL = 0.20
BODY_TURN_SPEED = 98  # Integrated main can override turn and walk speeds independently.
BODY_WALK_SPEED = 98
BODY_TURN_TIMEOUT = 10.0
GYRO_AXIS, GYRO_SIGN, GYRO_LSB_PER_DPS = 0, 1, 16.4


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


def validated_pose(points, confidence, box):
    """Conservative pose plausibility filter, not proof of identity or liveness."""
    x1, y1, x2, y2 = box
    w, h = max(1, x2-x1), max(1, y2-y1)
    def ok(i):
        if not valid_keypoint(points, confidence, i):
            return False
        x, y = points[i]
        return x1-.05*w <= x <= x2+.05*w and y1-.05*h <= y <= y2+.05*h
    def pair(a,b):
        if not (ok(a) and ok(b)):
            return False
        delta = np.linalg.norm(points[a]-points[b])
        return .025*w <= delta <= 1.1*max(w,h)
    count = sum(ok(i) for i in range(17))
    knees, ankles = pair(13,14), pair(15,16)
    def shin(k, a):
        if not (ok(k) and ok(a)):
            return False
        dx, dy = points[a] - points[k]
        return .08*h <= dy <= .98*h and abs(dx) <= max(.65*w, dy)
    left, right = shin(13,15), shin(14,16)
    lower_ok = (knees or ankles) and (left or right) and sum(ok(i) for i in (13,14,15,16)) >= 3
    if lower_ok:
        a,b = (13,14) if knees else (15,16)
        return (points[a]+points[b])/2, "KNEES" if knees else "ANKLES", True, count
    # An isolated pair or a single plausible shin can guide the head,
    # but cannot authorize a body turn or forward gait.
    if knees or ankles:
        a,b = (13,14) if knees else (15,16)
        return (points[a]+points[b])/2, "KNEES" if knees else "ANKLES", False, count
    if left or right:
        k,a = (13,15) if left else (14,16)
        return (points[k]+points[a])/2, "SHIN", False, count
    return None, "UNVERIFIED", False, count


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
        if abs(yaw_change) >= .1 and abs(yaw-current_yaw) < .1:
            return "YAW LIMIT - BODY ALIGNMENT"
        return "PITCH LIMIT - HORIZONTAL ACTIVE"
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
            position, source, body_ok, keypoint_count = validated_pose(
                person_points, person_confidence, (x1,y1,x2,y2)
            )
            measurement = torso_depth(frame, person_points, person_confidence)
            if USE_REALSENSE:
                position, source, body_ok, keypoint_count = leg_pose(
                    person_points, person_confidence, (x1,y1,x2,y2))
                # A single geometrically plausible shin is sufficient only
                # when it also has valid aligned metric depth. No box-only motion.
                if source == 'SHIN' and measurement['torso_depth_m'] is not None:
                    body_ok = True
                body_ok = body_ok and measurement['torso_depth_m'] is not None
            people.append({
                **measurement,
                "id": track_id,
                "box": (x1, y1, x2, y2),
                "confidence": float(box.conf[0]),
                "position": position,
                "source": source,
                "body_ok": body_ok,
                "keypoint_count": keypoint_count
            })
    if USE_REALSENSE:
        target_depth_gate.update(people)
    return people


# ==========================================
# 16. MAIN PROGRAM
# ==========================================

class BodyAbort(Exception):
    pass


class ClearanceHold(BodyAbort):
    pass


class InterruptedRange(BodyAbort):
    """Transient invalid range after a gait was commanded; not an obstacle."""
    def __init__(self, rotation, gait_done):
        super().__init__('Invalid range during turn')
        self.rotation = rotation
        self.gait_done = gait_done


class ClearanceMonitor:
    """Conservative gate over the library's cached range API.

    Polls spaced in time, not guaranteed independent hardware samples.
    Every observed invalid/close reading immediately closes the gate.
    """
    def __init__(self, stop=None, resume=None):
        self.stop = BODY_CLEARANCE_CM if stop is None else stop
        self.resume = BODY_RESUME_CM if resume is None else resume
        self.reset()

    def reset(self):
        self.distance = float('nan')
        self.clear = False
        self.count = 0
        self.invalid_since = None
        self.invalid_polls = 0
        self.last_count = float('-inf')
        self.status = 'WAIT CLEARANCE'
        self.fault = False

    def observe(self, distance, now):
        self.distance = distance
        if not math.isfinite(distance) or not 2 <= distance <= 400:
            self.clear = False
            self.count = 0
            if self.invalid_since is None:
                self.invalid_since = now
            if now - self.last_count >= CLEARANCE_POLL_INTERVAL:
                self.invalid_polls += 1
                self.last_count = now
            self.fault = self.fault or now - self.invalid_since >= SENSOR_FAULT_TIMEOUT
            self.status = 'SENSOR FAULT' if self.fault else 'INVALID - HOLD'
            return
        self.invalid_since = None
        if self.fault:
            self.clear = False
            self.status = 'SENSOR FAULT - REARM'
            return
        if distance <= self.stop:
            self.clear = False
            self.count = 0
            self.last_count = now
            self.status = 'OBSTACLE - HOLD'
        elif self.clear:
            self.status = 'CLEAR'
        elif distance < self.resume:
            self.count = 0
            self.last_count = now
            self.status = f'WAIT {self.resume:g} CM'
        elif now - self.last_count >= CLEARANCE_POLL_INTERVAL:
            self.last_count = now
            self.count += 1
            self.clear = self.count >= CLEARANCE_CONFIRMATIONS
            self.status = 'CLEAR' if self.clear else f'CLEARANCE {self.count}/{CLEARANCE_CONFIRMATIONS}'

    def poll(self):
        try:
            if self is approach_clearance and target_depth_gate.enabled:
                distance = target_depth_gate.check(0) * 100.0
            else:
                distance = float(my_dog.read_distance())
        except Exception:
            distance = float('nan')
        self.observe(distance, time.monotonic())
        return self.clear


clearance = ClearanceMonitor()
approach_clearance = ClearanceMonitor(APPROACH_STOP_CM, APPROACH_RESUME_CM)

def turn_clear():
    return SUPERVISED_TURNS or clearance.clear


def check_body_clearance():
    if SUPERVISED_TURNS:
        return clearance.distance
    if not clearance.poll():
        raise ClearanceHold(clearance.status)
    return clearance.distance


# Only the GUI thread reads keyboard events. The motor worker checks cancellation.
body_cancel = threading.Event()


def body_key():
    if body_cancel.is_set():
        raise BodyAbort("Operator stop")


class BodyWorker:
    def __init__(self):
        self.thread = None
        self.result = None
        self.kind = None

    @property
    def busy(self):
        return self.thread is not None

    def start(self, kind, fn, *args):
        if self.busy:
            raise RuntimeError("Body worker already active")
        body_cancel.clear()
        self.kind = kind
        self.result = None
        def run():
            try:
                body_key()
                self.result = (kind, fn(*args), None)
            except Exception as exc:
                try:
                    my_dog.body_stop()
                    if kind in ("prepare", "recover"):
                        my_dog.head_stop()
                except Exception as stop_exc:
                    print(f"Motor stop error: {stop_exc}", flush=True)
                self.result = (kind, None, exc)
        self.thread = threading.Thread(target=run, name="body-motor")
        self.thread.start()

    def collect(self):
        if not self.busy or self.thread.is_alive():
            return None
        self.thread.join()
        self.thread = None
        result = self.result
        self.result = None
        return result

    def cancel(self):
        body_cancel.set()

    def close(self):
        self.cancel()
        if self.thread is not None:
            self.thread.join()
            self.thread = None


def gyro_rate():
    value = float(my_dog.gyroData[GYRO_AXIS]) / GYRO_LSB_PER_DPS
    if not math.isfinite(value):
        raise BodyAbort("Invalid IMU reading")
    return value


def wait_stationary_clearance(stage, recovering=False):
    """Wait without commanding any leg motion; never treat an invalid echo as clear."""
    if SUPERVISED_TURNS:
        body_key()
        return
    deadline = time.monotonic() + PREPARE_CLEARANCE_TIMEOUT
    while True:
        body_key()
        if clearance.poll():
            return
        if clearance.fault or (recovering and clearance.status == 'OBSTACLE - HOLD'):
            raise BodyAbort(stage + ': ' + clearance.status)
        if time.monotonic() >= deadline:
            raise BodyAbort(stage + ': clearance wait timed out')
        time.sleep(.05)


def prepare_body(recovering=False):
    # Wait again in the worker: clearance may change after the GUI authorizes it.
    wait_stationary_clearance('Before head reset', recovering)
    my_dog.body_stop()
    # Cancellable neutral head command during preparation.
    global current_yaw, current_pitch
    my_dog.head_stop()
    my_dog.head_move([[0, 0, 0]], immediately=True, speed=HEAD_SPEED)
    deadline = time.monotonic() + 5
    while not my_dog.is_head_done():
        body_key()
        if time.monotonic() >= deadline:
            raise BodyAbort("Head reset timed out")
        time.sleep(.02)
    current_yaw = current_pitch = 0.0
    body_key()
    # The head reset can change the echo direction. Revalidate while stationary.
    wait_stationary_clearance('After head reset', recovering)
    body_key()
    check_body_clearance()
    my_dog.do_action('stand', step_count=10, speed=50, pitch_comp=0)
    deadline = time.monotonic() + 10
    try:
        while not my_dog.is_legs_done():
            body_key()
            try:
                check_body_clearance()
            except ClearanceHold as exc:
                # An actual incomplete gait is not safe to restart blindly.
                if not my_dog.is_legs_done():
                    raise BodyAbort('Standing interrupted: ' + str(exc) + '; inspect stance and press B') from exc
                break
            if time.monotonic() >= deadline:
                raise BodyAbort("Standing timed out")
            time.sleep(.02)
        # Allow posture to settle before bias measurement.
        end = time.monotonic() + .5
        while time.monotonic() < end:
            body_key()
            clearance.poll()
            time.sleep(.02)
        samples = []
        for _ in range(100):
            body_key()
            clearance.poll()
            samples.append(gyro_rate())
            time.sleep(.02)
        if clearance.fault and not SUPERVISED_TURNS:
            raise BodyAbort("Sensor fault during calibration")
        wait_stationary_clearance('After calibration', recovering)
        bias = sum(samples) / len(samples)
        if max(samples) - min(samples) > 10:
            raise BodyAbort("IMU unstable during calibration")
        print(f"Body ready; gyro bias {bias:.2f} deg/s")
        return bias
    finally:
        my_dog.body_stop()


def turn_body_cycle(direction, bias, camera):
    # One complete V7 gait cycle, not an exact 15-degree turn.
    # Stop on invalid range, operator input, camera failure, or timeout.
    if direction not in (-1, 1):
        raise BodyAbort("Invalid turn direction")
    body_key()
    check_body_clearance()
    if not my_dog.is_legs_done() or not my_dog.is_head_done():
        raise BodyAbort("Servos still moving")
    rotation = 0.0
    previous_rate = (gyro_rate() - bias) * GYRO_SIGN
    if not math.isfinite(previous_rate) or abs(previous_rate) > 300:
        raise BodyAbort("Turn: invalid gyro rate")
    start = previous = time.monotonic()
    action = 'turn_right' if direction > 0 else 'turn_left'
    try:
        body_key()
        my_dog.do_action(action, step_count=1, speed=BODY_TURN_SPEED, pitch_comp=0)
        settled_at = None
        while True:
            body_key()
            try:
                check_body_clearance()
            except ClearanceHold as exc:
                if clearance.status == 'INVALID - HOLD':
                    raise InterruptedRange(rotation, bool(my_dog.is_legs_done())) from exc
                raise BodyAbort('Turn interrupted: ' + str(exc) + '; inspect stance before rearming') from exc
            item, failed = camera.get()
            now = time.monotonic()
            if failed or item is None or now - item[1] > .8:
                raise BodyAbort("Camera unavailable during turn")
            if now - start > BODY_TURN_TIMEOUT:
                raise BodyAbort("Turn timed out")
            rate = (gyro_rate() - bias) * GYRO_SIGN
            dt = now - previous
            if not math.isfinite(rate) or abs(rate) > 300:
                raise BodyAbort("Turn: invalid gyro rate")
            if not 0 <= dt <= .30:
                raise BodyAbort("Turn: gyro sample gap; inspect and rearm")
            rotation += .5 * (previous_rate + rate) * dt
            previous, previous_rate = now, rate
            # Abnormal rotation guard; a mid-gait stop may affect balance.
            if abs(rotation) > 50 or rotation * direction < -5:
                raise BodyAbort(f"Unexpected rotation: {rotation:.1f} deg")
            if my_dog.is_legs_done():
                if settled_at is None:
                    settled_at = now
                if now - settled_at >= .3:
                    break
            time.sleep(.01)
    finally:
        my_dog.body_stop()
    if rotation * direction < 2:
        raise BodyAbort(f"Insufficient or reversed rotation: {rotation:.1f} deg")
    print(f"Body turn measured: {rotation:+.1f} deg")
    return rotation


def recover_interrupted_turn(camera):
    """Supervised recovery. No turning here; stop, verify range, then stand.

    IMU stillness/servo completion are not proof of physical footing.
    Any failure in recovery requires operator inspection and rearming.
    """
    my_dog.body_stop()
    deadline = time.monotonic() + 5.0
    while True:
        body_key()
        item, failed = camera.get()
        now = time.monotonic()
        if failed or item is None or now - item[1] > .8:
            raise BodyAbort('Recovery: camera unavailable')
        clear = clearance.poll()
        if clearance.fault or clearance.status == 'OBSTACLE - HOLD':
            raise BodyAbort('Recovery: ' + clearance.status)
        if now >= deadline:
            raise BodyAbort('Recovery: clearance timeout')
        if clear:
            break
        time.sleep(.05)
    # Require stationary gyro readings before requesting a new stand.
    samples = []
    for _ in range(20):
        body_key()
        check_body_clearance()
        samples.append(gyro_rate())
        time.sleep(.02)
    if max(samples) - min(samples) > 10 or abs(sum(samples)/len(samples)) > 10:
        raise BodyAbort('Recovery: robot not stationary; inspect stance')
    print('Recovery: clearance verified; attempting supervised stand and calibration.', flush=True)
    return prepare_body(recovering=True)


def approach_alignment(yaw, pitch, raw_error):
    """Plan only after fresh pose confirmation; neutral head before ranging."""
    if abs(yaw) > 1 or abs(pitch) > 1:
        return 'center', 0
    if abs(raw_error) > APPROACH_ALIGN_ERROR:
        return 'turn', 1 if raw_error > 0 else -1
    return 'range', 0


def forward_cycle(camera):
    """One supervised forward gait; never bypass range or target checks."""
    def guard():
        body_key()
        now = time.monotonic()
        item, failed = camera.get()
        if failed or item is None or now - item[1] > .8:
            raise BodyAbort('Forward: camera unavailable')
        if not forward_target_ok or now - forward_seen > .5:
            raise BodyAbort('Forward: target lost or misaligned')
        try:
            target_depth_gate.check(APPROACH_STOP_CM)
        except ValueError as exc:
            raise BodyAbort(str(exc)) from exc
        if not approach_clearance.poll():
            raise BodyAbort('Forward: ' + approach_clearance.status)
    body_key()
    if not my_dog.is_legs_done() or not my_dog.is_head_done():
        raise BodyAbort('Forward: servos busy')
    if abs(current_yaw) > 1 or abs(current_pitch) > 1:
        raise BodyAbort('Forward: head not neutral')
    try:
        guard()
    except BodyAbort as exc:
        if body_cancel.is_set():
            raise
        raise ClearanceHold(str(exc)) from exc
    start = time.monotonic()
    try:
        print('FORWARD GAIT START - SPACE STOPS', flush=True)
        my_dog.do_action('forward', step_count=1, speed=BODY_WALK_SPEED, pitch_comp=0)
        while True:
            guard()
            if my_dog.is_legs_done():
                break
            if time.monotonic() - start > BODY_TURN_TIMEOUT:
                raise BodyAbort('Forward: gait timeout')
            time.sleep(.02)
    finally:
        my_dog.body_stop()
    return None


def demo_forward(camera):
    """Operator-aligned straight approach; no pose-ID gate after launch.

    Range is not identity. Never follow a moving person around corners.
    An invalid echo during a gait stops immediately; no blind restart.
    """
    global current_yaw, current_pitch
    if USE_REALSENSE:
        raise BodyAbort("RealSense requires pose-verified approach; legacy demo is disabled")
    deadline = time.monotonic() + DEMO_MAX_SECONDS
    def check():
        body_key()
        now = time.monotonic()
        if now >= deadline:
            raise BodyAbort('Demo approach time limit; inspect and rearm')
        item, failed = camera.get()
        if failed or item is None or now - item[1] > .8:
            raise BodyAbort('Demo approach: camera unavailable')
        return now
    def distance():
        try:
            d = float(my_dog.read_distance())
        except Exception:
            d = float('nan')
        return d if math.isfinite(d) and 2 <= d <= 400 else None
    near_since = None
    confirmed_near = float('inf')
    def observe(d):
        nonlocal near_since, confirmed_near
        if d is None:
            near_since = None
            return False
        print(f'DEMO RANGE: {d:.1f} cm', flush=True)
        if d <= APPROACH_STOP_CM:
            return True
        now = time.monotonic()
        # A single above-stop echo is not evidence of sustained proximity.
        # Keep the hard stop immediate, and retain the rebound guard once
        # near readings have persisted for at least two spaced polls.
        if confirmed_near <= APPROACH_STOP_CM + 30 and d > confirmed_near + 30:
            raise BodyAbort('Demo approach: uncertain confirmed near-object range; inspect and rearm')
        if d <= APPROACH_STOP_CM + 30:
            if near_since is None:
                near_since = now
            elif now - near_since >= CLEARANCE_POLL_INTERVAL:
                confirmed_near = min(confirmed_near, d)
        else:
            if near_since is not None and not math.isfinite(confirmed_near):
                print('DEMO: isolated above-stop near echo; monitoring range', flush=True)
            near_since = None
        return False
    try:
        check()
        my_dog.body_stop()
        my_dog.head_stop()
        my_dog.head_move([[0, 0, 0]], immediately=True, speed=HEAD_SPEED)
        while not my_dog.is_head_done():
            check()
            time.sleep(.02)
        current_yaw = current_pitch = 0.0
        time.sleep(.2)
        for cycle in range(DEMO_MAX_CYCLES):
            # Revalidate at rest. No movement during missing echoes.
            count = 0
            wait_until = time.monotonic() + 4.0
            while count < CLEARANCE_CONFIRMATIONS:
                now = check()
                d = distance()
                if observe(d):
                    print('DEMO: STOPPING DISTANCE REACHED', flush=True)
                    return 'Stopping distance reached'
                count = count + 1 if d is not None and d >= APPROACH_STOP_CM + 15 else 0
                if now >= wait_until:
                    raise BodyAbort('Demo approach: stationary clearance unavailable; inspect and rearm')
                if count < CLEARANCE_CONFIRMATIONS:
                    time.sleep(CLEARANCE_POLL_INTERVAL)
            check()
            if not my_dog.is_legs_done() or not my_dog.is_head_done():
                raise BodyAbort('Demo approach: servos busy')
            # Take a final range reading before issuing motion.
            d = distance()
            if observe(d):
                return 'Stopping distance reached'
            if d is None or d < APPROACH_STOP_CM + 15:
                raise BodyAbort('Demo approach: clearance changed before gait')
            print(f'FORWARD GAIT START {cycle + 1}/{DEMO_MAX_CYCLES} - SPACE STOPS', flush=True)
            my_dog.do_action('forward', step_count=1, speed=BODY_WALK_SPEED, pitch_comp=0)
            gait_start = time.monotonic()
            while True:
                now = check()
                d = distance()
                if observe(d):
                    print('DEMO: STOPPING DISTANCE REACHED', flush=True)
                    return 'Stopping distance reached'
                if d is None:
                    raise BodyAbort('Demo approach: invalid range during gait; inspect stance and rearm')
                if my_dog.is_legs_done():
                    break
                if now - gait_start > BODY_TURN_TIMEOUT:
                    raise BodyAbort('Demo approach: gait timeout')
                time.sleep(.05)
            print('Forward cycle completed; checking distance again.', flush=True)
            time.sleep(.15)
        raise BodyAbort('Demo approach cycle limit; inspect and rearm')
    finally:
        my_dog.body_stop()


class TurnReacquisition:
    """Three fresh, unambiguous strong pose frames before authorizing a new ID."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.candidate = None
        self.count = 0

    def observe(self, people, target, locked_id):
        if (len(people) != 1 or target is None or not target['body_ok']
                or target['id'] is None or target['id'] == locked_id):
            self.reset()
            return None
        candidate = target['id']
        if candidate != self.candidate:
            self.candidate = candidate
            self.count = 0
        self.count += 1
        if self.count >= HUMAN_CONFIRMATIONS:
            self.reset()
            return candidate
        return None


def approach_target_policy(enabled, confirmed, locked, people, target, replacement, now, deadline, allow_replacement):
    """Stationary only. Return (intent, confirmation, deadline, status).
    A missing pose never grants movement; caller still needs fresh pose votes.
    """
    if not enabled:
        return enabled, confirmed, deadline, ''
    if len(people) > 1 or now > deadline:
        return False, None, deadline, 'APPROACH: RECONFIRM C THEN G'
    if target is not None and target['body_ok'] and target['id'] is not None:
        if target['id'] == confirmed == locked:
            return True, confirmed, now + APPROACH_LOSS_TIMEOUT, ''
        if replacement is not None and replacement != confirmed:
            if allow_replacement and len(people) == 1 and target['id'] == replacement:
                return True, replacement, now + APPROACH_LOSS_TIMEOUT, 'APPROACH: SINGLE-PERSON ID REVALIDATED'
            return False, None, deadline, 'APPROACH: NEW ID - CONFIRM C THEN G'
    return True, confirmed, deadline, 'APPROACH: HOLD - REACQUIRING'


def configure():
    global USE_REALSENSE
    global HEAD_SPEED, KP_YAW, KP_PITCH, MAX_YAW_STEP, MAX_PITCH_STEP
    global SERVO_UPDATE_INTERVAL, SMOOTHING_FACTOR, SETTLE_AFTER_MOVE
    global MODEL_NAME, IMAGE_SIZE, TRACKER, SKIP_BUSY_INFERENCE, ENABLE_HEAD_MOVEMENT, CAMERA_HFOV, AUTO_RECOVER_TURNS
    global SUPERVISED_TURNS, AUTO_REACQUIRE_TURNS, AUTO_REACQUIRE_APPROACH, APPROACH_STOP_CM, APPROACH_RESUME_CM, approach_clearance, DEMO_APPROACH
    parser = argparse.ArgumentParser(description="PiDog supervised body alignment")
    parser.add_argument("--fast", action="store_true", help="Experimental faster servo profile")
    parser.add_argument("--model", default=MODEL_NAME, help="Pose model path, including exported NCNN model")
    parser.add_argument("--imgsz", type=int, default=IMAGE_SIZE, choices=[256, 320, 416])
    parser.add_argument("--tracker", default=TRACKER, choices=["bytetrack.yaml", "botsort.yaml"])
    parser.add_argument("--infer-while-moving", action="store_true", help="Keep inference active during servo settling for comparison")
    parser.add_argument("--preview", action="store_true", help="Disable robot initialization and servo commands")
    parser.add_argument("--hfov", type=float, default=0.0, help="Measured horizontal camera FOV in degrees; 0 uses yaw-only turn trigger")
    parser.add_argument("--recover-turns", action="store_true", help="Supervised only: one automatic stand recovery per turning burst after transient invalid range")
    parser.add_argument('--supervised-turns', action='store_true', help='Operator must verify all-around clearance: bypass ultrasonic gate for standing/rotation only')
    parser.add_argument('--auto-reacquire-turns', action='store_true', help='Supervised single-person testing: automatically accept one strongly validated person after three fresh frames; forward disabled until C confirms current ID')
    parser.add_argument('--auto-reacquire-approach', action='store_true', help='Supervised single-person room only: retain approach across brief ID changes after fresh strong pose confirmation; not owner recognition')
    parser.add_argument('--demo-approach', action='store_true', help='Supervised straight recall: visually align body before G; range-only walking after launch')
    parser.add_argument('--stop-cm', type=float, default=45.0, help='Forward stop threshold (minimum 30 cm); actual stopping distance is not guaranteed')
    parser.add_argument("--realsense", action="store_true", help="Use aligned RealSense color/depth")
    args = parser.parse_args()
    USE_REALSENSE = args.realsense
    target_depth_gate.enabled = USE_REALSENSE
    if not math.isfinite(args.stop_cm) or not 30 <= args.stop_cm <= 150:
        parser.error('--stop-cm must be 30 to 150')
    SUPERVISED_TURNS = args.supervised_turns
    DEMO_APPROACH = args.demo_approach
    if USE_REALSENSE and DEMO_APPROACH:
        parser.error("--realsense requires pose-verified approach; omit --demo-approach")
    if DEMO_APPROACH and (not SUPERVISED_TURNS or not args.auto_reacquire_turns):
        parser.error("--demo-approach requires --supervised-turns and --auto-reacquire-turns")
    if DEMO_APPROACH:
        print("DEMO MODE: visually align robot body and clear straight path before G. Remain stationary; range is not person recognition.", flush=True)
    AUTO_REACQUIRE_TURNS = args.auto_reacquire_turns
    AUTO_REACQUIRE_APPROACH = args.auto_reacquire_approach
    if AUTO_REACQUIRE_APPROACH and not AUTO_REACQUIRE_TURNS:
        parser.error("--auto-reacquire-approach requires --auto-reacquire-turns")
    if AUTO_REACQUIRE_APPROACH:
        print("WARNING: approach may reacquire a different person after an ID change. Supervised single-person area only.", flush=True)
    if AUTO_REACQUIRE_TURNS and not SUPERVISED_TURNS:
        parser.error("--auto-reacquire-turns requires --supervised-turns")
    if AUTO_REACQUIRE_TURNS:
        print("WARNING: single-person reacquisition is not owner recognition; keep other people and confusing objects out of test area.", flush=True)
    APPROACH_STOP_CM = args.stop_cm
    APPROACH_RESUME_CM = args.stop_cm + 15
    approach_clearance = ClearanceMonitor(APPROACH_STOP_CM, APPROACH_RESUME_CM)
    if SUPERVISED_TURNS:
        print('WARNING: supervised turns/standing have NO ultrasonic protection. Verify all sides; SPACE stops.', flush=True)
    AUTO_RECOVER_TURNS = args.recover_turns
    if not 0 <= args.hfov <= 120:
        parser.error("--hfov must be between 0 and 120")
    CAMERA_HFOV = args.hfov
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
    global forward_seen, forward_target_ok
    global tracking_enabled
    global CENTER_OFFSET_X
    global CENTER_OFFSET_Y
    global YAW_SIGN
    global PITCH_SIGN
    global SEARCH_ENABLED
    configure()
    print("================================")
    print("    PIDOG BODY ALIGNMENT V6 - refined demo range")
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
    body_enabled = False
    follow_enabled = False
    approach_deadline = 0.0
    approach_turn = False
    arm_pending = False
    arm_deadline = 0.0
    body_bias = None
    body_cycles = 0
    body_since = None
    body_direction = 0
    body_last_turn = 0.0
    locked_body_id = None
    manually_confirmed_id = None
    reacquire = TurnReacquisition()
    body_verified_frames = 0
    body_stop_reason = "Not armed"
    last_body_status = None
    worker = BodyWorker()
    aligned_since = None
    recovery_used = False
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
        print("B - Arm/disarm body turning (stands and calibrates IMU)")
        print("C - Confirm a target ID (only after visually checking target; required for forward in auto-reacquire mode)")
        print("SPACE - Pause/disarm motion; Q - Quit")
        print("Body turning starts OFF; G toggles supervised forward approach after B. SPACE stops.")
        print("Lower-body-only initial targets require C before turning; pair-only poses are head-only.")
        if DEMO_APPROACH:
            print("DEMO G: after B and C, visually verify straight body heading and clear path; press G once. SPACE stops.")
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
            completed = worker.collect()
            if completed is not None:
                kind, value, exc = completed
                cancelled = body_cancel.is_set()
                if cancelled:
                    body_enabled = False
                    body_stop_reason = "Operator stop"
                elif exc is not None:
                    print(f"Body {kind} failed: {exc}", flush=True)
                    if kind == "demo":
                        tracking_enabled = False
                    if kind == "turn" and isinstance(exc, InterruptedRange):
                        body_cycles += 1  # interrupted attempts also consume burst budget
                        if exc.gait_done and exc.rotation * body_direction >= 2 and not clearance.fault:
                            # Gait already completed: don't command a new stand.
                            move_head(current_yaw - YAW_SIGN * exc.rotation, current_pitch)
                            print('Turn ended with invalid range; holding until clearance returns.', flush=True)
                        elif (AUTO_RECOVER_TURNS and not recovery_used and not clearance.fault
                              and abs(exc.rotation) <= 50 and exc.rotation * body_direction >= -5):
                            recovery_used = True
                            print('Transient range interruption; stopped. Starting bounded recovery.', flush=True)
                            worker.start('recover', recover_interrupted_turn, camera)
                        else:
                            body_enabled = False
                            body_stop_reason = 'Interrupted gait; inspect stance and press B'
                    elif kind == "forward" and isinstance(exc, ClearanceHold):
                        # Guard rejected the start before any gait was queued.
                        approach_clearance.reset()
                        print('Approach start held; rechecking fresh target and clearance.', flush=True)
                    elif kind == "turn" and isinstance(exc, ClearanceHold):
                        # No gait started: retain arm state and retry clearance.
                        pass
                    else:
                        body_enabled = False
                        body_stop_reason = str(exc)
                elif kind == "prepare":
                    body_bias = value
                    body_cycles = 0
                    recovery_used = False
                    body_enabled = True
                    tracking_enabled = True
                    body_stop_reason = ""
                    print("Body armed; tracking enabled.", flush=True)
                elif kind == "recover":
                    body_bias = value
                    # Keep original target lock and burst budget. Fresh pose required.
                    print('Recovery stand complete; waiting for original target and clearance.', flush=True)
                elif kind == "demo":
                    body_enabled = False
                    follow_enabled = False
                    body_stop_reason = str(value)
                    tracking_enabled = False
                    print(f'DEMO COMPLETE: {value}; inspect stance before pressing B.', flush=True)
                elif kind == "forward":
                    approach_clearance.reset()
                    print("Forward cycle completed; rechecking target and clearance.", flush=True)
                elif kind == "turn":
                    body_cycles += 1
                    if approach_turn and follow_enabled:
                        # Head was neutral at the start; keep it neutral so the
                        # new body heading is evaluated in a fresh frame.
                        approach_clearance.reset()
                        approach_deadline = time.monotonic() + APPROACH_LOSS_TIMEOUT
                    else:
                        move_head(current_yaw - YAW_SIGN * value, current_pitch)
                    approach_turn = False
                    print(f"Body turn completed: {value:+.1f} deg", flush=True)
                if cancelled or (exc is not None and not (kind == 'forward' and isinstance(exc, ClearanceHold))):
                    follow_enabled = False
                body_last_turn = time.monotonic()
                body_since = None
                aligned_since = None
                body_verified_frames = 0
                reacquire.reset()
                waiting_for_servo = True
                smoothed_position = None
                previous_source = None
                confirmation_count = 0
                reset_feedback()
                search_armed = False
                fresh_after = time.monotonic() + SETTLE_AFTER_MOVE
            busy = worker.busy
            # Check servo completion BEFORE expensive inference, so the next
            # eligible image is captured after movement and settling.
            now = time.monotonic()
            if not busy and waiting_for_servo and (not ENABLE_HEAD_MOVEMENT or my_dog.is_head_done()):
                waiting_for_servo = False
                fresh_after = now + SETTLE_AFTER_MOVE
            eligible = (not busy and not waiting_for_servo and captured >= fresh_after
                        and now - captured <= MAX_FRAME_AGE)
            inferred = (busy or eligible or not SKIP_BUSY_INFERENCE) and not (busy and worker.kind == "demo")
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
            if busy and worker.kind == 'forward':
                matching = [p for p in valid_people if p['id'] == locked_body_id and p['body_ok']]
                forward_target_ok = (len(valid_people) == 1 and len(matching) == 1
                    and (not AUTO_REACQUIRE_TURNS or len(people) == 1)
                    and frame_age <= MAX_FRAME_AGE
                    and abs((float(matching[0]['position'][0]) - center_x) / (width/2)) <= .25)
                if forward_target_ok:
                    forward_seen = captured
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
                        len(valid_people) == 1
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
            # Unverified objects do not compete with a single validated target.
            # Multiple validated people are ambiguous and block movement.
            if len(valid_people) != 1 or not fresh:
                target = None
            # Keep turns armed across ID churn. The opt-in single-person mode
            # permits a new strong pose after three fresh, unambiguous frames.
            # A changed ID never inherits forward-walking permission.
            if fresh:
                if AUTO_REACQUIRE_TURNS and body_enabled and tracking_enabled:
                    if (target is None or target['id'] != locked_body_id
                            or len(people) != 1 or not target['body_ok']):
                        forward_target_ok = False
                        approach_clearance.reset()
                    new_id = reacquire.observe(people, target, locked_body_id)
                    was_following = follow_enabled
                    follow_enabled, manually_confirmed_id, approach_deadline, approach_note = approach_target_policy(
                        follow_enabled, manually_confirmed_id, locked_body_id, people, target,
                        new_id, now, approach_deadline, AUTO_REACQUIRE_APPROACH)
                    if was_following and (not follow_enabled or 'REVALIDATED' in approach_note):
                        print(approach_note, flush=True)
                    if new_id is not None:
                        if manually_confirmed_id != new_id:
                            manually_confirmed_id = None
                        print(f'AUTO TURN TARGET: {locked_body_id} -> {new_id}; approach retained: {follow_enabled}', flush=True)
                        locked_body_id = new_id
                        body_verified_frames = HUMAN_CONFIRMATIONS - 1
                        body_since = None
                else:
                    reacquire.reset()
                if (target is None or not target['body_ok'] or target['id'] is None
                        or (AUTO_REACQUIRE_TURNS and len(people) != 1)):
                    body_verified_frames = 0
                    body_since = None
                elif body_enabled and tracking_enabled:
                    if (not AUTO_REACQUIRE_TURNS and locked_body_id is None
                            and target['source'] not in LOWER_SOURCES):
                        locked_body_id = target['id']
                    if target['id'] == locked_body_id:
                        body_verified_frames = min(HUMAN_CONFIRMATIONS, body_verified_frames + 1)
                    else:
                        body_verified_frames = 0
                        body_since = None
                else:
                    body_verified_frames = 0
            if ENABLE_HEAD_MOVEMENT and not busy:
                if SUPERVISED_TURNS and clearance.fault:
                    clearance.reset()
                clearance.poll()
                if body_enabled and clearance.fault and not SUPERVISED_TURNS:
                    body_enabled = False
                    body_stop_reason = 'No valid ultrasonic reading for 10 seconds'
                    my_dog.body_stop()
                if arm_pending:
                    if (clearance.fault and not SUPERVISED_TURNS) or now >= arm_deadline:
                        arm_pending = False
                        body_stop_reason = 'Arming timeout: ' + clearance.status
                    elif turn_clear() and my_dog.is_head_done() and my_dog.is_legs_done():
                        arm_pending = False
                        print('Supervised standing/calibrating (range gate bypassed).' if SUPERVISED_TURNS else 'Clearance verified; standing and calibrating.', flush=True)
                        worker.start('prepare', prepare_body)
                        busy = True
                        fresh = False
                        target = None
            body_status = "DISARMED" if not body_enabled else "ARMED - WAITING"
            if body_enabled:
                if not tracking_enabled:
                    body_status = "PAUSED - press T"
                elif not turn_clear():
                    body_status = clearance.status
                elif not fresh:
                    body_status = "WAIT FRESH FRAME"
                elif len(valid_people) > 1 or (AUTO_REACQUIRE_TURNS and len(people) > 1):
                    body_status = "HOLD: multiple detections"
                elif target is None:
                    body_status = "HOLD: target missing"
                elif target["id"] is None or not target["body_ok"]:
                    body_status = "HOLD: pose not verified"
                elif target["id"] != locked_body_id:
                    body_status = (f"REACQUIRE TURN {reacquire.count}/{HUMAN_CONFIRMATIONS}"
                                   if AUTO_REACQUIRE_TURNS else "NEW ID - confirm C")
                elif body_verified_frames < HUMAN_CONFIRMATIONS:
                    body_status = "CONFIRMING POSE"
                elif abs(current_yaw) < BODY_TRIGGER and not CAMERA_HFOV:
                    body_status = f"HEAD ONLY: yaw < {BODY_TRIGGER:g}"
                else:
                    body_status = "CHECK TURN CONDITIONS"
            if len(valid_people) > 1:
                search_armed = False
            # ==================================
            # INITIALIZE FRAME VALUES
            # ==================================
            error_x = 0.0
            error_y = 0.0
            tolerance = MAX_TOLERANCE
            source = "NONE"
            bearing = current_yaw * YAW_SIGN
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
                    if smoothed_position is not None:
                        # Horizontal position should not jump with landmark height.
                        smoothed_position[1] = float(raw_position[1])
                    else:
                        confirmation_count = 0
                    previous_source = source
                    pitch_control.reset()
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
                torso_mode = source in ("SHOULDERS", "HIPS") + LOWER_SOURCES
                if torso_mode:
                    # Center partial body landmarks lower in the image, with a
                    # wider deadband and reduced pitch gain; avoid looking at floor.
                    partial_center = height * (.65 if source == "ANKLES" else .57 if source in ("KNEES", "SHIN") else .48)
                    error_y = (smoothed_position[1] - partial_center) / (height / 2)
                if CAMERA_HFOV:
                    # Pixel angles relative to the calibrated center, not image center.
                    focal = (width / 2) / math.tan(math.radians(CAMERA_HFOV / 2))
                    bearing += math.degrees(math.atan((smoothed_position[0]-width/2)/focal)
                                            - math.atan((center_x-width/2)/focal))
                turn_needed = (abs(bearing) >= BODY_TRIGGER and abs(current_yaw) >= BODY_RELEASE
                               and bearing * current_yaw * YAW_SIGN > 0)
                # Approach has its own alignment phase; never wait in the
                # gap between BODY_RELEASE and BODY_TRIGGER. Use raw fresh
                # pixels once the head is neutral, not stale smoothed pixels.
                approach_active = (follow_enabled and body_enabled and tracking_enabled
                                   and fresh and len(people) == 1
                                   and target['id'] is not None
                                   and target['id'] == locked_body_id
                                   and target['body_ok']
                                   and (not AUTO_REACQUIRE_TURNS or manually_confirmed_id == locked_body_id)
                                   and body_verified_frames >= HUMAN_CONFIRMATIONS)
                approach_phase, approach_direction = 'off', 0
                if approach_active:
                    raw_x = (float(raw_position[0]) - center_x) / (width / 2)
                    approach_phase, approach_direction = approach_alignment(current_yaw, current_pitch, raw_x)
                    turn_needed = approach_phase == 'turn'

                search_direction = (1 if error_x > 0 else -1) if abs(error_x) >= SEARCH_EDGE_ERROR else 0
                deadband_x = 2 * tolerance
                deadband_y = max(2 * VERTICAL_TOLERANCE, .24) if torso_mode else 2 * VERTICAL_TOLERANCE
                # Reset the three-cycle burst only after verified stable alignment.
                if (body_enabled and target["id"] == locked_body_id
                        and body_verified_frames >= HUMAN_CONFIRMATIONS
                        and abs(current_yaw) <= BODY_RELEASE and abs(error_x) <= deadband_x):
                    if aligned_since is None:
                        aligned_since = now
                    elif now - aligned_since >= 1.0:
                        body_cycles = 0
                        recovery_used = False
                else:
                    aligned_since = None
                # Body alignment: only from a fresh, single, confirmed target.
                # Camera right is positive body rotation; servo yaw sign is inverted.
                body_candidate = (body_enabled and tracking_enabled and turn_clear()
                                  and (AUTO_REACQUIRE_TURNS or confirmation_count >= REQUIRED_CONFIRMATIONS)
                                  and (not AUTO_REACQUIRE_TURNS or len(people) == 1)
                                  and body_verified_frames >= HUMAN_CONFIRMATIONS
                                  and target["body_ok"] and target["id"] is not None
                                  and target["id"] == locked_body_id
                                  and turn_needed
                                  and (not follow_enabled or approach_active)
                                  and (approach_active or error_x * current_yaw * YAW_SIGN >= -.08))
                direction = approach_direction if approach_active else (1 if current_yaw * YAW_SIGN > 0 else -1)
                if body_candidate:
                    if body_since is None or direction != body_direction:
                        body_since = now
                        body_direction = direction
                elif abs(current_yaw) <= BODY_RELEASE or not body_candidate:
                    body_since = None
                # A bounded burst is followed by a stationary rest, not permanent
                # disarm. Re-enter only on a fresh, verified target and clearance.
                if (body_candidate and body_cycles >= BODY_MAX_CYCLES
                        and now - body_last_turn >= BODY_BURST_REST
                        and ENABLE_HEAD_MOVEMENT and my_dog.is_legs_done()
                        and my_dog.is_head_done()):
                    body_cycles = 0
                    body_since = now
                    # Do not reset recovery_used here: at most one interrupted-gait
                    # recovery until stable alignment or explicit rearming.
                    print('Turn burst rest complete; rechecking alignment.', flush=True)
                body_ready = (body_candidate and body_since is not None
                              and now - body_since >= BODY_DWELL
                              and now - body_last_turn >= BODY_COOLDOWN
                              and body_cycles < BODY_MAX_CYCLES)
                if body_candidate and body_cycles >= BODY_MAX_CYCLES:
                    body_status = "BURST REST - recheck target"
                elif body_candidate and not body_ready:
                    body_status = "WAIT DWELL / COOLDOWN"
                elif body_enabled and body_verified_frames >= HUMAN_CONFIRMATIONS and turn_needed and not body_candidate:
                    body_status = "HOLD: alignment/pose gate"
                if body_ready and ENABLE_HEAD_MOVEMENT and (not my_dog.is_head_done() or not my_dog.is_legs_done()):
                    body_ready = False
                    body_status = "WAIT SERVOS"
                if body_enabled and not turn_clear():
                    body_status = clearance.status
                if body_ready and time.monotonic() - captured > MAX_FRAME_AGE:
                    body_ready = False
                    body_status = "WAIT FRESH FRAME"
                if body_ready:
                    approach_clearance.reset()
                    body_status = "TURNING"
                    action = "BODY TURN - SPACE TO STOP"
                    print(action, flush=True)
                    approach_turn = approach_active
                    worker.start("turn", turn_body_cycle, direction, body_bias, camera)
                    busy = True
                    body_since = None
                    aligned_since = None
                    body_verified_frames = 0
                # ==============================
                # AUTOMATIC HEAD MOVEMENT
                # ==============================
                elif approach_active:
                    if approach_phase == 'center':
                        approach_clearance.reset()
                        if move_head(0, 0):
                            waiting_for_servo = True
                            smoothed_position = None
                            reset_feedback()
                        action = 'APPROACH: CENTER HEAD'
                        body_status = action
                    elif approach_phase == 'turn':
                        # Keep the head neutral while waiting for a body turn.
                        approach_clearance.reset()
                        action = 'APPROACH: ALIGN BODY - ' + body_status
                        body_status = action
                    else:
                        # Neutral head, fresh confirmed person and forward-facing
                        # range are required before each bounded walking cycle.
                        approach_clearance.poll()
                        action = 'APPROACH: ' + approach_clearance.status
                        body_status = action
                        if (approach_clearance.clear and not approach_clearance.fault
                                and now - body_last_turn >= BODY_COOLDOWN
                                and my_dog.is_head_done() and my_dog.is_legs_done()
                                and time.monotonic() - captured <= MAX_FRAME_AGE):
                            forward_seen = captured
                            forward_target_ok = True
                            worker.start('forward', forward_cycle, camera)
                            busy = True
                            body_verified_frames = 0
                            action = 'FORWARD - SPACE STOPS'
                elif follow_enabled and body_enabled and tracking_enabled:
                    # Do not chase with the head while waiting for fresh pose
                    # confirmations in approach mode.
                    action = 'APPROACH: WAIT VERIFIED POSE'
                    body_status = action
                elif (AUTO_REACQUIRE_TURNS and body_enabled and tracking_enabled
                      and (reacquire.count > 0 or body_candidate)):
                    action = "HOLD HEAD - VERIFY TURN"
                elif not tracking_enabled:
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
                        error_y * PARTIAL_PITCH_SCALE if torso_mode else error_y,
                        deadband_x,
                        deadband_y * PARTIAL_PITCH_SCALE if torso_mode else deadband_y
                    )
                    last_servo_update = now
                    if action == "TRACKING FACE":
                        waiting_for_servo = True
                        smoothed_position = None
                        if torso_mode:
                            action = f"TRACKING {source} - LIMITED PITCH"
            # ==================================
            # HANDLE TEMPORARY TARGET LOSS
            # ==================================
            else:
                if fresh:
                    aligned_since = None
                    body_since = None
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
                elif len(valid_people) > 1:
                    search_armed = False
                    action = "MULTIPLE PEOPLE - HOLD"
                elif people:
                    action = "UNVERIFIED / REACQUIRING - HOLD"
                else:
                    action = "NO PERSON - HOLD HEAD"
                    # Only search briefly in the last observed edge direction.
                    # No blind sweeping or leg commands.
                    if (not busy and not body_enabled and not arm_pending and SEARCH_ENABLED and search_armed and search_direction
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
            if follow_enabled and not busy and not target and fresh:
                body_status = 'APPROACH: HOLD - REACQUIRING'
                action = body_status
            if not busy and (not follow_enabled or (fresh and (target is None or not target['body_ok'] or not action.startswith('APPROACH:') or action == 'APPROACH: WAIT VERIFIED POSE'))):
                approach_clearance.reset()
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
                    color = (0, 165, 255) if person["position"] is not None else (0, 0, 255)
                    label = f"{person['source']} {person['id']} {person['confidence']:.2f}"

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
            if worker.busy:
                body_status = {"prepare": "ARMING", "recover": "RECOVERING STANCE", "turn": "TURNING", "forward": "FORWARD", "demo": "DEMO WALKING"}[worker.kind]
                if worker.kind == 'prepare':
                    body_status += ' | ' + clearance.status
                action = body_status + " - SPACE STOPS"
            elif arm_pending:
                body_status = 'ARMING: SUPERVISED' if SUPERVISED_TURNS else 'ARMING: ' + clearance.status
                if turn_clear():
                    body_status = 'ARMING: WAIT SERVOS'
            elif not body_enabled:
                body_status = "OFF: " + body_stop_reason
            if action.startswith('YAW LIMIT'):
                action = 'YAW LIMIT - ' + ('BODY HOLD' if body_enabled or arm_pending else 'BODY OFF')
            if body_status != last_body_status:
                print(f"BODY STATUS: {body_status}", flush=True)
                last_body_status = body_status
            display_lines = [
                f"Vision FPS: {inference_count / max(elapsed, .001):.1f}",
                f"Inference: {1000 * inference_seconds / max(inference_count, 1):.0f} ms",
                f"People: {len(people)}",
                f"Target ID: {target_id}",
                f"Source: {source} | Dir: {bearing:+.0f}",
                f"Tracking: {tracking_enabled}",
                f"Yaw: {current_yaw:.1f}",
                f"Pitch: {current_pitch:.1f}",
                f"X error: {error_x:.2f}",
                f"Y error: {error_y:.2f}",
                f"Offset X: {CENTER_OFFSET_X:.2f}",
                f"Offset Y: {CENTER_OFFSET_Y:.2f}",
                f"Tolerance: {tolerance * 100:.1f}%",
                f"Frame age: {frame_age*1000:.0f} ms",
                f"Search: {SEARCH_ENABLED}",
                f"Body armed: {body_enabled}",
                f"Body cycles: {body_cycles}/{BODY_MAX_CYCLES}",
                f"Body: {body_status[:38]}",
                f"Range: {clearance.distance:.1f} cm | {clearance.status}",
                f"Invalid polls: {clearance.invalid_polls}",
                f"Turn range gate: {'OFF (supervised)' if SUPERVISED_TURNS else 'ON'}",
                f"Approach G: {follow_enabled} | {approach_clearance.status}"
            ]
            # Dark information panel for readability.
            info_overlay = frame.copy()
            cv.rectangle(
                info_overlay,
                (0, 0),
                (440, 420),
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
                    f"Range: {clearance.distance:.1f} cm | {clearance.status} | "
                    f"Body: {body_status} | {action}",
                    flush=True
                )
                last_print = now
            # ==================================
            # DISPLAY CAMERA WINDOW
            # ==================================
            if USE_REALSENSE:
                draw_depth(frame, [target] if target is not None else [])
            cv.imshow(
                "PiDog Body Alignment V6 - Demo Approach",
                frame
            )
            # ==================================
            # KEYBOARD CONTROLS
            # ==================================
            key = cv.waitKey(1) & 0xFF
            reset_tracking = False
            # Quit
            if key in (ord("q"), 27):
                break
            elif worker.busy:
                if key in (32, ord('b'), ord('t'), ord('r'), ord('g')):
                    worker.cancel()
                    tracking_enabled = False
                    body_enabled = False
                    body_stop_reason = "Operator stop"
                    print("Stop requested; waiting for motor worker.", flush=True)
                elif key != 255:
                    print("Motor busy; SPACE stops.", flush=True)
            elif key == 32:
                arm_pending = False
                tracking_enabled = False
                body_enabled = False
                if ENABLE_HEAD_MOVEMENT:
                    my_dog.body_stop()
                reset_tracking = True
                body_stop_reason = "Operator stop"
                print("All tracking paused; body disarmed.")
            elif key == ord("g"):
                if DEMO_APPROACH:
                    if (body_enabled and tracking_enabled and manually_confirmed_id is not None
                            and manually_confirmed_id == locked_body_id == target_id
                            and time.monotonic() - last_target_seen <= .5
                            and body_verified_frames >= HUMAN_CONFIRMATIONS):
                        # G is explicit operator approval of straight body heading.
                        # No autonomous steering or ID checks after this point.
                        follow_enabled = False
                        tracking_enabled = False
                        print('DEMO: straight approach authorized; SPACE stops.', flush=True)
                        worker.start('demo', demo_forward, camera)
                    else:
                        print('DEMO G blocked: B, visually align body, C, wait for pose verification, then G.', flush=True)
                elif (body_enabled and tracking_enabled and AUTO_REACQUIRE_TURNS
                        and not follow_enabled and (manually_confirmed_id is None or manually_confirmed_id != locked_body_id)):
                    print("Forward blocked: visually confirm current person with C, then G.", flush=True)
                elif body_enabled and tracking_enabled:
                    follow_enabled = not follow_enabled
                    approach_deadline = time.monotonic() + APPROACH_LOSS_TIMEOUT if follow_enabled else 0.0
                    approach_clearance.reset()
                    forward_target_ok = False
                    print(f'Supervised approach: {follow_enabled}; stop threshold {APPROACH_STOP_CM:g} cm', flush=True)
                else:
                    print('G requires armed body tracking (B).')
            elif key == ord("c"):
                if (body_enabled and tracking_enabled and fresh
                        and time.monotonic() - captured <= MAX_FRAME_AGE
                        and len(valid_people) == 1 and target is not None
                        and target["body_ok"] and target["id"] is not None):
                    locked_body_id = target["id"]
                    manually_confirmed_id = locked_body_id
                    reacquire.reset()
                    body_verified_frames = 0
                    body_since = None
                    print(f"Operator confirmed body target ID {locked_body_id}; revalidating pose.")
                else:
                    print("C ignored: need one fresh, verified target and armed tracking.")
            elif key == ord("b"):
                reset_tracking = True
                if body_enabled or arm_pending:
                    arm_pending = False
                    body_enabled = False
                    body_stop_reason = "Operator disarmed"
                    my_dog.body_stop()
                    print("Body turning disarmed; head tracking may continue.")
                elif not ENABLE_HEAD_MOVEMENT:
                    print("Preview: body turning unavailable.")
                else:
                    clearance.reset()
                    arm_pending = True
                    arm_deadline = time.monotonic() + ARM_WAIT_TIMEOUT
                    tracking_enabled = True
                    body_stop_reason = "Waiting for clearance"
                    print("Arming requested; waiting for safe clearance. SPACE cancels.", flush=True)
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
                    arm_pending = False
                    body_enabled = False
                    body_stop_reason = "Tracking paused"
                    if ENABLE_HEAD_MOVEMENT:
                        my_dog.body_stop()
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
                follow_enabled = False
                approach_clearance.reset()
                aligned_since = None
                if key not in (ord('b'), ord('t')):
                    arm_pending = False
                    body_enabled = False
                    if key != 32:
                        body_stop_reason = 'Operator reset/stop'
                body_since = None
                locked_body_id = None
                manually_confirmed_id = None
                reacquire.reset()
                body_verified_frames = 0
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
        worker.close()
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
