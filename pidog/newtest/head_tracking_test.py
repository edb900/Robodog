
#!/usr/bin/env python3

import cv2 as cv
import numpy as np
import time

from ultralytics import YOLO
from pidog import Pidog


# ==========================================
# 1. GENERAL CONFIGURATION
# ==========================================

ENABLE_HEAD_MOVEMENT = True

CAMERA_DEVICE = "/dev/video0"

MODEL_NAME = "yolov8n-pose.pt"

FRAME_WIDTH = 640
FRAME_HEIGHT = 480

IMAGE_SIZE = 320

MIN_CONFIDENCE = 0.40
KEYPOINT_CONFIDENCE = 0.50


# ==========================================
# 2. CAMERA CALIBRATION
# ==========================================

# Your previously tested horizontal offset.
CENTER_OFFSET_X = 0.16

CENTER_OFFSET_Y = 0.0

# Adaptive horizontal center tolerance.
MIN_TOLERANCE = 0.08
MAX_TOLERANCE = 0.25

FAR_PERSON_SIZE = 0.25
CLOSE_PERSON_SIZE = 0.85

# Vertical center tolerance.
VERTICAL_TOLERANCE = 0.10


# ==========================================
# 3. HEAD SERVO CONFIGURATION
# ==========================================

HEAD_SPEED = 35

# Conservative initial servo angle limits.
MIN_YAW = -35
MAX_YAW = 35

MIN_PITCH = -20
MAX_PITCH = 20

HEAD_ROLL = 0

# Reverse these signs if a servo moves
# in the wrong direction.
YAW_SIGN = -1
PITCH_SIGN = 1

# Proportional feedback gains.
KP_YAW = 6.0
KP_PITCH = 5.0

# Maximum correction per update.
MAX_YAW_STEP = 3.0
MAX_PITCH_STEP = 2.5

# Limit how often servo commands are issued.
SERVO_UPDATE_INTERVAL = 0.20

# Smooth detected face positions.
SMOOTHING_FACTOR = 0.55

REQUIRED_CONFIRMATIONS = 3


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
# 6. LIMIT A VALUE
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

    # Do not execute any walking or
    # standing actions during this test.
    # PiDog remains in its initialized posture.

    my_dog.head_move(
        [[0, 0, 0]],
        immediately=True,
        speed=HEAD_SPEED
    )

    my_dog.wait_all_done()

    print("Head controller initialized.")

    print("Leg movement disabled in this test.")

    input(
        "Check head clearance and robot stability. "
        "Press Enter to continue..."
    )


# ==========================================
# 8. MOVE ROBOT HEAD
# ==========================================

def move_head(yaw, pitch):

    global current_yaw
    global current_pitch

    yaw = clamp(
        yaw,
        MIN_YAW,
        MAX_YAW
    )

    pitch = clamp(
        pitch,
        MIN_PITCH,
        MAX_PITCH
    )

    if ENABLE_HEAD_MOVEMENT:

        # Avoid accumulating servo commands.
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
# 9. RESET HEAD POSITION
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

    if x <= 0 or y <= 0:
        return False

    return confidence[index] >= KEYPOINT_CONFIDENCE


# ==========================================
# 11. GET FACE POSITION
# ==========================================

def get_head_position(points, confidence):

    # First priority: center between both eyes.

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

    # Second priority: midpoint between ears.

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

    # Third priority: nose.

    if valid_keypoint(
        points, confidence, NOSE
    ):

        return points[NOSE], "NOSE"

    # Do not move the head using an
    # unreliable face position.

    return None, "FACE NOT VISIBLE"


# ==========================================
# 12. ADAPTIVE CENTER TOLERANCE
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

    tolerance = (

        MAX_TOLERANCE

        - proximity

        * (MAX_TOLERANCE - MIN_TOLERANCE)

    )

    return tolerance


# ==========================================
# 13. PROPORTIONAL HEAD CONTROLLER
# ==========================================

def update_head(error_x, error_y, deadband_x, deadband_y):

    yaw_change = 0.0

    pitch_change = 0.0

    # Horizontal correction.
    if abs(error_x) > deadband_x:

        yaw_change = (

            YAW_SIGN

            * KP_YAW

            * error_x

        )

        yaw_change = clamp(

            yaw_change,

            -MAX_YAW_STEP,

            MAX_YAW_STEP

        )

    # Vertical correction.
    if abs(error_y) > deadband_y:

        pitch_change = (

            PITCH_SIGN

            * KP_PITCH

            * error_y

        )

        pitch_change = clamp(

            pitch_change,

            -MAX_PITCH_STEP,

            MAX_PITCH_STEP

        )

    if yaw_change == 0 and pitch_change == 0:

        return "CENTERED - HOLDING"

    target_yaw = clamp(

        current_yaw + yaw_change,

        MIN_YAW,

        MAX_YAW

    )

    target_pitch = clamp(

        current_pitch + pitch_change,

        MIN_PITCH,

        MAX_PITCH

    )

    if (

        abs(target_yaw - current_yaw) < 0.1

        and abs(target_pitch - current_pitch) < 0.1

    ):

        return "SERVO LIMIT - HOLDING"

    moved = move_head(

        target_yaw,

        target_pitch

    )

    if not moved:

        return "WAITING FOR SERVO"

    return "TRACKING FACE"


# ==========================================
# 14. DRAW TEXT
# ==========================================

def draw_text(frame, text, position):

    cv.putText(

        frame,

        text,

        position,

        cv.FONT_HERSHEY_SIMPLEX,

        0.50,

        (0, 0, 0),

        4

    )

    cv.putText(

        frame,

        text,

        position,

        cv.FONT_HERSHEY_SIMPLEX,

        0.50,

        (0, 255, 255),

        1

    )


# ==========================================
# 15. MAIN PROGRAM
# ==========================================

def main():

    global tracking_enabled

    global CENTER_OFFSET_X
    global CENTER_OFFSET_Y

    global YAW_SIGN
    global PITCH_SIGN

    print("================================")
    print("     PIDOG HEAD TRACKING TEST")
    print("================================")

    print("Loading YOLO Pose model...")

    model = YOLO(MODEL_NAME)

    print("Model loaded.")

    cap = cv.VideoCapture(

        CAMERA_DEVICE,

        cv.CAP_V4L2

    )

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

    # Request a small camera buffer.
    # Some camera drivers may ignore this.
    cap.set(
        cv.CAP_PROP_BUFFERSIZE,
        1
    )

    frame_count = 0

    start_time = time.monotonic()

    target_id = None

    smoothed_position = None

    previous_source = None

    confirmation_count = 0

    last_servo_update = 0.0

    last_print = 0.0

    action = "TRACKING PAUSED"

    try:

        if ENABLE_HEAD_MOVEMENT:

            initialize_robot()

        else:

            print("Simulation mode: motors disabled.")

        print("\nKeyboard controls:")

        print("T - Enable/pause automatic tracking")
        print("J - Test negative yaw")
        print("L - Test positive yaw")
        print("I - Test positive pitch")
        print("K - Test negative pitch")
        print("X - Reverse yaw direction")
        print("Y - Reverse pitch direction")
        print("A/D - Adjust horizontal center")
        print("W/S - Adjust vertical center")
        print("R - Reset head to neutral")
        print("Q - Quit")

        print("\nAutomatic tracking starts PAUSED.")

        while True:

            # ==================================
            # CAPTURE CAMERA IMAGE
            # ==================================

            ret, frame = cap.read()

            if not ret:

                print("Camera frame unavailable.")

                break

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
            # YOLO POSE TRACKING
            # ==================================

            results = model.track(

                frame,

                persist=True,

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

                for index, box in enumerate(
                    result.boxes
                ):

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

                        person_confidence = (
                            confidence[index]
                        )

                    position, source = (

                        get_head_position(

                            person_points,

                            person_confidence

                        )

                    )

                    people.append({

                        "id": track_id,

                        "box": (x1, y1, x2, y2),

                        "confidence": float(
                            box.conf[0]
                        ),

                        "position": position,

                        "source": source

                    })

            # ==================================
            # SELECT TRACKING TARGET
            # ==================================

            target = None

            if target_id is not None:

                for person in people:

                    if person["id"] == target_id:

                        target = person

                        break

            # Initially acquire a single visible
            # person with a valid tracking ID.

            if (

                target is None

                and target_id is None

                and len(people) == 1

            ):

                candidate = people[0]

                if (

                    candidate["id"] is not None

                    and candidate["position"] is not None

                ):

                    target = candidate

                    target_id = candidate["id"]

                    print(
                        f"Target acquired: {target_id}"
                    )

            # ==================================
            # INITIALIZE FRAME VARIABLES
            # ==================================

            error_x = 0.0

            error_y = 0.0

            tolerance = MAX_TOLERANCE

            source = "NONE"

            # ==================================
            # PROCESS FACE POSITION
            # ==================================

            if (

                target is not None

                and target["position"] is not None

            ):

                raw_position = target["position"]

                source = target["source"]

                if source != previous_source:

                    smoothed_position = None

                    confirmation_count = 0

                    previous_source = source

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

                confirmation_count += 1

                tolerance = calculate_tolerance(

                    target["box"],

                    width,

                    height

                )

                # Normalize horizontal and vertical
                # errors relative to frame dimensions.

                error_x = (

                    smoothed_position[0] - center_x

                ) / (width / 2)

                error_y = (

                    smoothed_position[1] - center_y

                ) / (height / 2)

                # Convert frame percentage to
                # normalized error deadbands.

                deadband_x = 2 * tolerance

                deadband_y = 2 * VERTICAL_TOLERANCE

                now = time.monotonic()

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

            else:

                # No new servo movement when
                # the target face is unavailable.

                smoothed_position = None

                confirmation_count = 0

                previous_source = None

                if target_id is not None:

                    action = "TARGET LOST - HOLD"

                    # Require explicit reacquisition
                    # instead of following a stranger.

                    tracking_enabled = False

                else:

                    action = "WAITING FOR ONE PERSON"

            # ==================================
            # DRAW CENTER REGION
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

            # Horizontal alignment axis.

            cv.line(

                frame,

                (0, int(center_y)),

                (width - 1, int(center_y)),

                (0, 255, 255),

                1

            )

            # Vertical alignment axis.

            cv.line(

                frame,

                (int(center_x), 0),

                (int(center_x), height - 1),

                (0, 255, 255),

                1

            )

            # ==================================
            # DRAW DETECTED PEOPLE
            # ==================================

            for person in people:

                x1, y1, x2, y2 = person["box"]

                color = (

                    (0, 255, 0)

                    if person is target

                    else (0, 165, 255)

                )

                cv.rectangle(

                    frame,

                    (x1, y1),

                    (x2, y2),

                    color,

                    2

                )

                label = (

                    f"Person {person['id']} "

                    f"{person['confidence']:.2f}"

                )

                draw_text(

                    frame,

                    label,

                    (x1, max(y1 - 10, 20))

                )

            # ==================================
            # DRAW TRACKED FACE
            # ==================================

            if smoothed_position is not None:

                tx, ty = map(

                    int,

                    smoothed_position

                )

                cv.circle(

                    frame,

                    (tx, ty),

                    7,

                    (0, 0, 255),

                    -1

                )

                cv.line(

                    frame,

                    (int(center_x), int(center_y)),

                    (tx, ty),

                    (255, 255, 0),

                    2

                )

            # ==================================
            # DISPLAY INFORMATION
            # ==================================

            elapsed = (

                time.monotonic() - start_time

            )

            fps = frame_count / max(elapsed, 0.001)

            display_lines = [

                f"FPS: {fps:.1f}",

                f"People: {len(people)}",

                f"Target ID: {target_id}",

                f"Source: {source}",

                f"Tracking: {tracking_enabled}",

                f"Yaw: {current_yaw:.1f}",

                f"Pitch: {current_pitch:.1f}",

                f"X error: {error_x:.2f}",

                f"Y error: {error_y:.2f}",

                f"Offset X: {CENTER_OFFSET_X:.2f}",

                f"Offset Y: {CENTER_OFFSET_Y:.2f}"

            ]

            for index, text in enumerate(

                display_lines

            ):

                draw_text(

                    frame,

                    text,

                    (10, 22 + index * 20)

                )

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

                (0, 255, 0),

                2

            )

            now = time.monotonic()

            if now - last_print >= 0.5:

                print(

                    f"Target: {target_id} | "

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

            cv.imshow(

                "PiDog Head Tracking",

                frame

            )

            # ==================================
            # KEYBOARD CONTROLS
            # ==================================

            key = cv.waitKey(1) & 0xFF

            if key == ord("q"):

                break

            elif key == ord("t"):

                if tracking_enabled:

                    tracking_enabled = False

                    if ENABLE_HEAD_MOVEMENT:

                        my_dog.head_stop()

                    print("Tracking paused.")

                else:

                    # Clear old target and reacquire.
                    target_id = None

                    smoothed_position = None

                    confirmation_count = 0

                    previous_source = None

                    tracking_enabled = True

                    print("Tracking enabled.")

            # Manual yaw tests.
            elif key == ord("j"):

                tracking_enabled = False

                move_head(

                    current_yaw - 5,

                    current_pitch

                )

            elif key == ord("l"):

                tracking_enabled = False

                move_head(

                    current_yaw + 5,

                    current_pitch

                )

            # Manual pitch tests.
            elif key == ord("i"):

                tracking_enabled = False

                move_head(

                    current_yaw,

                    current_pitch + 5

                )

            elif key == ord("k"):

                tracking_enabled = False

                move_head(

                    current_yaw,

                    current_pitch - 5

                )

            # Reverse yaw sign.
            elif key == ord("x"):

                tracking_enabled = False

                YAW_SIGN *= -1

                print(f"YAW_SIGN = {YAW_SIGN}")

            # Reverse pitch sign.
            elif key == ord("y"):

                tracking_enabled = False

                PITCH_SIGN *= -1

                print(f"PITCH_SIGN = {PITCH_SIGN}")

            # Horizontal center calibration.
            elif key == ord("a"):

                tracking_enabled = False

                CENTER_OFFSET_X = clamp(

                    CENTER_OFFSET_X - 0.01,

                    -0.25,

                    0.25

                )

            elif key == ord("d"):

                tracking_enabled = False

                CENTER_OFFSET_X = clamp(

                    CENTER_OFFSET_X + 0.01,

                    -0.25,

                    0.25

                )

            # Vertical center calibration.
            elif key == ord("w"):

                tracking_enabled = False

                CENTER_OFFSET_Y = clamp(

                    CENTER_OFFSET_Y - 0.01,

                    -0.25,

                    0.25

                )

            elif key == ord("s"):

                tracking_enabled = False

                CENTER_OFFSET_Y = clamp(

                    CENTER_OFFSET_Y + 0.01,

                    -0.25,

                    0.25

                )

            elif key == ord("r"):

                tracking_enabled = False

                reset_head()

                target_id = None

                smoothed_position = None

                confirmation_count = 0

                previous_source = None

    except KeyboardInterrupt:

        print("\nHead tracking stopped.")

    finally:

        tracking_enabled = False

        cap.release()

        cv.destroyAllWindows()

        if my_dog is not None:

            try:

                my_dog.body_stop()

            finally:

                my_dog.close()

        print("\n================================")
        print("         TEST SUMMARY")
        print("================================")

        elapsed = time.monotonic() - start_time

        fps = frame_count / max(elapsed, 0.001)

        print(f"Frames processed: {frame_count}")

        print(f"Average FPS: {fps:.2f}")

        print(f"CENTER_OFFSET_X = {CENTER_OFFSET_X:.2f}")

        print(f"CENTER_OFFSET_Y = {CENTER_OFFSET_Y:.2f}")

        print(f"YAW_SIGN = {YAW_SIGN}")

        print(f"PITCH_SIGN = {PITCH_SIGN}")

        print("Program finished.")


# ==========================================
# 16. START PROGRAM
# ==========================================

if __name__ == "__main__":

    main()
