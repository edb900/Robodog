
#!/usr/bin/env python3

import argparse
from realsense_camera import open_capture, torso_depth, draw_depth
import cv2 as cv
import numpy as np
import time

from ultralytics import YOLO


# ==========================================
# 1. CAMERA CONFIGURATION
# ==========================================

CAMERA_DEVICE = "/dev/video0"

MODEL_NAME = "yolov8n-pose.pt"

FRAME_WIDTH = 640
FRAME_HEIGHT = 480

IMAGE_SIZE = 320

MIN_CONFIDENCE = 0.40
KEYPOINT_CONFIDENCE = 0.50


# ==========================================
# 2. TRACKING CONFIGURATION
# ==========================================

# Available modes: HEAD or BODY
TRACKING_MODE = "HEAD"

CENTER_OFFSET = 0.16

# Adaptive center tolerance
MIN_TOLERANCE = 0.08
MAX_TOLERANCE = 0.25

# Person size relative to frame height
FAR_PERSON_SIZE = 0.25
CLOSE_PERSON_SIZE = 0.85

# Manual tolerance adjustment
TOLERANCE_ADJUSTMENT = 0.0

# Position smoothing
SMOOTHING_FACTOR = 0.55

# Tolerance smoothing
TOLERANCE_SMOOTHING = 0.25

# Direction confirmation
REQUIRED_CONFIRMATIONS = 3

DISPLAY_KEYPOINTS = True


# ==========================================
# 3. YOLO POSE KEYPOINT INDICES
# ==========================================

NOSE = 0

LEFT_EYE = 1
RIGHT_EYE = 2

LEFT_EAR = 3
RIGHT_EAR = 4

LEFT_SHOULDER = 5
RIGHT_SHOULDER = 6

LEFT_ELBOW = 7
RIGHT_ELBOW = 8

LEFT_WRIST = 9
RIGHT_WRIST = 10

LEFT_HIP = 11
RIGHT_HIP = 12

LEFT_KNEE = 13
RIGHT_KNEE = 14

LEFT_ANKLE = 15
RIGHT_ANKLE = 16


# ==========================================
# 4. SKELETON CONNECTIONS
# ==========================================

SKELETON = [

    (NOSE, LEFT_EYE),
    (NOSE, RIGHT_EYE),

    (LEFT_EYE, LEFT_EAR),
    (RIGHT_EYE, RIGHT_EAR),

    (LEFT_SHOULDER, RIGHT_SHOULDER),

    (LEFT_SHOULDER, LEFT_ELBOW),
    (LEFT_ELBOW, LEFT_WRIST),

    (RIGHT_SHOULDER, RIGHT_ELBOW),
    (RIGHT_ELBOW, RIGHT_WRIST),

    (LEFT_SHOULDER, LEFT_HIP),
    (RIGHT_SHOULDER, RIGHT_HIP),

    (LEFT_HIP, RIGHT_HIP),

    (LEFT_HIP, LEFT_KNEE),
    (LEFT_KNEE, LEFT_ANKLE),

    (RIGHT_HIP, RIGHT_KNEE),
    (RIGHT_KNEE, RIGHT_ANKLE)

]


# ==========================================
# 5. CHECK KEYPOINT VALIDITY
# ==========================================

def valid_keypoint(points, confidence, index):

    if points is None:
        return False

    if confidence is None:
        return False

    if index >= len(points):
        return False

    x, y = points[index]

    if not np.isfinite(x) or not np.isfinite(y):
        return False

    if x <= 0 or y <= 0:
        return False

    return confidence[index] >= KEYPOINT_CONFIDENCE


# ==========================================
# 6. GET HEAD POSITION
# ==========================================

def get_head_position(points, confidence):

    # First priority: midpoint between eyes.
    # This is less sensitive to nose movement
    # when the person turns their head.

    if (
        valid_keypoint(points, confidence, LEFT_EYE)
        and valid_keypoint(points, confidence, RIGHT_EYE)
    ):

        position = (

            points[LEFT_EYE]
            + points[RIGHT_EYE]

        ) / 2

        return position, "EYES"

    # Second priority: nose.

    if valid_keypoint(points, confidence, NOSE):

        return points[NOSE], "NOSE"

    # Third priority: midpoint between ears.

    if (
        valid_keypoint(points, confidence, LEFT_EAR)
        and valid_keypoint(points, confidence, RIGHT_EAR)
    ):

        position = (

            points[LEFT_EAR]
            + points[RIGHT_EAR]

        ) / 2

        return position, "EARS"

    return None, "HEAD NOT VISIBLE"


# ==========================================
# 7. GET BODY POSITION
# ==========================================

def get_body_position(points, confidence, box):

    # First priority: shoulder midpoint.

    if (
        valid_keypoint(points, confidence, LEFT_SHOULDER)
        and valid_keypoint(points, confidence, RIGHT_SHOULDER)
    ):

        position = (

            points[LEFT_SHOULDER]
            + points[RIGHT_SHOULDER]

        ) / 2

        return position, "SHOULDERS"

    # Second priority: bounding box center.

    x1, y1, x2, y2 = box

    position = np.array([

        (x1 + x2) / 2,

        (y1 + y2) / 2

    ])

    return position, "BODY CENTER"


# ==========================================
# 8. SELECT TRACKING POSITION
# ==========================================

def get_tracking_position(person):

    points = person["points"]
    confidence = person["keypoint_confidence"]

    box = person["box"]

    if TRACKING_MODE == "HEAD":

        position, source = get_head_position(
            points,
            confidence
        )

        if position is not None:

            return position, source

        # Fall back to body tracking if
        # the facial keypoints are unavailable.

        position, source = get_body_position(
            points,
            confidence,
            box
        )

        return position, "FALLBACK: " + source

    return get_body_position(
        points,
        confidence,
        box
    )


# ==========================================
# 9. CALCULATE ADAPTIVE TOLERANCE
# ==========================================

def calculate_tolerance(person, width, height):

    x1, y1, x2, y2 = person["box"]

    person_height = max(1, y2 - y1)

    person_width = max(1, x2 - x1)

    height_ratio = person_height / height

    width_ratio = person_width / width

    # Estimate apparent size using the
    # visible bounding box dimensions.

    size_ratio = max(
        height_ratio,
        width_ratio
    )

    proximity = np.clip(

        (size_ratio - FAR_PERSON_SIZE)

        / (CLOSE_PERSON_SIZE - FAR_PERSON_SIZE),

        0.0,

        1.0

    )

    # Close person -> narrow center region.
    # Far person -> wider center region.

    tolerance = (

        MAX_TOLERANCE

        - proximity

        * (MAX_TOLERANCE - MIN_TOLERANCE)

    )

    tolerance += TOLERANCE_ADJUSTMENT

    tolerance = float(

        np.clip(
            tolerance,
            0.03,
            0.35
        )

    )

    if proximity >= 0.85:

        distance_label = "VERY CLOSE"

    elif proximity >= 0.60:

        distance_label = "CLOSE"

    elif proximity >= 0.30:

        distance_label = "MEDIUM"

    else:

        distance_label = "FAR"

    return tolerance, size_ratio, distance_label


# ==========================================
# 10. DRAW POSE SKELETON
# ==========================================

def draw_pose(frame, person):

    points = person["points"]

    confidence = person["keypoint_confidence"]

    if points is None or confidence is None:
        return

    # Draw skeleton connections.

    for first, second in SKELETON:

        if (
            valid_keypoint(points, confidence, first)
            and valid_keypoint(points, confidence, second)
        ):

            point1 = tuple(
                map(int, points[first])
            )

            point2 = tuple(
                map(int, points[second])
            )

            cv.line(

                frame,

                point1,

                point2,

                (0, 255, 0),

                2

            )

    # Draw individual keypoints.

    for index in range(len(points)):

        if not valid_keypoint(
            points,
            confidence,
            index
        ):

            continue

        x, y = map(
            int,
            points[index]
        )

        if index <= RIGHT_EAR:

            color = (0, 255, 255)

        else:

            color = (0, 255, 0)

        cv.circle(

            frame,

            (x, y),

            4,

            color,

            -1

        )


# ==========================================
# 11. MAIN PROGRAM
# ==========================================

def main():
    global MODEL_NAME, IMAGE_SIZE
    parser = argparse.ArgumentParser()
    parser.add_argument("--realsense", action="store_true")
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--imgsz", type=int, default=IMAGE_SIZE)
    args = parser.parse_args()
    MODEL_NAME, IMAGE_SIZE = args.model, args.imgsz

    global TRACKING_MODE

    global CENTER_OFFSET

    global TOLERANCE_ADJUSTMENT

    global DISPLAY_KEYPOINTS

    print("================================")

    print("   PIDOG POSE TRACKING V3")

    print("================================")

    print("Loading YOLO Pose model...")

    model = YOLO(MODEL_NAME)

    print("Model loaded.")

    # ======================================
    # INITIALIZE CAMERA
    # ======================================

    cap = open_capture(CAMERA_DEVICE, args.realsense)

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

    print("Camera opened successfully.")

    print("\nDiagnostic mode: motors disabled.")

    print("\nKeyboard controls:")

    print("H - Head tracking")

    print("B - Body tracking")

    print("A - Shift center left")

    print("D - Shift center right")

    print("W - Increase tolerance")

    print("S - Decrease tolerance")

    print("K - Toggle skeleton")

    print("R - Reset calibration")

    print("Q - Quit")

    # ======================================
    # TRACKING VARIABLES
    # ======================================

    target_id = None

    smoothed_position = None

    smoothed_tolerance = None

    previous_source = None

    current_action = "WAITING"

    pending_action = None

    confirmation_count = 0

    frame_count = 0

    start_time = time.monotonic()

    last_print_time = 0

    try:

        while True:

            # ==================================
            # CAPTURE CAMERA FRAME
            # ==================================

            ret, frame = cap.read()

            if not ret:

                print("ERROR: Failed to capture frame.")

                break

            frame_count += 1

            height, width = frame.shape[:2]

            frame_center = (

                width / 2

                + width * CENTER_OFFSET

            )

            # ==================================
            # YOLO POSE DETECTION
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

                boxes = result.boxes

                if boxes is None:
                    continue

                keypoints = result.keypoints

                all_points = None

                all_confidence = None

                if keypoints is not None:

                    all_points = (

                        keypoints.xy

                        .cpu()

                        .numpy()

                    )

                    if keypoints.conf is not None:

                        all_confidence = (

                            keypoints.conf

                            .cpu()

                            .numpy()

                        )

                for index, box in enumerate(boxes):

                    x1, y1, x2, y2 = map(

                        int,

                        box.xyxy[0]

                    )

                    confidence = float(
                        box.conf[0]
                    )

                    track_id = None

                    if box.id is not None:

                        track_id = int(box.id[0])

                    points = None

                    point_confidence = None

                    if (
                        all_points is not None
                        and index < len(all_points)
                    ):

                        points = all_points[index]

                    if (
                        all_confidence is not None
                        and index < len(all_confidence)
                    ):

                        point_confidence = (
                            all_confidence[index]
                        )

                    area = (

                        max(0, x2 - x1)

                        * max(0, y2 - y1)

                    )

                    people.append({
                        **torso_depth(frame, points, point_confidence),

                        "id": track_id,

                        "confidence": confidence,

                        "box": (x1, y1, x2, y2),

                        "area": area,

                        "points": points,

                        "keypoint_confidence": (
                            point_confidence
                        )

                    })

            # ==================================
            # SELECT TARGET PERSON
            # ==================================

            target = None

            if target_id is not None:

                for person in people:

                    if person["id"] == target_id:

                        target = person

                        break

            if target is None and people:

                target = max(

                    people,

                    key=lambda p: p["area"]

                )

                target_id = target["id"]

                smoothed_position = None

                smoothed_tolerance = None

                previous_source = None

                confirmation_count = 0

                pending_action = None

                current_action = "WAITING"

                print(f"New target: {target_id}")

            # Default display values.

            tolerance = MAX_TOLERANCE

            size_ratio = 0.0

            distance_label = "UNKNOWN"

            source = "NONE"

            error = 0.0

            raw_position = None

            # ==================================
            # PROCESS TARGET POSITION
            # ==================================

            if target is not None:

                raw_position, source = (

                    get_tracking_position(target)

                )

                # Reset position smoothing if
                # tracking switches between head
                # and body keypoints.

                if source != previous_source:

                    smoothed_position = None

                    confirmation_count = 0

                    pending_action = None

                    current_action = "WAITING"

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

                # ==================================
                # ADAPTIVE CENTER TOLERANCE
                # ==================================

                new_tolerance, size_ratio, distance_label = (

                    calculate_tolerance(

                        target,

                        width,

                        height

                    )

                )

                if smoothed_tolerance is None:

                    smoothed_tolerance = new_tolerance

                else:

                    smoothed_tolerance = (

                        TOLERANCE_SMOOTHING

                        * new_tolerance

                        + (1 - TOLERANCE_SMOOTHING)

                        * smoothed_tolerance

                    )

                tolerance = smoothed_tolerance

            else:

                # Immediately stop recommending
                # movement when the target is lost.

                current_action = "NO PERSON - STOP"

                pending_action = None

                confirmation_count = 0

                target_id = None

                smoothed_position = None

                smoothed_tolerance = None

                previous_source = None

            # ==================================
            # CALCULATE CENTER BOUNDARIES
            # ==================================

            tolerance_pixels = width * tolerance

            left_boundary = max(

                0,

                int(
                    frame_center - tolerance_pixels
                )

            )

            right_boundary = min(

                width - 1,

                int(
                    frame_center + tolerance_pixels
                )

            )

            # ==================================
            # DETERMINE ALIGNMENT
            # ==================================

            if smoothed_position is not None:

                target_x = smoothed_position[0]

                error = (

                    target_x - frame_center

                ) / (width / 2)

                if target_x < left_boundary:

                    new_action = "TURN LEFT"

                elif target_x > right_boundary:

                    new_action = "TURN RIGHT"

                else:

                    new_action = "CENTERED"

                # Require consecutive matching
                # decisions before accepting.

                if new_action == pending_action:

                    confirmation_count += 1

                else:

                    pending_action = new_action

                    confirmation_count = 1

                    # Do not display an outdated
                    # movement recommendation.

                    current_action = "WAITING"

                if (
                    confirmation_count
                    >= REQUIRED_CONFIRMATIONS
                ):

                    current_action = pending_action

            # ==================================
            # DRAW CENTER REGION
            # ==================================

            overlay = frame.copy()

            cv.rectangle(

                overlay,

                (left_boundary, 0),

                (right_boundary, height - 1),

                (0, 255, 0),

                -1

            )

            frame = cv.addWeighted(

                overlay,

                0.10,

                frame,

                0.90,

                0

            )

            cv.line(

                frame,

                (left_boundary, 0),

                (left_boundary, height - 1),

                (255, 0, 0),

                2

            )

            cv.line(

                frame,

                (right_boundary, 0),

                (right_boundary, height - 1),

                (255, 0, 0),

                2

            )

            cv.line(

                frame,

                (int(frame_center), 0),

                (int(frame_center), height - 1),

                (0, 255, 255),

                2

            )

            # ==================================
            # DRAW DETECTED PEOPLE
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

                        f"Person {person['id']}"

                    )

                cv.rectangle(

                    frame,

                    (x1, y1),

                    (x2, y2),

                    color,

                    2

                )

                cv.putText(

                    frame,

                    label,

                    (x1, max(y1 - 10, 20)),

                    cv.FONT_HERSHEY_SIMPLEX,

                    0.5,

                    color,

                    2

                )

                if DISPLAY_KEYPOINTS:

                    draw_pose(frame, person)

            # ==================================
            # DRAW RAW AND SMOOTHED POSITION
            # ==================================

            if raw_position is not None:

                raw_x, raw_y = map(

                    int,

                    raw_position

                )

                cv.circle(

                    frame,

                    (raw_x, raw_y),

                    6,

                    (0, 0, 255),

                    -1

                )

            if smoothed_position is not None:

                smooth_x, smooth_y = map(

                    int,

                    smoothed_position

                )

                cv.circle(

                    frame,

                    (smooth_x, smooth_y),

                    9,

                    (255, 255, 0),

                    2

                )

                cv.line(

                    frame,

                    (int(frame_center), smooth_y),

                    (smooth_x, smooth_y),

                    (255, 255, 0),

                    2

                )

            # ==================================
            # DISPLAY SYSTEM INFORMATION
            # ==================================

            elapsed = (

                time.monotonic() - start_time

            )

            fps = frame_count / max(

                elapsed,

                0.001

            )

            information = [

                f"FPS: {fps:.1f}",

                f"People: {len(people)}",

                f"Mode: {TRACKING_MODE}",

                f"Source: {source}",

                f"Size: {distance_label}",

                f"Tolerance: +/-{tolerance * 100:.1f}%",

                f"Offset: {CENTER_OFFSET:.2f}",

                f"Error: {error:.2f}"

            ]

            for index, label in enumerate(information):

                position = (

                    10,

                    22 + index * 21

                )

                # Black outline for readability.

                cv.putText(

                    frame,

                    label,

                    position,

                    cv.FONT_HERSHEY_SIMPLEX,

                    0.50,

                    (0, 0, 0),

                    4

                )

                cv.putText(

                    frame,

                    label,

                    position,

                    cv.FONT_HERSHEY_SIMPLEX,

                    0.50,

                    (0, 255, 255),

                    1

                )

            # ==================================
            # DISPLAY ALIGNMENT DECISION
            # ==================================

            if current_action == "CENTERED":

                action_color = (0, 255, 0)

            elif current_action == "NO PERSON - STOP":

                action_color = (0, 0, 255)

            else:

                action_color = (0, 255, 255)

            cv.rectangle(

                frame,

                (0, height - 40),

                (width, height),

                (0, 0, 0),

                -1

            )

            cv.putText(

                frame,

                f"Action: {current_action}",

                (10, height - 13),

                cv.FONT_HERSHEY_SIMPLEX,

                0.65,

                action_color,

                2

            )

            # ==================================
            # TERMINAL OUTPUT
            # ==================================

            now = time.monotonic()

            if now - last_print_time >= 0.5:

                print(

                    f"Mode: {TRACKING_MODE} | "

                    f"Source: {source} | "

                    f"ID: {target_id} | "

                    f"Size: {size_ratio:.2f} | "

                    f"Tolerance: {tolerance:.3f} | "

                    f"Error: {error:.2f} | "

                    f"Action: {current_action}",

                    flush=True

                )

                last_print_time = now

            # ==================================
            # DISPLAY CAMERA WINDOW
            # ==================================

            if args.realsense:
                draw_depth(frame, [target] if target is not None else [])
            cv.imshow(

                "PiDog Pose Tracking V3",

                frame

            )

            # ==================================
            # KEYBOARD CONTROLS
            # ==================================

            key = cv.waitKey(1) & 0xFF

            reset_tracking = False

            if key == ord("q"):

                break

            elif key == ord("h"):

                TRACKING_MODE = "HEAD"

                reset_tracking = True

                print("HEAD tracking enabled.")

            elif key == ord("b"):

                TRACKING_MODE = "BODY"

                reset_tracking = True

                print("BODY tracking enabled.")

            elif key == ord("a"):

                CENTER_OFFSET = max(

                    -0.25,

                    CENTER_OFFSET - 0.01

                )

                reset_tracking = True

                print(f"Offset: {CENTER_OFFSET:.2f}")

            elif key == ord("d"):

                CENTER_OFFSET = min(

                    0.25,

                    CENTER_OFFSET + 0.01

                )

                reset_tracking = True

                print(f"Offset: {CENTER_OFFSET:.2f}")

            elif key == ord("w"):

                TOLERANCE_ADJUSTMENT = min(

                    0.10,

                    TOLERANCE_ADJUSTMENT + 0.01

                )

                reset_tracking = True

                print(

                    f"Tolerance adjustment: "

                    f"{TOLERANCE_ADJUSTMENT:.2f}"

                )

            elif key == ord("s"):

                TOLERANCE_ADJUSTMENT = max(

                    -0.10,

                    TOLERANCE_ADJUSTMENT - 0.01

                )

                reset_tracking = True

                print(

                    f"Tolerance adjustment: "

                    f"{TOLERANCE_ADJUSTMENT:.2f}"

                )

            elif key == ord("k"):

                DISPLAY_KEYPOINTS = (

                    not DISPLAY_KEYPOINTS

                )

            elif key == ord("r"):

                CENTER_OFFSET = 0.0

                TOLERANCE_ADJUSTMENT = 0.0

                reset_tracking = True

                print("Calibration reset.")

            if reset_tracking:

                smoothed_position = None

                smoothed_tolerance = None

                previous_source = None

                pending_action = None

                confirmation_count = 0

                current_action = "WAITING"

    except KeyboardInterrupt:

        print("\nPose tracking stopped.")

    finally:

        elapsed = time.monotonic() - start_time

        fps = frame_count / max(elapsed, 0.001)

        cap.release()

        cv.destroyAllWindows()

        print("\n================================")

        print("          TEST SUMMARY")

        print("================================")

        print(f"Frames processed: {frame_count}")

        print(f"Average FPS: {fps:.2f}")

        print(f"Tracking mode: {TRACKING_MODE}")

        print(f"CENTER_OFFSET = {CENTER_OFFSET:.2f}")

        print(

            f"TOLERANCE_ADJUSTMENT = "

            f"{TOLERANCE_ADJUSTMENT:.2f}"

        )

        print("Camera released.")

        print("Program finished.")


# ==========================================
# 12. START PROGRAM
# ==========================================

if __name__ == "__main__":

    main()
