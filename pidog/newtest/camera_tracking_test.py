
#!/usr/bin/env python3

import cv2 as cv
import math
import time

from ultralytics import YOLO


# ==========================================
# 1. CAMERA CONFIGURATION
# ==========================================

CAMERA_DEVICE = "/dev/video0"

MODEL_NAME = "yolov8n.pt"

FRAME_WIDTH = 640
FRAME_HEIGHT = 480

IMAGE_SIZE = 320

MIN_CONFIDENCE = 0.40


# ==========================================
# 2. ALIGNMENT CONFIGURATION
# ==========================================

# Acceptable center region
CENTER_TOLERANCE = 0.25

# Camera mounting alignment adjustment
CENTER_OFFSET = 0.0

# Position smoothing
# Higher value = faster response
# Lower value = smoother response
SMOOTHING_FACTOR = 0.40

# Number of consecutive matching decisions
REQUIRED_CONFIRMATIONS = 3


# ==========================================
# 3. MAIN PROGRAM
# ==========================================

def main():

    global CENTER_TOLERANCE
    global CENTER_OFFSET

    print("================================")
    print("   PIDOG PERSON TRACKING V2")
    print("================================")

    print("Loading YOLO model...")

    yolo = YOLO(MODEL_NAME)

    print("Model loaded.")

    # ======================================
    # INITIALIZE CAMERA
    # ======================================

    cap = cv.VideoCapture(
        CAMERA_DEVICE,
        cv.CAP_V4L2
    )

    if not cap.isOpened():

        print("ERROR: Could not open camera.")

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

    print("\nKeyboard controls:")

    print("Q - Quit")
    print("A - Shift camera center left")
    print("D - Shift camera center right")
    print("W - Increase center tolerance")
    print("S - Decrease center tolerance")
    print("R - Reset alignment settings")

    print("\nDiagnostic mode: motors disabled.")

    # ======================================
    # TRACKING VARIABLES
    # ======================================

    previous_positions = {}

    target_id = None

    smoothed_x = None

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

            # ==================================
            # CALCULATE CAMERA CENTER
            # ==================================

            frame_center = (
                width / 2
                + width * CENTER_OFFSET
            )

            tolerance = width * CENTER_TOLERANCE

            left_boundary = max(
                0,
                int(frame_center - tolerance)
            )

            right_boundary = min(
                width - 1,
                int(frame_center + tolerance)
            )

            # ==================================
            # YOLO PERSON DETECTION
            # ==================================

            results = yolo.track(

                frame,

                persist=True,

                classes=[0],

                conf=MIN_CONFIDENCE,

                imgsz=IMAGE_SIZE,

                verbose=False,

                device="cpu"

            )

            people = []

            active_ids = set()

            # ==================================
            # PROCESS DETECTED PEOPLE
            # ==================================

            for result in results:

                for box in result.boxes:

                    confidence = float(
                        box.conf[0]
                    )

                    x1, y1, x2, y2 = map(
                        int,
                        box.xyxy[0]
                    )

                    # Actual bounding box center
                    cx = (x1 + x2) // 2
                    cy = (y1 + y2) // 2

                    area = (
                        (x2 - x1)
                        * (y2 - y1)
                    )

                    # Get persistent tracking ID
                    track_id = None

                    if box.id is not None:

                        track_id = int(
                            box.id[0]
                        )

                    movement = None

                    # ==================================
                    # MEASURE PERSON MOVEMENT
                    # ==================================

                    if track_id is not None:

                        active_ids.add(track_id)

                        if track_id in previous_positions:

                            past_x, past_y = (
                                previous_positions[track_id]
                            )

                            movement = math.sqrt(

                                (cx - past_x) ** 2

                                + (cy - past_y) ** 2

                            )

                        previous_positions[track_id] = (
                            cx,
                            cy
                        )

                    # Save detected person information
                    people.append({

                        "id": track_id,

                        "confidence": confidence,

                        "center_x": cx,

                        "center_y": cy,

                        "area": area,

                        "movement": movement,

                        "box": (x1, y1, x2, y2)

                    })

            # Remove old tracking information
            previous_positions = {

                track_id: position

                for track_id, position

                in previous_positions.items()

                if track_id in active_ids

            }

            # ==================================
            # SELECT TARGET PERSON
            # ==================================

            target = None

            if people:

                # Continue following the same
                # person whenever possible.

                if target_id is not None:

                    for person in people:

                        if person["id"] == target_id:

                            target = person

                            break

                # Select a new target if the
                # previous person disappeared.

                if target is None:

                    target = max(

                        people,

                        key=lambda person: person["area"]

                    )

                    target_id = target["id"]

                    smoothed_x = None

                    pending_action = None

                    confirmation_count = 0

                    current_action = "WAITING"

                    print(
                        f"New target selected: {target_id}"
                    )

            # ==================================
            # DETERMINE TARGET DIRECTION
            # ==================================

            if target is not None:

                raw_x = target["center_x"]

                # Smooth the horizontal position
                # to reduce detection fluctuations.

                if smoothed_x is None:

                    smoothed_x = float(raw_x)

                else:

                    smoothed_x = (

                        SMOOTHING_FACTOR * raw_x

                        + (1 - SMOOTHING_FACTOR)
                        * smoothed_x

                    )

                # Calculate normalized alignment error
                error = (

                    smoothed_x - frame_center

                ) / (width / 2)

                # Determine recommended action
                if smoothed_x < left_boundary:

                    new_action = "TURN LEFT"

                elif smoothed_x > right_boundary:

                    new_action = "TURN RIGHT"

                else:

                    new_action = "CENTERED"

                # ==================================
                # CONFIRM DIRECTION DECISION
                # ==================================

                if new_action == pending_action:

                    confirmation_count += 1

                else:

                    pending_action = new_action

                    confirmation_count = 1

                if (
                    confirmation_count
                    >= REQUIRED_CONFIRMATIONS
                ):

                    current_action = pending_action

                # ==================================
                # TERMINAL OUTPUT
                # ==================================

                now = time.monotonic()

                if now - last_print_time >= 0.5:

                    print(

                        f"Person ID: {target_id} | "

                        f"Confidence: "
                        f"{target['confidence']:.2f} | "

                        f"Raw X: {raw_x} | "

                        f"Smoothed X: {smoothed_x:.1f} | "

                        f"Target center: {frame_center:.1f} | "

                        f"Error: {error:.2f} | "

                        f"Action: {current_action}"

                    )

                    last_print_time = now

            else:

                # Stop recommendation immediately
                # when no person is visible.

                current_action = "NO PERSON - STOP"

                target_id = None

                smoothed_x = None

                pending_action = None

                confirmation_count = 0

                error = 0.0

            # ==================================
            # DRAW DETECTED PEOPLE
            # ==================================

            for person in people:

                x1, y1, x2, y2 = person["box"]

                is_target = person is target

                if is_target:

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

                cv.putText(

                    frame,

                    label,

                    (x1, max(y1 - 10, 20)),

                    cv.FONT_HERSHEY_SIMPLEX,

                    0.5,

                    color,

                    2

                )

                # Raw detection center
                cv.circle(

                    frame,

                    (
                        person["center_x"],
                        person["center_y"]
                    ),

                    5,

                    (0, 0, 255),

                    -1

                )

            # ==================================
            # DRAW ACCEPTABLE CENTER REGION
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

            # Left alignment boundary
            cv.line(

                frame,

                (left_boundary, 0),

                (left_boundary, height),

                (255, 0, 0),

                2

            )

            # Right alignment boundary
            cv.line(

                frame,

                (right_boundary, 0),

                (right_boundary, height),

                (255, 0, 0),

                2

            )

            # Camera alignment center
            cv.line(

                frame,

                (int(frame_center), 0),

                (int(frame_center), height),

                (0, 255, 255),

                2

            )

            # Draw the smoothed target position
            if target is not None:

                cv.circle(

                    frame,

                    (
                        int(smoothed_x),
                        target["center_y"]
                    ),

                    7,

                    (255, 255, 0),

                    -1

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
            # DISPLAY CAMERA INFORMATION
            # ==================================

            display_lines = [

                f"FPS: {fps:.1f}",

                f"People: {len(people)}",

                f"Target ID: {target_id}",

                f"Tolerance: {CENTER_TOLERANCE:.2f}",

                f"Offset: {CENTER_OFFSET:.2f}",

                f"Error: {error:.2f}"

            ]

            for index, text in enumerate(
                display_lines
            ):

                cv.putText(

                    frame,

                    text,

                    (10, 25 + index * 23),

                    cv.FONT_HERSHEY_SIMPLEX,

                    0.55,

                    (0, 255, 255),

                    2

                )

            # ==================================
            # DISPLAY ROBOT DECISION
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
            # DISPLAY CAMERA WINDOW
            # ==================================

            cv.imshow(

                "PiDog Person Tracking V2",

                frame

            )

            # ==================================
            # KEYBOARD CALIBRATION
            # ==================================

            key = cv.waitKey(1) & 0xFF

            if key == ord("q"):

                break

            elif key == ord("a"):

                CENTER_OFFSET = max(

                    -0.25,

                    round(CENTER_OFFSET - 0.01, 2)

                )

                print(
                    f"Center offset: {CENTER_OFFSET:.2f}"
                )

            elif key == ord("d"):

                CENTER_OFFSET = min(

                    0.25,

                    round(CENTER_OFFSET + 0.01, 2)

                )

                print(
                    f"Center offset: {CENTER_OFFSET:.2f}"
                )

            elif key == ord("w"):

                CENTER_TOLERANCE = min(

                    0.35,

                    round(CENTER_TOLERANCE + 0.01, 2)

                )

                print(
                    f"Center tolerance: {CENTER_TOLERANCE:.2f}"
                )

            elif key == ord("s"):

                CENTER_TOLERANCE = max(

                    0.05,

                    round(CENTER_TOLERANCE - 0.01, 2)

                )

                print(
                    f"Center tolerance: {CENTER_TOLERANCE:.2f}"
                )

            elif key == ord("r"):

                CENTER_OFFSET = 0.0

                CENTER_TOLERANCE = 0.25

                print("Calibration settings reset.")

    except KeyboardInterrupt:

        print("\nTracking stopped.")

    finally:

        elapsed = time.monotonic() - start_time

        fps = frame_count / max(
            elapsed,
            0.001
        )

        cap.release()

        cv.destroyAllWindows()

        print("\n================================")
        print("          TEST SUMMARY")
        print("================================")

        print(f"Frames processed: {frame_count}")

        print(f"Elapsed time: {elapsed:.2f} s")

        print(f"Average FPS: {fps:.2f}")

        print("\nFinal calibration settings:")

        print(
            f"CENTER_OFFSET = {CENTER_OFFSET:.2f}"
        )

        print(
            f"CENTER_TOLERANCE = {CENTER_TOLERANCE:.2f}"
        )

        print("\nCamera released.")

        print("Program finished.")


if __name__ == "__main__":

    main()
