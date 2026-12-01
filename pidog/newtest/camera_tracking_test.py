
#!/usr/bin/env python3

import cv2 as cv
import math
import time

from ultralytics import YOLO


# ==========================================
# CONFIGURATION
# ==========================================

CAMERA_DEVICE = "/dev/video0"

MODEL_NAME = "yolov8n.pt"

FRAME_WIDTH = 640
FRAME_HEIGHT = 480

IMAGE_SIZE = 320

MIN_CONFIDENCE = 0.40

# Center region of camera frame
CENTER_TOLERANCE = 0.15


# ==========================================
# MAIN PROGRAM
# ==========================================

def main():

    print("================================")
    print("    PIDOG PERSON TRACKING")
    print("================================")

    print("Loading YOLO model...")

    yolo = YOLO(MODEL_NAME)

    print("Model loaded.")

    print(f"Opening camera: {CAMERA_DEVICE}")

    cap = cv.VideoCapture(
        CAMERA_DEVICE,
        cv.CAP_V4L2
    )

    if not cap.isOpened():

        print("ERROR: Could not open camera.")

        cap.release()

        return

    cap.set(cv.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    print("Camera opened successfully.")

    print("Diagnostic mode: motors disabled.")

    print("Press Q to quit.")

    # Store previous positions by tracking ID
    previous_positions = {}

    frame_count = 0

    start_time = time.monotonic()

    try:

        while True:

            ret, frame = cap.read()

            if not ret:

                print("ERROR: Failed to capture frame.")

                break

            frame_count += 1

            height, width = frame.shape[:2]

            frame_center = width / 2

            tolerance = width * CENTER_TOLERANCE

            left_boundary = int(
                frame_center - tolerance
            )

            right_boundary = int(
                frame_center + tolerance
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

            for result in results:

                for box in result.boxes:

                    confidence = float(box.conf[0])

                    x1, y1, x2, y2 = map(
                        int,
                        box.xyxy[0]
                    )

                    # Calculate actual bounding
                    # box center position.

                    cx = (x1 + x2) // 2

                    cy = (y1 + y2) // 2

                    area = (x2 - x1) * (y2 - y1)

                    # Obtain persistent tracking ID.

                    track_id = None

                    if box.id is not None:

                        track_id = int(box.id[0])

                    # ==================================
                    # CALCULATE PERSON MOVEMENT
                    # ==================================

                    movement = None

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

                    # ==================================
                    # DETERMINE PERSON DIRECTION
                    # ==================================

                    if cx < left_boundary:

                        direction = "LEFT"

                    elif cx > right_boundary:

                        direction = "RIGHT"

                    else:

                        direction = "CENTER"

                    people.append({

                        "id": track_id,

                        "confidence": confidence,

                        "center_x": cx,

                        "center_y": cy,

                        "direction": direction,

                        "movement": movement,

                        "area": area

                    })

                    # ==================================
                    # DRAW DETECTION
                    # ==================================

                    cv.rectangle(

                        frame,

                        (x1, y1),

                        (x2, y2),

                        (0, 255, 0),

                        2

                    )

                    cv.circle(

                        frame,

                        (cx, cy),

                        5,

                        (0, 0, 255),

                        -1

                    )

                    label = (
                        f"Person {track_id} "
                        f"{confidence:.2f}"
                    )

                    cv.putText(

                        frame,

                        label,

                        (x1, max(y1 - 10, 20)),

                        cv.FONT_HERSHEY_SIMPLEX,

                        0.5,

                        (0, 255, 0),

                        2

                    )

                    cv.putText(

                        frame,

                        direction,

                        (x1, y2 + 20),

                        cv.FONT_HERSHEY_SIMPLEX,

                        0.5,

                        (0, 255, 255),

                        2

                    )

            # Remove old tracking positions.

            previous_positions = {

                track_id: position

                for track_id, position

                in previous_positions.items()

                if track_id in active_ids

            }

            # ==================================
            # DRAW CAMERA ALIGNMENT REGION
            # ==================================

            cv.line(

                frame,

                (left_boundary, 0),

                (left_boundary, height),

                (255, 0, 0),

                2

            )

            cv.line(

                frame,

                (right_boundary, 0),

                (right_boundary, height),

                (255, 0, 0),

                2

            )

            cv.line(

                frame,

                (int(frame_center), 0),

                (int(frame_center), height),

                (0, 255, 255),

                1

            )

            # ==================================
            # SELECT TARGET PERSON
            # ==================================

            if people:

                # Initially select the person
                # with the largest bounding box.

                target = max(

                    people,

                    key=lambda person: person["area"]

                )

                direction = target["direction"]

                cx = target["center_x"]

                # Normalized horizontal error
                # Range approximately -1 to +1.

                error = (

                    cx - frame_center

                ) / frame_center

                if direction == "LEFT":

                    action = "TURN LEFT"

                elif direction == "RIGHT":

                    action = "TURN RIGHT"

                else:

                    action = "CENTERED"

                movement = target["movement"]

                movement_text = (

                    f"{movement:.1f} px"

                    if movement is not None

                    else "N/A"

                )

                print(

                    f"Person ID: {target['id']} | "

                    f"Confidence: "

                    f"{target['confidence']:.2f} | "

                    f"Direction: {direction} | "

                    f"Error: {error:.2f} | "

                    f"Movement: {movement_text} | "

                    f"Action: {action}"

                )

            else:

                action = "NO PERSON - STOP"

                print("No person detected.")

            # ==================================
            # CALCULATE FPS
            # ==================================

            elapsed = time.monotonic() - start_time

            fps = frame_count / max(elapsed, 0.001)

            cv.putText(

                frame,

                f"FPS: {fps:.1f}",

                (10, 25),

                cv.FONT_HERSHEY_SIMPLEX,

                0.6,

                (0, 255, 255),

                2

            )

            cv.putText(

                frame,

                f"People: {len(people)}",

                (10, 50),

                cv.FONT_HERSHEY_SIMPLEX,

                0.6,

                (0, 255, 255),

                2

            )

            cv.putText(

                frame,

                f"Action: {action}",

                (10, height - 15),

                cv.FONT_HERSHEY_SIMPLEX,

                0.6,

                (0, 255, 255),

                2

            )

            # ==================================
            # DISPLAY LIVE CAMERA
            # ==================================

            cv.imshow(

                "PiDog Person Tracking",

                frame

            )

            if cv.waitKey(1) & 0xFF == ord("q"):

                break

    except KeyboardInterrupt:

        print("\nTracking stopped.")

    finally:

        elapsed = time.monotonic() - start_time

        fps = frame_count / max(elapsed, 0.001)

        cap.release()

        cv.destroyAllWindows()

        print("\n================================")
        print("          TEST SUMMARY")
        print("================================")

        print(f"Frames processed: {frame_count}")

        print(f"Elapsed time: {elapsed:.2f} s")

        print(f"Average FPS: {fps:.2f}")

        print("Camera released.")

        print("Program finished.")


if __name__ == "__main__":

    main()
