
#!/usr/bin/env python3

import cv2
from time import sleep


# ==========================================
# CAMERA CONFIGURATION
# ==========================================

CAMERA_DEVICE = "/dev/video0"

FRAME_WIDTH = 640
FRAME_HEIGHT = 480
FPS = 30


# ==========================================
# INITIALIZE CAMERA
# ==========================================

def main():

    print("================================")
    print("       PIDOG CAMERA TEST")
    print("================================")

    print(f"Opening camera: {CAMERA_DEVICE}")

    camera = cv2.VideoCapture(
        CAMERA_DEVICE,
        cv2.CAP_V4L2
    )

    if not camera.isOpened():

        print("ERROR: Unable to open camera.")

        camera.release()

        return

    camera.set(
        cv2.CAP_PROP_FRAME_WIDTH,
        FRAME_WIDTH
    )

    camera.set(
        cv2.CAP_PROP_FRAME_HEIGHT,
        FRAME_HEIGHT
    )

    camera.set(
        cv2.CAP_PROP_FPS,
        FPS
    )

    sleep(1)

    print("Camera opened successfully.")

    print(
        "Actual width:",
        camera.get(cv2.CAP_PROP_FRAME_WIDTH)
    )

    print(
        "Actual height:",
        camera.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    print(
        "Actual FPS:",
        camera.get(cv2.CAP_PROP_FPS)
    )

    print("\nPress Q to quit.")
    print("Press S to save an image.")

    try:

        while True:

            success, frame = camera.read()

            if not success:

                print("ERROR: Unable to capture frame.")

                break

            cv2.putText(
                frame,
                "PiDog Camera Test",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            cv2.imshow(
                "PiDog Camera",
                frame
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):

                break

            elif key == ord("s"):

                cv2.imwrite(
                    "camera_test.jpg",
                    frame
                )

                print(
                    "Image saved: camera_test.jpg"
                )

    except KeyboardInterrupt:

        print("\nCamera test stopped.")

    finally:

        camera.release()

        cv2.destroyAllWindows()

        print("Camera released.")

        print("Program finished.")


if __name__ == "__main__":

    main()
