
#!/usr/bin/env python3

import sounddevice as sd
import numpy as np

from pidog.sound_direction import SoundDirection
from time import sleep, monotonic
from queue import Queue, Empty

# ==========================================
# CONFIGURATION
# ==========================================

MIC_NAME = "USB PnP Sound Device"
BLOCK_SIZE = 1024

RMS_THRESHOLD = 0.05
PEAK_THRESHOLD = 0.15

CLAP_COOLDOWN = 0.5
MATCH_WINDOW = 0.4

last_clap_time = float("-inf")

clap_queue = Queue()

valid_count = 0

# ==========================================
# FIND USB MICROPHONE
# ==========================================

device_index = None

for index, device in enumerate(sd.query_devices()):

    if (
        MIC_NAME in device["name"]
        and device["max_input_channels"] > 0
    ):
        device_index = index
        break

if device_index is None:
    raise RuntimeError("USB microphone not found.")

device_info = sd.query_devices(device_index)

SAMPLE_RATE = int(
    device_info["default_samplerate"]
)

print("USB microphone detected.")
print(f"Device: {device_info['name']}")
print(f"Sample rate: {SAMPLE_RATE} Hz")

# ==========================================
# INITIALIZE SOUND DIRECTION SENSOR
# ==========================================

ears = SoundDirection()

print("Sound direction sensor initialized.")

# ==========================================
# USB MICROPHONE CALLBACK
# ==========================================

def audio_callback(indata, frames, time, status):

    global last_clap_time

    if status:
        return

    rms = float(
        np.sqrt(np.mean(indata ** 2))
    )

    peak = float(
        np.max(np.abs(indata))
    )

    now = monotonic()

    # Validate possible clap
    if (
        rms >= RMS_THRESHOLD
        and peak >= PEAK_THRESHOLD
        and now - last_clap_time >= CLAP_COOLDOWN
    ):

        last_clap_time = now

        clap_queue.put((now, rms, peak))


# ==========================================
# ANGLE CALIBRATION
# ==========================================

def calibrate_angle(raw_angle):

    # Calibration based on previous tests
    raw_points = [-8, 64, 142, 251, 352]

    corrected_points = [0, 90, 180, 270, 360]

    angle = raw_angle

    if angle > 352:
        angle -= 360

    corrected = np.interp(
        angle,
        raw_points,
        corrected_points
    )

    return float(corrected % 360)


def signed_angle(angle):

    return (angle + 180) % 360 - 180


def get_direction(angle):

    if abs(angle) <= 20:
        return "FRONT"

    elif abs(angle) >= 160:
        return "BACK"

    elif angle > 0:
        return "RIGHT"

    else:
        return "LEFT"


# ==========================================
# MAIN PROGRAM
# ==========================================

try:

    print("\n================================")
    print("     PiDog Sound Fusion Test")
    print("================================")

    print("USB microphone + direction sensor")
    print("Waiting for clap...")
    print("Press Ctrl+C to stop.\n")

    last_direction = None
    pending_clap = None

    ears.busy_reset()

    with sd.InputStream(
        device=device_index,
        channels=1,
        samplerate=SAMPLE_RATE,
        blocksize=BLOCK_SIZE,
        dtype="float32",
        callback=audio_callback
    ):

        while True:

            # ------------------------------
            # Read direction sensor
            # ------------------------------

            if ears.isdetected():

                detected_time = monotonic()

                raw_angle = ears.read()

                if 0 <= raw_angle < 360:

                    last_direction = (
                        detected_time,
                        raw_angle
                    )

            # ------------------------------
            # Read USB microphone events
            # ------------------------------

            try:

                pending_clap = clap_queue.get_nowait()

            except Empty:

                pass

            now = monotonic()

            # ------------------------------
            # Match both sensors
            # ------------------------------

            if (
                pending_clap is not None
                and last_direction is not None
            ):

                clap_time, rms, peak = pending_clap

                direction_time, raw_angle = last_direction

                time_difference = abs(
                    clap_time - direction_time
                )

                if time_difference <= MATCH_WINDOW:

                    valid_count += 1

                    corrected_angle = calibrate_angle(
                        raw_angle
                    )

                    heading = signed_angle(
                        corrected_angle
                    )

                    direction = get_direction(
                        heading
                    )

                    print("\n================================")
                    print(f"VALID CLAP #{valid_count}")
                    print("================================")

                    print(f"RMS: {rms:.5f}")
                    print(f"Peak: {peak:.5f}")

                    print(
                        f"Raw angle: "
                        f"{raw_angle} degrees"
                    )

                    print(
                        f"Corrected angle: "
                        f"{corrected_angle:.1f} degrees"
                    )

                    print(
                        f"Heading: "
                        f"{heading:.1f} degrees"
                    )

                    print(f"Direction: {direction}")

                    print(
                        f"Sensor timing difference: "
                        f"{time_difference:.3f} seconds"
                    )

                    print("\nWaiting for next clap...")

                    # Prevent reusing the same detection
                    pending_clap = None
                    last_direction = None

            # ------------------------------
            # Remove expired detections
            # ------------------------------

            if pending_clap is not None:

                if now - pending_clap[0] > MATCH_WINDOW:

                    print(
                        "USB sound detected, "
                        "but no matching direction."
                    )

                    pending_clap = None

            if last_direction is not None:

                if now - last_direction[0] > MATCH_WINDOW:

                    last_direction = None

            sleep(0.01)


# ==========================================
# SHUTDOWN
# ==========================================

except KeyboardInterrupt:

    print("\nSound fusion test stopped.")

    print(f"Total valid claps: {valid_count}")

finally:

    ears.close()
