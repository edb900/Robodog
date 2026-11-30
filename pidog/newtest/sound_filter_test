
#!/usr/bin/env python3

import sounddevice as sd
import numpy as np
import math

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
MATCH_WINDOW = 0.25

# Direction filtering settings
REQUIRED_CLAPS = 3
ANGLE_AGREEMENT = 25
COLLECTION_TIMEOUT = 10

last_clap_time = float("-inf")

clap_queue = Queue()

angle_buffer = []
collection_start = None

valid_count = 0
accepted_count = 0
rejected_count = 0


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

    # Calibration from previous experiments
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


# ==========================================
# ANGLE CONVERSION
# ==========================================

def signed_angle(angle):

    return (angle + 180) % 360 - 180


# ==========================================
# ANGULAR DIFFERENCE
# ==========================================

def angle_difference(angle1, angle2):

    return abs(
        signed_angle(angle1 - angle2)
    )


# ==========================================
# CIRCULAR AVERAGE
# ==========================================

def circular_average(angles):

    radians = [
        math.radians(angle)
        for angle in angles
    ]

    sin_sum = sum(
        math.sin(angle)
        for angle in radians
    )

    cos_sum = sum(
        math.cos(angle)
        for angle in radians
    )

    average = math.degrees(
        math.atan2(sin_sum, cos_sum)
    )

    return average % 360


# ==========================================
# DIRECTION CLASSIFICATION
# ==========================================

def get_direction(angle):

    heading = signed_angle(angle)

    if abs(heading) <= 20:

        return "FRONT"

    elif abs(heading) >= 160:

        return "BACK"

    elif heading > 0:

        return "RIGHT"

    else:

        return "LEFT"


# ==========================================
# THREE-CLAP DIRECTION FILTER
# ==========================================

def filter_angles(angles):

    print("\n================================")
    print("     DIRECTION FILTER")
    print("================================")

    print("Collected angles:")

    for index, angle in enumerate(angles):

        print(
            f"Clap {index + 1}: "
            f"{angle:.1f} degrees"
        )

    best_group = []
    best_spread = float("inf")

    # Compare every pair of angles
    for i in range(len(angles)):

        for j in range(i + 1, len(angles)):

            difference = angle_difference(
                angles[i],
                angles[j]
            )

            if difference <= ANGLE_AGREEMENT:

                group = [
                    angles[i],
                    angles[j]
                ]

                # Check whether the third angle
                # agrees with both selected angles
                for k in range(len(angles)):

                    if k == i or k == j:
                        continue

                    if all(
                        angle_difference(
                            angles[k], value
                        ) <= ANGLE_AGREEMENT
                        for value in group
                    ):

                        group.append(angles[k])

                # Calculate maximum angular spread
                spread = max(
                    angle_difference(a, b)
                    for a in group
                    for b in group
                )

                # Prefer more agreeing readings
                # If equal, prefer smaller spread
                if (
                    len(group) > len(best_group)
                    or (
                        len(group) == len(best_group)
                        and spread < best_spread
                    )
                ):

                    best_group = group
                    best_spread = spread

    # At least two readings must agree
    if len(best_group) < 2:

        print("\nDIRECTION REJECTED")
        print("No two readings agree.")

        return None

    # Calculate final sound direction
    final_angle = circular_average(best_group)

    final_heading = signed_angle(final_angle)

    print("\nAccepted angles:")

    for angle in best_group:

        print(f"  {angle:.1f} degrees")

    print(
        f"Agreement: "
        f"{len(best_group)}/{len(angles)}"
    )

    print(
        f"Angular spread: "
        f"{best_spread:.1f} degrees"
    )

    print("\nDIRECTION ACCEPTED")

    print(
        f"Final angle: "
        f"{final_angle:.1f} degrees"
    )

    print(
        f"Final heading: "
        f"{final_heading:.1f} degrees"
    )

    print(
        f"Direction: "
        f"{get_direction(final_angle)}"
    )

    return final_angle


# ==========================================
# MAIN PROGRAM
# ==========================================

try:

    print("\n================================")
    print("     PiDog Sound Filter Test")
    print("================================")

    print("Clap three times from one location.")
    print("Wait about one second between claps.")
    print("Press Ctrl+C to stop.\n")

    pending_clap = None
    last_direction = None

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

            # Read direction sensor
            if ears.isdetected():

                direction_time = monotonic()
                raw_angle = ears.read()

                if 0 <= raw_angle < 360:

                    last_direction = (
                        direction_time,
                        raw_angle
                    )

            # Read USB microphone event
            try:

                pending_clap = clap_queue.get_nowait()

            except Empty:

                pass

            now = monotonic()

            # Reset incomplete clap collection
            if collection_start is not None:

                if (
                    now - collection_start
                    > COLLECTION_TIMEOUT
                ):

                    print("\nCollection timed out.")
                    print("Please clap three times again.")

                    angle_buffer.clear()
                    collection_start = None

            # Match USB and direction detections
            if (
                pending_clap is not None
                and last_direction is not None
            ):

                clap_time, rms, peak = pending_clap

                direction_time, raw_angle = (
                    last_direction
                )

                difference = abs(
                    clap_time - direction_time
                )

                if difference <= MATCH_WINDOW:

                    valid_count += 1

                    angle = calibrate_angle(
                        raw_angle
                    )

                    heading = signed_angle(angle)

                    if not angle_buffer:

                        collection_start = now

                    angle_buffer.append(angle)

                    print("\n----------------------------")

                    print(
                        f"VALID CLAP #{valid_count}"
                    )

                    print(f"RMS: {rms:.5f}")
                    print(f"Peak: {peak:.5f}")

                    print(
                        f"Raw angle: "
                        f"{raw_angle} degrees"
                    )

                    print(
                        f"Corrected angle: "
                        f"{angle:.1f} degrees"
                    )

                    print(
                        f"Heading: "
                        f"{heading:.1f} degrees"
                    )

                    print(
                        f"Direction: "
                        f"{get_direction(angle)}"
                    )

                    print(
                        f"Collected: "
                        f"{len(angle_buffer)}/"
                        f"{REQUIRED_CLAPS}"
                    )

                    # Clear matched events
                    pending_clap = None
                    last_direction = None

                    # Process three validated claps
                    if (
                        len(angle_buffer)
                        >= REQUIRED_CLAPS
                    ):

                        result = filter_angles(
                            angle_buffer
                        )

                        if result is not None:

                            accepted_count += 1

                        else:

                            rejected_count += 1

                        angle_buffer.clear()
                        collection_start = None

                        print("\n============================")
                        print("Waiting for new set of claps.")
                        print("============================")

            # Remove expired microphone event
            if pending_clap is not None:

                if (
                    now - pending_clap[0]
                    > MATCH_WINDOW
                ):

                    print(
                        "USB sound detected, "
                        "but no matching direction."
                    )

                    pending_clap = None

            # Remove expired direction event
            if last_direction is not None:

                if (
                    now - last_direction[0]
                    > MATCH_WINDOW
                ):

                    last_direction = None

            sleep(0.01)


# ==========================================
# SHUTDOWN
# ==========================================

except KeyboardInterrupt:

    print("\nSound filter test stopped.")

    print(f"Valid claps: {valid_count}")
    print(f"Accepted groups: {accepted_count}")
    print(f"Rejected groups: {rejected_count}")

finally:

    ears.close()
