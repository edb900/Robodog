#!/usr/bin/env python3

from pidog import Pidog
from time import sleep, monotonic
import math

# ==========================================
# CONFIGURATION
# ==========================================

STAND_SPEED = 50
TURN_SPEED = 98
HEAD_SPEED = 60

GYRO_AXIS = 0
GYRO_SIGN = 1
GYRO_LSB_PER_DPS = 16.4

ANGLE_TOLERANCE = 10
MAX_TURN_CYCLES = 15
TURN_TIMEOUT = 10

# ==========================================
# INITIALIZE PIDOG
# ==========================================

my_dog = None


# ==========================================
# STANDING POSITION
# ==========================================

def stand_robot():

    print("Setting standing position...")

    # Stop previous body movements
    my_dog.body_stop()

    # Reset head position using original demo
    my_dog.head_move_raw(
        [[0, 0, 0]],
        immediately=False,
        speed=HEAD_SPEED
    )

    # Stand using original demonstration settings
    my_dog.do_action(
        "stand",
        step_count=1,
        speed=STAND_SPEED,
        pitch_comp=0
    )

    my_dog.wait_all_done()

    sleep(2)

    print("Standing position ready.")


# ==========================================
# READ GYROSCOPE
# ==========================================

def read_gyro():

    raw = float(my_dog.gyroData[GYRO_AXIS])

    # Convert raw values to degrees per second
    return raw / GYRO_LSB_PER_DPS


# ==========================================
# CALIBRATE GYROSCOPE
# ==========================================

def calibrate_gyro():

    print("\nCalibrating IMU...")
    print("Keep the robot stationary.")

    samples = []

    for _ in range(100):

        samples.append(read_gyro())
        sleep(0.02)

    bias = sum(samples) / len(samples)

    print(f"Gyroscope bias: {bias:.3f} deg/s")
    print("Calibration completed.")

    return bias


# ==========================================
# MEASURE ONE TURNING CYCLE
# ==========================================

def turn_once(direction, bias):

    if direction > 0:

        action = "turn_right"

    else:

        action = "turn_left"

    print(f"Executing: {action}")

    rotation = 0.0

    previous_time = monotonic()
    start_time = previous_time

    # Use original demonstration movement
    my_dog.do_action(
        action,
        step_count=1,
        speed=TURN_SPEED,
        pitch_comp=0
    )

    # Measure rotation during movement
    while True:

        now = monotonic()

        dt = now - previous_time
        previous_time = now

        rate = (read_gyro() - bias) * GYRO_SIGN

        rotation += rate * dt

        # Check timeout
        if now - start_time > TURN_TIMEOUT:

            my_dog.body_stop()
            raise RuntimeError("Turning timed out")

        # Check whether movement is complete
        if my_dog.is_legs_done():

            break

        sleep(0.01)

    my_dog.wait_all_done()

    # Measure remaining rotation
    # while the robot settles
    settle_start = monotonic()

    while monotonic() - settle_start < 0.3:

        now = monotonic()

        dt = now - previous_time
        previous_time = now

        rate = (read_gyro() - bias) * GYRO_SIGN

        rotation += rate * dt

        sleep(0.01)

    return rotation


# ==========================================
# AUTOMATIC ROTATION CONTROLLER
# ==========================================

def rotate_to_angle(target, bias):

    total_rotation = 0.0

    print("\n================================")
    print(f"Target rotation: {target:.1f} degrees")
    print("================================")

    for cycle in range(MAX_TURN_CYCLES + 1):

        # Calculate remaining heading error
        error = target - total_rotation

        print(f"\nRemaining angle: {error:.1f}")

        # Check if target has been reached
        if abs(error) <= ANGLE_TOLERANCE:

            print("\nTarget angle reached!")

            print(
                f"Final rotation: "
                f"{total_rotation:.1f} degrees"
            )

            print(
                f"Final error: "
                f"{error:.1f} degrees"
            )

            return total_rotation

        # Prevent endless turning
        if cycle == MAX_TURN_CYCLES:

            break

        # Determine rotation direction
        direction = 1 if error > 0 else -1

        print(
            f"Turn cycle: "
            f"{cycle + 1}/{MAX_TURN_CYCLES}"
        )

        # Perform and measure rotation
        measured = turn_once(direction, bias)

        print(
            f"Measured rotation: "
            f"{measured:.1f} degrees"
        )

        # Validate IMU measurement
        if not math.isfinite(measured):

            print("Invalid IMU measurement.")
            my_dog.body_stop()

            return False

        # Check minimum rotation
        if abs(measured) < 2:

            print("Insufficient rotation.")
            my_dog.body_stop()

            return False

        # Verify turning direction
        if measured * direction <= 0:

            print("Incorrect rotation direction.")
            my_dog.body_stop()

            return False

        # Update total rotation
        total_rotation += measured

        print(
            f"Total rotation: "
            f"{total_rotation:.1f} degrees"
        )

    print("\nMaximum turning cycles reached.")

    my_dog.body_stop()

    return False


# ==========================================
# SINGLE-CLAP SOUND NAVIGATION
# ==========================================
import sounddevice as sd
import numpy as np
from queue import SimpleQueue, Empty
from pidog.sound_direction import SoundDirection

MIC_NAME = "USB PnP Sound Device"
RMS_THRESHOLD = 0.05
PEAK_THRESHOLD = 0.15
MATCH_WINDOW = 0.25
CLAP_COOLDOWN = 0.5
FRONT_TOLERANCE = 20
SETTLE_TIME = 1.5


def signed(angle):
    return (angle + 180) % 360 - 180


def calibrated(raw):
    if raw > 352:
        raw -= 360
    return signed(float(np.interp(raw, [-8, 64, 142, 251, 352],
                                  [0, 90, 180, 270, 360])))


def find_mic():
    for i, info in enumerate(sd.query_devices()):
        if MIC_NAME in info['name'] and info['max_input_channels'] > 0:
            rate = int(info['default_samplerate'])
            print(f"Microphone: {info['name']}, {rate} Hz")
            return i, rate
    raise RuntimeError('USB microphone not found')


def listen_one(ears, device, rate):
    # Open a fresh stream only while stationary.
    events = SimpleQueue()
    last_clap = float('-inf')

    def callback(indata, frames, time_info, status):
        nonlocal last_clap
        if status:
            return
        now = monotonic()
        rms = float(np.sqrt(np.mean(indata ** 2)))
        peak = float(np.max(np.abs(indata)))
        if rms >= RMS_THRESHOLD and peak >= PEAK_THRESHOLD and now - last_clap >= CLAP_COOLDOWN:
            last_clap = now
            events.put((now, rms, peak))

    ears.busy_reset()
    audio = direction = None
    with sd.InputStream(device=device, samplerate=rate, channels=1,
                        blocksize=1024, dtype='float32', callback=callback):
        print('\nREADY: clap once. Wait for READY again before clapping.', flush=True)
        while True:
            if ears.isdetected():
                stamp = monotonic()
                raw = ears.read()
                if 0 <= raw < 360:
                    direction = (stamp, raw)
            try:
                audio = events.get_nowait()
            except Empty:
                pass
            now = monotonic()
            if audio is not None and direction is not None:
                difference = abs(audio[0] - direction[0])
                if difference <= MATCH_WINDOW and now - min(audio[0], direction[0]) <= MATCH_WINDOW + 0.03:
                    angle = calibrated(direction[1])
                    print(f'VALID CLAP: RMS={audio[1]:.5f}, peak={audio[2]:.5f}')
                    print(f'Raw angle: {direction[1]} deg; heading: {angle:.1f} deg')
                    print(f'Sensor timing difference: {difference:.3f} s', flush=True)
                    return angle
            if audio is not None and now - audio[0] > MATCH_WINDOW:
                print('USB sound detected, but no matching direction. Clap again.', flush=True)
                audio = None
            if direction is not None and now - direction[0] > MATCH_WINDOW:
                direction = None
            sleep(0.01)


def move(target):
    # Preserve the tested gait, speed and IMU feedback controller.
    bias = calibrate_gyro()
    measured = rotate_to_angle(target, bias)
    if measured is False:
        raise RuntimeError('Rotation unsuccessful; stopping navigation')
    my_dog.body_stop()
    sleep(SETTLE_TIME)
    return measured


def navigate(ears, device, rate):
    print('Single-clap navigation. Turning only; Ctrl+C to stop.')
    while True:
        target = listen_one(ears, device, rate)
        # Audio stream is closed here, so motor noise cannot queue commands.
        if abs(target) <= FRONT_TOLERANCE:
            print('Sensor reports FRONT. No rotation. Clap again to verify.')
            sleep(CLAP_COOLDOWN)
            continue
        print(f'Turning {"RIGHT" if target > 0 else "LEFT"} {abs(target):.1f} deg.')
        measured = move(target)
        print(f'Measured rotation: {measured:.1f} deg. Waiting for a new clap.')
        # listen_one creates a fresh queue and resets the direction sensor.


def main():
    global my_dog
    device, rate = find_mic()
    ears = None
    try:
        my_dog = Pidog()
        sleep(0.5)
        # Reuse the PiDog-owned sensor rather than claiming GPIO twice.
        ears = next((v for v in vars(my_dog).values()
                     if isinstance(v, SoundDirection)), None)
        if ears is None:
            raise RuntimeError('Could not locate PiDog sound sensor; inspect PiDog attributes before proceeding')
        stand_robot()
        input('Check legs and clear the area. Press Enter to begin...')
        navigate(ears, device, rate)
    except KeyboardInterrupt:
        print('Stopping robot...')
    finally:
        if my_dog is not None:
            my_dog.body_stop()
            my_dog.close()


if __name__ == '__main__':
    main()
