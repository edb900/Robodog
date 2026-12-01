#!/usr/bin/env python3

import json
import queue
import numpy as np
import sounddevice as sd

from pathlib import Path
from time import sleep, monotonic
from math import gcd
from collections import deque
from scipy.signal import resample_poly

from vosk import Model, KaldiRecognizer, SetLogLevel

from pidog import Pidog
from pidog.sound_direction import SoundDirection


# ==========================================
# CONFIGURATION
# ==========================================

MIC_NAME = "USB PnP Sound Device"

MODEL_PATH = (
    Path(__file__).resolve().parent
    / "models"
    / "vosk-model-small-en-us-0.15"
)

VOSK_RATE = 16000
BLOCK_DURATION = 0.1

# Keep recent sensor detections for matching
# with the recognized speech.
DIRECTION_HISTORY_TIME = 5.0

MIN_CONFIDENCE = 0.75

COMMANDS = [
    "come here",
    "come to me",
    "sit",
    "stand",
    "hello",
    "good boy",
    "[unk]"
]

audio_queue = queue.Queue(maxsize=30)

direction_history = deque(maxlen=100)

audio_fault = False

my_dog = None
ears = None


# ==========================================
# FIND USB MICROPHONE
# ==========================================

def find_microphone():

    for index, device in enumerate(sd.query_devices()):

        if (
            MIC_NAME.lower() in device["name"].lower()
            and device["max_input_channels"] > 0
        ):

            rate = int(device["default_samplerate"])

            print(f"Microphone: {device['name']}")
            print(f"Sample rate: {rate} Hz")

            return index, rate

    raise RuntimeError("USB microphone not found.")


# ==========================================
# AUDIO CALLBACK
# ==========================================

def audio_callback(indata, frames, time_info, status):

    global audio_fault

    if status.input_overflow:
        audio_fault = True

    try:

        audio_queue.put_nowait(
            (monotonic(), bytes(indata))
        )

    except queue.Full:

        audio_fault = True


# ==========================================
# AUDIO RESAMPLING
# ==========================================

def resample_audio(data, input_rate):

    if input_rate == VOSK_RATE:
        return data

    samples = np.frombuffer(
        data,
        dtype=np.int16
    ).astype(np.float32)

    divisor = gcd(input_rate, VOSK_RATE)

    samples = resample_poly(
        samples,
        VOSK_RATE // divisor,
        input_rate // divisor
    )

    return np.clip(
        samples,
        -32768,
        32767
    ).astype(np.int16).tobytes()


# ==========================================
# SOUND DIRECTION CALIBRATION
# ==========================================

def calibrated_angle(raw):

    if raw > 352:
        raw -= 360

    corrected = float(
        np.interp(
            raw,
            [-8, 64, 142, 251, 352],
            [0, 90, 180, 270, 360]
        )
    )

    return (corrected + 180) % 360 - 180


# ==========================================
# CLASSIFY DIRECTION
# ==========================================

def direction_label(angle):

    if abs(angle) <= 25:
        return "FRONT"

    if abs(angle) >= 135:
        return "BACK"

    if angle > 0:
        return "RIGHT"

    return "LEFT"


# ==========================================
# INITIALIZE ROBOT
# ==========================================

def initialize_robot():

    global my_dog
    global ears

    print("\nInitializing PiDog...")

    my_dog = Pidog()

    sleep(0.5)

    # Reuse the existing sound direction sensor.
    ears = next(
        (
            sensor
            for sensor in vars(my_dog).values()
            if isinstance(sensor, SoundDirection)
        ),
        None
    )

    if ears is None:

        raise RuntimeError(
            "Sound direction sensor not found."
        )

    my_dog.body_stop()

    ears.busy_reset()

    print("Sound direction sensor connected.")

    print("Diagnostic mode: no commanded walking or turning.")


# ==========================================
# CHECK SOUND DIRECTION SENSOR
# ==========================================

def check_direction():

    if not ears.isdetected():
        return

    timestamp = monotonic()

    raw = ears.read()

    if raw is None:
        return

    if not 0 <= raw < 360:
        return

    angle = calibrated_angle(raw)

    direction_history.append(
        (timestamp, raw, angle)
    )

    print(
        f"SOUND DETECTED | "
        f"Raw={raw} | "
        f"Angle={angle:.1f} deg | "
        f"{direction_label(angle)}",
        flush=True
    )


# ==========================================
# REMOVE OLD SENSOR DETECTIONS
# ==========================================

def remove_old_directions():

    now = monotonic()

    while direction_history:

        age = now - direction_history[0][0]

        if age <= DIRECTION_HISTORY_TIME:
            break

        direction_history.popleft()


# ==========================================
# PROCESS RECOGNIZED SPEECH
# ==========================================

def process_speech(result):

    text = result.get(
        "text", ""
    ).strip().lower()

    if not text:
        return False, False

    words = result.get("result", [])

    confidence_values = [
        word["conf"]
        for word in words
        if "conf" in word
    ]

    confidence = (
        min(confidence_values)
        if confidence_values
        else 0.0
    )

    print("\n================================")
    print("VOICE RECOGNITION RESULT")
    print("================================")

    print(f"Recognized speech: {text}")
    print(f"Minimum confidence: {confidence:.2f}")

    if (
        text not in COMMANDS
        or "[unk]" in text
        or confidence < MIN_CONFIDENCE
    ):

        print("Voice command not accepted.")

        direction_history.clear()

        return False, False

    remove_old_directions()

    if not direction_history:

        print("VOICE RECOGNITION: SUCCESS")
        print("SOUND DIRECTION: NOT DETECTED")

        print(
            "The microphone heard your voice, "
            "but the direction sensor did not."
        )

        return True, False

    print("VOICE RECOGNITION: SUCCESS")

    print(
        f"Recent direction detections: "
        f"{len(direction_history)}"
    )

    for timestamp, raw, angle in direction_history:

        age = monotonic() - timestamp

        print(
            f"  Raw={raw}, "
            f"Angle={angle:.1f} deg, "
            f"{direction_label(angle)}, "
            f"Age={age:.2f}s"
        )

    # Use the most recent direction as a
    # diagnostic candidate only.
    # This does not prove it came from the speaker.

    timestamp, raw, angle = direction_history[-1]

    print(
        f"Candidate direction: {angle:.1f} degrees"
    )

    print(
        f"Candidate heading: {direction_label(angle)}"
    )

    print("SOUND DIRECTION: CANDIDATE FOUND")

    direction_history.clear()

    return True, True


# ==========================================
# MAIN PROGRAM
# ==========================================

def main():

    global audio_fault

    print("================================")
    print("    PIDOG VOICE DIRECTION TEST")
    print("================================")

    voice_successes = 0
    direction_candidates = 0

    SetLogLevel(-1)

    if not MODEL_PATH.is_dir():

        print("Vosk model not found.")
        print(MODEL_PATH)

        return

    try:

        device, rate = find_microphone()

        print("Loading Vosk model...")

        model = Model(str(MODEL_PATH))

        recognizer = KaldiRecognizer(
            model,
            VOSK_RATE,
            json.dumps(COMMANDS)
        )

        recognizer.SetWords(True)

        print("Model loaded.")

        initialize_robot()

        input(
            "\nKeep PiDog stationary and "
            "press Enter to begin..."
        )

        ears.busy_reset()

        print("\nSay 'Come here' from different directions.")

        print("Do not clap during this test.")

        print("Press Ctrl+C to finish.\n")

        with sd.RawInputStream(

            device=device,
            samplerate=rate,
            blocksize=int(rate * BLOCK_DURATION),
            dtype="int16",
            channels=1,
            latency=0.2,
            callback=audio_callback

        ):

            print("Listening...", flush=True)

            while True:

                # Poll the direction sensor
                # alongside voice recognition.

                check_direction()

                remove_old_directions()

                if audio_fault:

                    print(
                        "Audio interruption. "
                        "Restarting recognition."
                    )

                    recognizer.Reset()

                    direction_history.clear()

                    while True:

                        try:
                            audio_queue.get_nowait()

                        except queue.Empty:
                            break

                    audio_fault = False

                    continue

                try:

                    timestamp, data = audio_queue.get(
                        timeout=0.01
                    )

                except queue.Empty:

                    continue

                data = resample_audio(data, rate)

                if recognizer.AcceptWaveform(data):

                    result = json.loads(
                        recognizer.Result()
                    )

                    if audio_fault:
                        continue

                    recognized, candidate = (
                        process_speech(result)
                    )

                    if recognized:

                        voice_successes += 1

                    if candidate:

                        direction_candidates += 1

                    print("\nListening...", flush=True)

    except KeyboardInterrupt:

        print("\nTest stopped.")

    finally:

        print("\n================================")
        print("         TEST SUMMARY")
        print("================================")

        print(
            f"Accepted voice commands: "
            f"{voice_successes}"
        )

        print(
            f"Commands with direction candidates: "
            f"{direction_candidates}"
        )

        if voice_successes > 0:

            percentage = (
                direction_candidates
                / voice_successes
                * 100
            )

            print(
                f"Direction candidate availability: "
                f"{percentage:.1f}%"
            )

        if my_dog is not None:

            my_dog.body_stop()

            my_dog.close()

        print("Program finished.")


if __name__ == "__main__":

    main()