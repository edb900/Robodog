
#!/usr/bin/env python3

import json
import queue
import threading
import numpy as np
import sounddevice as sd

from pathlib import Path
from time import sleep, monotonic
from statistics import mean
from math import gcd

from scipy.signal import resample_poly

from vosk import Model, KaldiRecognizer, SetLogLevel
from pidog import Pidog
from pidog.preset_actions import hand_shake


# ==========================================
# CONFIGURATION
# ==========================================

MIC_NAME = "USB PnP Sound Device"

BASE_DIR = Path(__file__).resolve().parent

MODEL_NAME = "vosk-model-small-en-us-0.15"

MODEL_PATH = BASE_DIR / "models" / MODEL_NAME

# Audio configuration
VOSK_RATE = 16000
BLOCK_DURATION = 0.1
AUDIO_QUEUE_SIZE = 20

MIN_CONFIDENCE = 0.75

# Microphone stabilization
MIC_WARMUP_TIME = 0.5

# Robot movement speeds
STAND_SPEED = 50
SIT_SPEED = 50
LIE_SPEED = 50

TAIL_SPEED = 80
TAIL_STEPS = 3

SETTLE_TIME = 1.5

# Enable physical robot movements
ENABLE_MOVEMENT = True


# ==========================================
# GLOBAL VARIABLES
# ==========================================

my_dog = None

current_posture = "unknown"

audio_queue = queue.Queue(
    maxsize=AUDIO_QUEUE_SIZE
)

accept_audio = threading.Event()

queue_overflow = threading.Event()


# ==========================================
# SUPPORTED VOICE COMMANDS
# ==========================================

COMMANDS = {

    "sit": "SIT",
    "sit down": "SIT",

    "stand": "STAND",
    "stand up": "STAND",

    "lie down": "LIE_DOWN",
    "lay down": "LIE_DOWN",

    "shake": "SHAKE",
    "shake paw": "SHAKE",
    "shake hand": "SHAKE",
    "shake hands": "SHAKE",
    "shake my hand": "SHAKE",

    "paw": "SHAKE",
    "give me your paw": "SHAKE",
    "give me your hand": "SHAKE",

    "good boy": "WAG_TAIL",
    "wag tail": "WAG_TAIL",
    "wag your tail": "WAG_TAIL",

    "bark": "BARK",

    "stay": "STAY",
    "stay here": "STAY",

    "stop": "STOP",
    "stop moving": "STOP",

    "turn left": "TURN_LEFT",
    "turn right": "TURN_RIGHT",

    "come here": "COME_HERE",
    "come to me": "COME_HERE"

}


# ==========================================
# FIND USB MICROPHONE
# ==========================================

def find_microphone():

    devices = sd.query_devices()

    for index, device in enumerate(devices):

        if (
            MIC_NAME.lower()
            in device["name"].lower()
            and device["max_input_channels"] > 0
        ):

            rate = int(
                device["default_samplerate"]
            )

            print(f"Microphone: {device['name']}")
            print(f"Device index: {index}")
            print(f"Microphone rate: {rate} Hz")
            print(f"Vosk rate: {VOSK_RATE} Hz")

            return index, rate

    raise RuntimeError(
        "USB microphone not found."
    )


# ==========================================
# CLEAR OLD AUDIO DATA
# ==========================================

def clear_audio_queue():

    while True:

        try:

            audio_queue.get_nowait()

        except queue.Empty:

            break


# ==========================================
# AUDIO CALLBACK
# ==========================================

def audio_callback(
    indata, frames, time_info, status
):

    if not accept_audio.is_set():

        return

    # Store audio and its interruption status
    # together to preserve their order.
    packet = (
        bytes(indata),
        bool(status.input_overflow)
    )

    try:

        audio_queue.put_nowait(packet)

    except queue.Full:

        queue_overflow.set()


# ==========================================
# RESAMPLE AUDIO
# ==========================================

def resample_audio(data, input_rate):

    # No conversion required if the microphone
    # already supports the Vosk sample rate.
    if input_rate == VOSK_RATE:

        return data

    # Convert raw microphone bytes to samples
    samples = np.frombuffer(
        data,
        dtype=np.int16
    ).astype(np.float32)

    # Calculate resampling ratio
    divisor = gcd(input_rate, VOSK_RATE)

    up = VOSK_RATE // divisor

    down = input_rate // divisor

    # Convert native microphone rate to 16 kHz
    samples = resample_poly(
        samples,
        up,
        down
    )

    # Prevent integer overflow
    samples = np.clip(
        samples,
        -32768,
        32767
    )

    return samples.astype(
        np.int16
    ).tobytes()


# ==========================================
# INITIALIZE PIDOG
# ==========================================

def initialize_robot():

    global my_dog
    global current_posture

    print("\nInitializing PiDog...")

    my_dog = Pidog()

    print("Setting standing position...")

    my_dog.body_stop()

    my_dog.head_move_raw(
        [[0, 0, 0]],
        immediately=False,
        speed=60
    )

    my_dog.do_action(
        "stand",
        step_count=1,
        speed=STAND_SPEED,
        pitch_comp=0
    )

    my_dog.wait_all_done()

    sleep(2)

    current_posture = "standing"

    print("Standing position ready.")

    input(
        "Check robot posture and clear the area. "
        "Press Enter to begin..."
    )


# ==========================================
# STAND
# ==========================================

def stand():

    global current_posture

    if current_posture == "standing":

        print("PiDog is already standing.")

        return

    print("Standing up...")

    my_dog.do_action(
        "stand",
        step_count=1,
        speed=STAND_SPEED
    )

    my_dog.wait_all_done()

    current_posture = "standing"


# ==========================================
# SIT
# ==========================================

def sit():

    global current_posture

    if current_posture == "sitting":

        print("PiDog is already sitting.")

        return

    print("Sitting down...")

    my_dog.do_action(
        "sit",
        step_count=1,
        speed=SIT_SPEED
    )

    my_dog.wait_all_done()

    current_posture = "sitting"


# ==========================================
# LIE DOWN
# ==========================================

def lie_down():

    global current_posture

    if current_posture == "lying":

        print("PiDog is already lying down.")

        return

    print("Lying down...")

    my_dog.do_action(
        "lie",
        step_count=1,
        speed=LIE_SPEED
    )

    my_dog.wait_all_done()

    current_posture = "lying"


# ==========================================
# SHAKE PAW
# ==========================================

def shake_paw():

    global current_posture

    print("Preparing to shake paw...")

    # Make sure PiDog is sitting
    # before starting the hand shake.
    if current_posture != "sitting":

        sit()

        sleep(0.5)

    print("Shaking paw...")

    hand_shake(my_dog)

    my_dog.wait_all_done()

    print("Returning to sitting position...")

    my_dog.do_action(
        "sit",
        step_count=1,
        speed=SIT_SPEED
    )

    my_dog.wait_all_done()

    current_posture = "sitting"


# ==========================================
# WAG TAIL
# ==========================================

def wag_tail():

    print("Wagging tail...")

    my_dog.do_action(
        "wag_tail",
        step_count=TAIL_STEPS,
        speed=TAIL_SPEED
    )

    my_dog.wait_all_done()


# ==========================================
# BARK
# ==========================================

def bark():

    print("Barking...")

    my_dog.speak("single_bark_1")

    sleep(1)


# ==========================================
# STOP MOVEMENT
# ==========================================

def stop_robot():

    print("Stopping movement...")

    my_dog.body_stop()


# ==========================================
# EXECUTE VOICE COMMAND
# ==========================================

def execute_command(command):

    print("\n================================")
    print(f"EXECUTING COMMAND: {command}")
    print("================================")

    if not ENABLE_MOVEMENT:

        print("Movement disabled. Test mode only.")

        return

    if command == "SIT":

        sit()

    elif command == "STAND":

        stand()

    elif command == "LIE_DOWN":

        lie_down()

    elif command == "SHAKE":

        shake_paw()

    elif command == "WAG_TAIL":

        wag_tail()

    elif command == "BARK":

        bark()

    elif command == "STAY":

        stop_robot()

        print("Remaining stationary.")

    elif command == "STOP":

        stop_robot()

        print("Movement stopped.")

    elif command == "TURN_LEFT":

        print(
            "Turn left recognized. "
            "Navigation integration pending."
        )

    elif command == "TURN_RIGHT":

        print(
            "Turn right recognized. "
            "Navigation integration pending."
        )

    elif command == "COME_HERE":

        print(
            "Come here recognized. "
            "Navigation integration pending."
        )

    print(f"Current posture: {current_posture}")

    print("Command completed.")


# ==========================================
# PROCESS RECOGNIZED SPEECH
# ==========================================

def process_result(result):

    text = result.get(
        "text", ""
    ).lower().strip()

    if not text:

        return None

    print(f"\nRecognized speech: {text}")

    # Reject unknown words
    if "[unk]" in text:

        print("Unknown speech ignored.")

        return None

    # Require an exact command
    if text not in COMMANDS:

        print("Unknown command.")

        return None

    # Obtain word confidence values
    word_results = result.get(
        "result", []
    )

    confidence_values = [

        word["conf"]

        for word in word_results

        if "conf" in word

    ]

    if not confidence_values:

        print("Confidence unavailable.")

        return None

    confidence = mean(
        confidence_values
    )

    print(f"Confidence: {confidence:.2f}")

    if min(confidence_values) < MIN_CONFIDENCE:

        print("Low confidence. Command ignored.")

        return None

    command = COMMANDS[text]

    return command


# ==========================================
# LISTEN FOR ONE VALID VOICE COMMAND
# ==========================================

def listen_for_command(model, device, rate):

    # Create a fresh recognizer for every
    # listening session.
    grammar = json.dumps(
        list(COMMANDS.keys()) + ["[unk]"]
    )

    recognizer = KaldiRecognizer(
        model,
        VOSK_RATE,
        grammar
    )

    recognizer.SetWords(True)

    block_size = int(
        rate * BLOCK_DURATION
    )

    clear_audio_queue()

    queue_overflow.clear()

    accept_audio.clear()

    utterance_fault = False

    last_warning = 0

    print("\nOpening microphone...")

    try:

        with sd.RawInputStream(

            samplerate=rate,
            blocksize=block_size,
            device=device,
            dtype="int16",
            channels=1,
            latency=0.2,
            callback=audio_callback

        ):

            # Ignore microphone startup noise
            sleep(MIC_WARMUP_TIME)

            clear_audio_queue()

            accept_audio.set()

            print("Listening...")

            while True:

                # Detect a backed-up audio queue.
                # Restart listening rather than
                # executing an old command.
                if queue_overflow.is_set():

                    print(
                        "Audio queue overflow. "
                        "Restarting microphone."
                    )

                    return None

                try:

                    data, input_overflow = (
                        audio_queue.get(
                            timeout=0.2
                        )
                    )

                except queue.Empty:

                    continue

                # Mark interrupted utterances
                if input_overflow:

                    utterance_fault = True

                    now = monotonic()

                    if now - last_warning >= 2:

                        print(
                            "Audio warning: "
                            "input overflow."
                        )

                        last_warning = now

                # Convert microphone audio to
                # Vosk's 16 kHz input format.
                data = resample_audio(
                    data,
                    rate
                )

                # Process voice recognition
                if recognizer.AcceptWaveform(data):

                    result = json.loads(
                        recognizer.Result()
                    )

                    command = process_result(
                        result
                    )

                    # Never execute an interrupted
                    # or delayed command.
                    if (
                        utterance_fault
                        or queue_overflow.is_set()
                    ):

                        if command is not None:

                            print(
                                "Audio interruption. "
                                "Please repeat command."
                            )

                        # Restart the entire listening
                        # session after interrupted audio.
                        return None

                    if command is None:

                        continue

                    print("COMMAND DETECTED!")

                    print(
                        f"Robot action: {command}"
                    )

                    # Returning from the with block
                    # automatically closes the mic.
                    return command

    finally:

        accept_audio.clear()

        clear_audio_queue()

        print("Microphone closed.")


# ==========================================
# MAIN PROGRAM
# ==========================================

def main():

    print("================================")
    print("     PIDOG VOICE COMMANDS V3")
    print("================================")

    SetLogLevel(-1)

    print(f"Selected model: {MODEL_NAME}")

    # Verify model directory
    if not MODEL_PATH.is_dir():

        print("ERROR: Vosk model not found.")

        print(f"Expected path: {MODEL_PATH}")

        return

    # Find USB microphone
    device, rate = find_microphone()

    print("\nLoading speech recognition model...")

    model = Model(str(MODEL_PATH))

    print("Model loaded successfully.")

    try:

        # Initialize robot hardware
        if ENABLE_MOVEMENT:

            initialize_robot()

        else:

            print("\nTEST MODE ENABLED")

            print(
                "Robot hardware will not initialize."
            )

        # Display supported voice commands
        print("\nSupported commands:")

        for command in COMMANDS:

            print(f" - {command}")

        print("\nGrammar recognition enabled.")

        print("Confidence checking enabled.")

        print("SciPy audio resampling enabled.")

        print("Microphone restart enabled.")

        print(f"Microphone sample rate: {rate}")

        print(f"Vosk sample rate: {VOSK_RATE}")

        print("Press Ctrl+C to stop.")

        # ==================================
        # MAIN CONTROL LOOP
        # ==================================

        while True:

            # Listen until a command is recognized
            command = listen_for_command(
                model,
                device,
                rate
            )

            # Restart after an audio problem
            if command is None:

                sleep(0.3)

                continue

            # Microphone is now closed.
            # Execute the robot movement.
            execute_command(command)

            # Allow movement and motor noise
            # to settle before listening again.
            if ENABLE_MOVEMENT:

                sleep(SETTLE_TIME)

    except KeyboardInterrupt:

        print("\nVoice controller stopped.")

    finally:

        accept_audio.clear()

        clear_audio_queue()

        if my_dog is not None:

            my_dog.body_stop()

            my_dog.close()

        print("Program finished.")


# ==========================================
# START PROGRAM
# ==========================================

if __name__ == "__main__":

    main()
