
#!/usr/bin/env python3

import json
import queue
import threading
import sounddevice as sd

from pathlib import Path
from time import sleep
from statistics import mean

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
BLOCK_SIZE = 4000
AUDIO_QUEUE_SIZE = 100

# Minimum speech recognition confidence
MIN_CONFIDENCE = 0.75

# Robot movement speeds
STAND_SPEED = 50
SIT_SPEED = 50
LIE_SPEED = 50

TAIL_SPEED = 80
TAIL_STEPS = 3

SETTLE_TIME = 1.5

# False = speech recognition testing only
# True = enable physical robot movements
ENABLE_MOVEMENT = False


# ==========================================
# GLOBAL VARIABLES
# ==========================================

my_dog = None

current_posture = "unknown"

audio_queue = queue.Queue(
    maxsize=AUDIO_QUEUE_SIZE
)

accept_audio = threading.Event()

audio_fault = threading.Event()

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
            print(f"Sample rate: {rate} Hz")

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

    # Ignore microphone input while
    # the robot is performing an action
    if not accept_audio.is_set():

        return

    # Record audio warnings without
    # immediately resetting Vosk
    if status:

        audio_fault.set()

    try:

        audio_queue.put_nowait(bytes(indata))

    except queue.Full:

        # Record queue overflow
        queue_overflow.set()

        # Discard oldest audio block
        try:

            audio_queue.get_nowait()

        except queue.Empty:

            pass

        # Insert newest audio block
        try:

            audio_queue.put_nowait(bytes(indata))

        except queue.Full:

            pass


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

    # Sit before shaking paw
    if current_posture != "sitting":

        sit()

        sleep(0.5)

    print("Shaking paw...")

    hand_shake(my_dog)

    my_dog.wait_all_done()

    # Return to sitting posture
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

    # Recognition-only testing mode
    if not ENABLE_MOVEMENT:

        print("Movement disabled. Test mode only.")

        return

    # Execute requested robot action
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
            "Turn left recognized."
            " Navigation integration pending."
        )

    elif command == "TURN_RIGHT":

        print(
            "Turn right recognized."
            " Navigation integration pending."
        )

    elif command == "COME_HERE":

        print(
            "Come here recognized."
            " Navigation integration pending."
        )

    print(f"Current posture: {current_posture}")

    print("Command completed.")


# ==========================================
# PROCESS RECOGNIZED SPEECH
# ==========================================

def process_result(result):

    text = result.get("text", "").lower().strip()

    if not text:

        return None

    print(f"\nRecognized speech: {text}")

    # Reject unknown speech
    if "[unk]" in text:

        print("Unknown speech ignored.")

        return None

    # Require exact command match
    if text not in COMMANDS:

        print("Unknown command.")

        return None

    # Retrieve word confidence values
    word_results = result.get("result", [])

    confidence_values = [

        word["conf"]

        for word in word_results

        if "conf" in word

    ]

    if not confidence_values:

        print("Confidence unavailable.")

        print("Command ignored.")

        return None

    confidence = mean(confidence_values)

    print(f"Confidence: {confidence:.2f}")

    # Reject uncertain commands
    if min(confidence_values) < MIN_CONFIDENCE:

        print("Low confidence. Command ignored.")

        return None

    command = COMMANDS[text]

    print("COMMAND DETECTED!")

    print(f"Robot action: {command}")

    return command


# ==========================================
# RESET AUDIO PROCESSING
# ==========================================

def reset_audio(recognizer):

    accept_audio.clear()

    clear_audio_queue()

    recognizer.Reset()

    audio_fault.clear()

    queue_overflow.clear()

    accept_audio.set()


# ==========================================
# MAIN PROGRAM
# ==========================================

def main():

    print("================================")
    print("     PIDOG VOICE COMMANDS V2")
    print("================================")

    SetLogLevel(-1)

    print(f"Selected model: {MODEL_NAME}")

    # ======================================
    # VERIFY VOSK MODEL
    # ======================================

    if not MODEL_PATH.is_dir():

        print("ERROR: Vosk model not found.")

        print(f"Expected path: {MODEL_PATH}")

        return

    # ======================================
    # INITIALIZE MICROPHONE
    # ======================================

    device, rate = find_microphone()

    print("\nLoading speech recognition model...")

    model = Model(str(MODEL_PATH))

    # Restrict recognition to supported commands
    grammar = json.dumps(

        list(COMMANDS.keys()) + ["[unk]"]

    )

    recognizer = KaldiRecognizer(
        model,
        rate,
        grammar
    )

    recognizer.SetWords(True)

    print("Model loaded successfully.")

    try:

        # ==================================
        # INITIALIZE ROBOT
        # ==================================

        if ENABLE_MOVEMENT:

            initialize_robot()

        else:

            print("\nTEST MODE ENABLED")

            print("Robot hardware will not initialize.")

        # ==================================
        # DISPLAY CONFIGURATION
        # ==================================

        print("\nSupported commands:")

        for command in COMMANDS:

            print(f" - {command}")

        print("\nGrammar-based recognition enabled.")

        print("Confidence checking enabled.")

        print(f"Audio block size: {BLOCK_SIZE}")

        print(f"Audio queue size: {AUDIO_QUEUE_SIZE}")

        print("Improved audio handling enabled.")

        print("Press Ctrl+C to stop.")

        print("\nListening...")

        # Tracks audio interruptions affecting
        # the current recognized utterance
        utterance_fault = False

        accept_audio.set()

        # ==================================
        # OPEN MICROPHONE STREAM
        # ==================================

        with sd.RawInputStream(

            samplerate=rate,
            blocksize=BLOCK_SIZE,
            device=device,
            dtype="int16",
            channels=1,
            callback=audio_callback

        ):

            while True:

                # ==================================
                # HANDLE AUDIO WARNINGS
                # ==================================

                if audio_fault.is_set():

                    audio_fault.clear()

                    utterance_fault = True

                    print(
                        "Audio warning: "
                        "continuing recognition."
                    )

                # ==================================
                # HANDLE AUDIO QUEUE OVERFLOW
                # ==================================

                if queue_overflow.is_set():

                    print(
                        "Audio queue overflow. "
                        "Discarding delayed audio."
                    )

                    reset_audio(recognizer)

                    utterance_fault = False

                    print("Listening...")

                    continue

                # ==================================
                # RECEIVE MICROPHONE DATA
                # ==================================

                try:

                    data = audio_queue.get(
                        timeout=0.2
                    )

                except queue.Empty:

                    continue

                # ==================================
                # PROCESS SPEECH
                # ==================================

                if recognizer.AcceptWaveform(data):

                    result = json.loads(
                        recognizer.Result()
                    )

                    command = process_result(result)

                    # Do not execute a potentially
                    # incomplete command after
                    # an audio interruption
                    if (
                        utterance_fault
                        or audio_fault.is_set()
                        or queue_overflow.is_set()
                    ):

                        print(
                            "Audio interruption detected. "
                            "Please repeat command."
                        )

                        utterance_fault = False

                        reset_audio(recognizer)

                        print("\nListening...")

                        continue

                    if command is None:

                        utterance_fault = False

                        continue

                    # ==================================
                    # PAUSE MICROPHONE PROCESSING
                    # ==================================

                    accept_audio.clear()

                    clear_audio_queue()

                    # ==================================
                    # EXECUTE ROBOT COMMAND
                    # ==================================

                    execute_command(command)

                    # Allow motor noise to settle
                    if ENABLE_MOVEMENT:

                        sleep(SETTLE_TIME)

                    # ==================================
                    # RESUME LISTENING
                    # ==================================

                    reset_audio(recognizer)

                    utterance_fault = False

                    print("\nListening...")

    except KeyboardInterrupt:

        print("\nVoice controller stopped.")

    finally:

        accept_audio.clear()

        # Stop and close robot hardware
        if my_dog is not None:

            my_dog.body_stop()

            my_dog.close()

        print("Program finished.")


# ==========================================
# START PROGRAM
# ==========================================

if __name__ == "__main__":

    main()
