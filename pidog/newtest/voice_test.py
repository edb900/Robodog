
#!/usr/bin/env python3

import json
import queue
import sounddevice as sd

from pathlib import Path
from vosk import Model, KaldiRecognizer, SetLogLevel


# ==========================================
# CONFIGURATION
# ==========================================

MIC_NAME = "USB PnP Sound Device"

BASE_DIR = Path(__file__).resolve().parent

MODEL_NAME = "vosk-model-small-en-us-0.15"

MODEL_PATH = BASE_DIR / "models" / MODEL_NAME

BLOCK_SIZE = 4000

audio_queue = queue.Queue(maxsize=30)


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

    "good boy": "WAG_TAIL",

    "turn left": "TURN_LEFT",
    "turn right": "TURN_RIGHT",

    "come here": "COME_HERE",
    "come": "COME_HERE",

    "stay": "STAY",
    "stop": "STOP"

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
# AUDIO CALLBACK
# ==========================================

def audio_callback(
    indata, frames, time_info, status
):

    if status:

        print(f"Audio warning: {status}")

    try:

        audio_queue.put_nowait(bytes(indata))

    except queue.Full:

        print("Audio queue full.")


# ==========================================
# PROCESS VOICE COMMAND
# ==========================================

def process_command(text):

    text = text.lower().strip()

    if not text:

        return

    print(f"\nRecognized speech: {text}")

    if text in COMMANDS:

        command = COMMANDS[text]

        print("COMMAND DETECTED!")

        print(f"Robot action: {command}")

        # Test mode only.
        # No robot movement is executed.

    else:

        print("Unknown command.")

    print("\nListening...")


# ==========================================
# MAIN PROGRAM
# ==========================================

def main():

    print("================================")
    print("    PIDOG VOICE RECOGNITION")
    print("================================")

    SetLogLevel(-1)

    print(f"Selected model: {MODEL_NAME}")

    # Verify model directory
    if not MODEL_PATH.is_dir():

        print("ERROR: Vosk model not found.")

        print(f"Expected path: {MODEL_PATH}")

        return

    # Automatically find USB microphone
    device, rate = find_microphone()

    print("\nLoading speech recognition model...")

    model = Model(str(MODEL_PATH))

    recognizer = KaldiRecognizer(
        model,
        rate
    )

    print("Model loaded successfully.")

    print("\nSupported commands:")

    for command in COMMANDS:

        print(f" - {command}")

    print("\nTEST MODE: Robot will not move.")

    print("Press Ctrl+C to stop.")

    print("\nListening...")

    try:

        with sd.RawInputStream(

            samplerate=rate,
            blocksize=BLOCK_SIZE,
            device=device,
            dtype="int16",
            channels=1,
            callback=audio_callback

        ):

            while True:

                data = audio_queue.get()

                if recognizer.AcceptWaveform(data):

                    result = json.loads(
                        recognizer.Result()
                    )

                    text = result.get(
                        "text", ""
                    )

                    process_command(text)

    except KeyboardInterrupt:

        print("\nVoice recognition stopped.")


# ==========================================
# START PROGRAM
# ==========================================

if __name__ == "__main__":

    main()
