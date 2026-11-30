
import sounddevice as sd
import numpy as np
from time import sleep, monotonic

# ==========================================
# CONFIGURATION
# ==========================================

MIC_NAME = "USB PnP Sound Device"
BLOCK_SIZE = 1024

RMS_THRESHOLD = 0.05
PEAK_THRESHOLD = 0.15

CLAP_COOLDOWN = 0.5

last_clap_time = float("-inf")
clap_count = 0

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
# CLAP DETECTION
# ==========================================

def audio_callback(indata, frames, time, status):

    global last_clap_time
    global clap_count

    if status:
        return

    # Calculate sound intensity
    rms = float(
        np.sqrt(np.mean(indata ** 2))
    )

    peak = float(
        np.max(np.abs(indata))
    )

    current_time = monotonic()

    # Check sound thresholds
    if (
        rms >= RMS_THRESHOLD
        and peak >= PEAK_THRESHOLD
    ):

        # Prevent duplicate clap detections
        if (
            current_time - last_clap_time
            >= CLAP_COOLDOWN
        ):

            last_clap_time = current_time
            clap_count += 1

            print(
                f"\nCLAP DETECTED #{clap_count}"
            )

            print(f"RMS: {rms:.5f}")
            print(f"Peak: {peak:.5f}")

            print("Waiting for next clap...")


# ==========================================
# MAIN PROGRAM
# ==========================================

try:

    print("\n================================")
    print("     PiDog Clap Detection")
    print("================================")

    print(f"RMS threshold: {RMS_THRESHOLD}")
    print(f"Peak threshold: {PEAK_THRESHOLD}")

    print("\nWaiting for clap...")
    print("Press Ctrl+C to stop.")

    with sd.InputStream(
        device=device_index,
        channels=1,
        samplerate=SAMPLE_RATE,
        blocksize=BLOCK_SIZE,
        dtype="float32",
        callback=audio_callback
    ):

        while True:
            sleep(0.1)

except KeyboardInterrupt:

    print("\nClap detection stopped.")
    print(f"Total claps detected: {clap_count}")
