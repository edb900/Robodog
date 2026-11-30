
import sounddevice as sd
import numpy as np
from time import sleep

# ==========================================
# CONFIGURATION
# ==========================================

MIC_NAME = "USB PnP Sound Device"
BLOCK_SIZE = 1024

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

# Get microphone information
device_info = sd.query_devices(device_index)

# Automatically determine sample rate
SAMPLE_RATE = int(device_info["default_samplerate"])

print("USB microphone detected.")
print(f"Device index: {device_index}")
print(f"Device name: {device_info['name']}")
print(f"Sample rate: {SAMPLE_RATE} Hz")
print(f"Channels: {device_info['max_input_channels']}")

# ==========================================
# AUDIO CALLBACK
# ==========================================

def audio_callback(indata, frames, time, status):

    if status:
        print(status)

    # Calculate RMS sound level
    rms = np.sqrt(np.mean(indata ** 2))

    # Calculate peak amplitude
    peak = np.max(np.abs(indata))

    # Convert to decibels
    db = 20 * np.log10(max(float(rms), 1e-10))

    print(
        f"RMS: {rms:.5f} | "
        f"Peak: {peak:.5f} | "
        f"Level: {db:.1f} dBFS"
    )

# ==========================================
# MAIN PROGRAM
# ==========================================

try:

    print("\n================================")
    print("     USB Microphone Test")
    print("================================")
    print("Waiting for sound...")
    print("Press Ctrl+C to stop.\n")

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

    print("\nMicrophone test stopped.")
