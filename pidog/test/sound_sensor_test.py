from pidog.sound_direction import SoundDirection
from time import sleep, strftime

# Initialize sound direction sensor
sd = SoundDirection()

# Detection counter
count = 0

print("================================")
print(" PiDog Sound Direction Test")
print("================================")
print("Waiting for sound...")
print("Press Ctrl+C to stop.\n")

try:
    while True:

        # Check whether sound is detected
        if sd.isdetected():

            # Read sound direction
            angle = sd.read()

            # Check for valid reading
            if 0 <= angle < 360:
                count += 1

                print(
                    f"[{strftime('%H:%M:%S')}] "
                    f"Detection #{count} | "
                    f"Angle: {angle} degrees"
                )

        # Check sensor every 10 milliseconds
        sleep(0.01)

except KeyboardInterrupt:
    print("\nTest stopped.")
    print(f"Total detections: {count}")

finally:
    sd.close()