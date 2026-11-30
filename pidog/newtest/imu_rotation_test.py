from pidog.sh3001 import Sh3001
from time import sleep, monotonic

imu = Sh3001(db="/tmp/pidog_imu_test.config")

print("================================")
print("     PiDog IMU Rotation Test")
print("================================")

print("Keep the robot stationary.")
sleep(2)

# Measure stationary gyroscope bias
samples = []

for _ in range(100):
    data = imu.get_calibrated_data()

    if data is not False:
        acc, gyro = data
        samples.append(gyro)

    sleep(0.02)

if not samples:
    raise RuntimeError("Unable to read IMU")

bias = [
    sum(sample[i] for sample in samples) / len(samples)
    for i in range(3)
]

print(f"Gyroscope bias: {bias}")

angles = [0.0, 0.0, 0.0]

print("\nManually rotate the robot.")
print("Press Ctrl+C to stop.\n")

previous_time = monotonic()

try:
    while True:

        data = imu.get_calibrated_data()

        current_time = monotonic()
        dt = current_time - previous_time
        previous_time = current_time

        if data is False:
            continue

        acc, gyro = data

        for i in range(3):
            rate = gyro[i] - bias[i]
            angles[i] += rate * dt

        print(
            f"\r"
            f"X: {angles[0]:7.1f} deg | "
            f"Y: {angles[1]:7.1f} deg | "
            f"Z: {angles[2]:7.1f} deg",
            end="",
            flush=True
        )

        sleep(0.02)

except KeyboardInterrupt:
    print("\n\nTest completed.")

    print(f"Final X: {angles[0]:.1f} degrees")
    print(f"Final Y: {angles[1]:.1f} degrees")
    print(f"Final Z: {angles[2]:.1f} degrees")