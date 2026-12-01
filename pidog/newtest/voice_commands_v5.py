
#!/usr/bin/env python3

from time import sleep

import voice_commands_v4 as controller
import voice_commands_v3 as voice
import clap_navigation as nav


# ==========================================
# CONFIGURATION
# Based on SunFounder function demonstration
# ==========================================

STAND_SPEED = 50
SIT_SPEED = 50
LIE_SPEED = 20

HEAD_SPEED = 60

STAND_PITCH = 0
SIT_PITCH = -30
LIE_PITCH = 0

POSTURE_STEPS = 10

TAIL_SPEED = 100
TAIL_STEPS = 3

POSTURE_SETTLE_TIME = 1.5

last_head_pitch = 0


# ==========================================
# GENERAL POSTURE CONTROL
# ==========================================

def set_posture(action, pitch, speed, posture):

    global last_head_pitch

    print(f"\nChanging posture: {posture}")

    # Stop previous movement
    voice.my_dog.body_stop()

    # Update head pitch
    last_head_pitch = pitch

    # Match the original SunFounder demonstration
    voice.my_dog.head_move_raw(
        [[0, 0, last_head_pitch]],
        immediately=False,
        speed=HEAD_SPEED
    )

    # Execute action using explicit pitch compensation
    voice.my_dog.do_action(
        action,
        step_count=POSTURE_STEPS,
        speed=speed,
        pitch_comp=last_head_pitch
    )

    # Wait until all movements are finished
    voice.my_dog.wait_all_done()

    # Allow the robot to stabilize
    sleep(POSTURE_SETTLE_TIME)

    # Update commanded posture
    voice.current_posture = posture

    print(f"Current posture: {posture}")
    print(f"Head pitch: {last_head_pitch} degrees")
    print("Posture movement completed.")


# ==========================================
# STAND
# ==========================================

def stand():

    if voice.current_posture == "standing":

        print("PiDog is already standing.")

        return

    print("Standing up...")

    set_posture(
        action="stand",
        pitch=STAND_PITCH,
        speed=STAND_SPEED,
        posture="standing"
    )


# ==========================================
# SIT
# ==========================================

def sit():

    if voice.current_posture == "sitting":

        print("PiDog is already sitting.")

        return

    print("Sitting down...")

    set_posture(
        action="sit",
        pitch=SIT_PITCH,
        speed=SIT_SPEED,
        posture="sitting"
    )


# ==========================================
# LIE DOWN
# ==========================================

def lie_down():

    if voice.current_posture == "lying":

        print("PiDog is already lying down.")

        return

    print("Lying down...")

    set_posture(
        action="lie",
        pitch=LIE_PITCH,
        speed=LIE_SPEED,
        posture="lying"
    )


# ==========================================
# SHAKE PAW
# ==========================================

def shake_paw():

    print("Preparing to shake paw...")

    # Establish sitting posture first
    if voice.current_posture != "sitting":

        sit()

    sleep(0.5)

    print("Shaking paw...")

    voice.hand_shake(voice.my_dog)

    voice.my_dog.wait_all_done()

    # Restore the correct sitting posture
    print("Returning to sitting position...")

    set_posture(
        action="sit",
        pitch=SIT_PITCH,
        speed=SIT_SPEED,
        posture="sitting"
    )


# ==========================================
# WAG TAIL
# ==========================================

def wag_tail():

    print("Wagging tail...")

    voice.my_dog.body_stop()

    # Preserve the current head position
    voice.my_dog.head_move_raw(
        [[0, 0, last_head_pitch]],
        immediately=False,
        speed=HEAD_SPEED
    )

    voice.my_dog.do_action(
        "wag_tail",
        step_count=TAIL_STEPS,
        speed=TAIL_SPEED,
        pitch_comp=last_head_pitch
    )

    voice.my_dog.wait_all_done()

    print("Tail wagging completed.")


# ==========================================
# PREPARE FOR NAVIGATION
# ==========================================

def prepare_navigation():

    print("\nPreparing robot for navigation...")

    voice.my_dog.body_stop()

    # Establish the correct standing position
    # before walking or rotating.
    set_posture(
        action="stand",
        pitch=STAND_PITCH,
        speed=STAND_SPEED,
        posture="standing"
    )

    sleep(1.5)

    controller.reset_sound_sensor()

    print("Robot ready for navigation.")


# ==========================================
# MAIN PROGRAM
# ==========================================

def main():

    print("================================")
    print("     PIDOG VOICE COMMANDS V5")
    print("================================")

    print("Improved posture control enabled.")

    print("SunFounder posture settings enabled.")

    # Replace V3 posture functions
    voice.stand = stand
    voice.sit = sit
    voice.lie_down = lie_down
    voice.shake_paw = shake_paw
    voice.wag_tail = wag_tail

    # Replace V4 navigation preparation
    controller.prepare_navigation = prepare_navigation

    # Start integrated voice navigation
    controller.main()


# ==========================================
# START PROGRAM
# ==========================================

if __name__ == "__main__":

    main()
