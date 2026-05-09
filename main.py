import os
import time
import threading
import queue

import numpy as np
import mujoco
import mujoco.viewer


MODEL_PATH = os.path.join("Simulation", "SO101", "scene.xml")

JOINT_NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

TARGETS_DEG = {
    "idle":      [0,  -35,  70, -35,   0, 10],
    "notebook": [-40, -45,  0, 80,   0, 10],
    "keyboard": [40, -45,  0, 80,   0, 10],
    "left":     [-40, -35,  75, -40,   0, 10],
    "right":    [40,  -35,  75, -40,   0, 10],
    "up":       [0,  -20,  55, -35,   0, 10],
    "down":     [0,  -55,  95, -55,   0, 10],
}

TARGETS = {
    name: np.deg2rad(values)
    for name, values in TARGETS_DEG.items()
}


def command_input_thread(command_queue):
    while True:
        cmd = input("\nCommand [idle/notebook/keyboard/left/right/up/down/quit]: ").strip().lower()
        command_queue.put(cmd)
        if cmd == "quit":
            break


def get_joint_ids(model):
    joint_ids = []
    qpos_ids = []

    for joint_name in JOINT_NAMES:
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)

        if joint_id == -1:
            raise ValueError(f"Joint not found: {joint_name}")

        qpos_id = model.jnt_qposadr[joint_id]

        joint_ids.append(joint_id)
        qpos_ids.append(qpos_id)

    return joint_ids, qpos_ids


def main():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    print(f"Loading model from: {MODEL_PATH}")

    model = mujoco.MjModel.from_xml_path(MODEL_PATH)
    data = mujoco.MjData(model)

    joint_ids, qpos_ids = get_joint_ids(model)

    command_queue = queue.Queue()
    threading.Thread(target=command_input_thread, args=(command_queue,), daemon=True).start()

    current_target = TARGETS["idle"].copy()

    mujoco.mj_forward(model, data)

    with mujoco.viewer.launch_passive(model, data) as viewer:
        print("MuJoCo viewer opened.")
        print("Available commands:", ", ".join(TARGETS.keys()))
        print("Type 'quit' to stop.")

        while viewer.is_running():
            step_start = time.time()

            while not command_queue.empty():
                cmd = command_queue.get()

                if cmd == "quit":
                    return

                if cmd in TARGETS:
                    current_target = TARGETS[cmd].copy()
                    print(f"Moving lamp to: {cmd}")
                else:
                    print(f"Unknown command: {cmd}")

            # Smoothly move joints toward target
            for i, qpos_id in enumerate(qpos_ids):
                error = current_target[i] - data.qpos[qpos_id]
                data.qpos[qpos_id] += 0.02 * error

            mujoco.mj_forward(model, data)
            viewer.sync()

            time_until_next_step = model.opt.timestep - (time.time() - step_start)
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)


if __name__ == "__main__":
    main()