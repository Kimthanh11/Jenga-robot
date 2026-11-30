
import math
import time

import mujoco
import mujoco.viewer

# Position actuator targets in RADIANS. The XML uses angle="degree" for
# joint declarations, but actuator ctrl values are angular coordinates in radians.
# Angles in degrees; fourth joints are mechanically coupled in the XML.
FINGERS = {
    'index': {'index_1': 0, 'index_2': 0, 'index_3': 0, 'index_4': 0},
    'middle': {'middle_1': 0, 'middle_2': 90, 'middle_3': 110, 'middle_4': 110},
    'ring': {'ring_1': 0, 'ring_2': 90, 'ring_3': 110, 'ring_4': 110},
    'pinky': {'pinky_1': 0, 'pinky_2': 90, 'pinky_3': 110, 'pinky_4': 110},
    'thumb': {'thumb_mcp': -90, 'thumb_2': 0, 'thumb_3': 90, 'thumb_4': 90},
}
DURATION = 1.5

def joint_qpos_address(model, joint_name):
    joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
    if joint_id < 0:
        raise ValueError(f'Joint not found: {joint_name}')
    return int(model.jnt_qposadr[joint_id])

def animate(model, data, viewer, start, target, duration):
    frames = max(2, round(duration * 60))
    for i in range(frames + 1):
        if not viewer.is_running():
            return False
        t = i / frames
        t = t * t * (3 - 2 * t)
        data.qpos[:] = start + (target - start) * t
        data.qvel[:] = 0
        mujoco.mj_forward(model, data)
        viewer.sync()
        time.sleep(duration / frames)
    return True


def main():
    XML_PATH = "craft_hand.xml"
    model = mujoco.MjModel.from_xml_path(XML_PATH)
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    neutral = data.qpos.copy()
    mujoco.mj_forward(model, data)

    with mujoco.viewer.launch_passive(model, data) as viewer:
        target = neutral.copy()

        # Bend all fingers to their target positions
        for finger, joints in FINGERS.items():
            print(f"Bending {finger} finger", flush=True)

            for name, degrees in joints.items():
                target[joint_qpos_address(model, name)] = math.radians(degrees)

        # Animate once
        animate(model, data, viewer, neutral, target, DURATION)

        # Keep the final position
        while viewer.is_running():
            data.qpos[:] = target
            data.qvel[:] = 0
            mujoco.mj_forward(model, data)
            viewer.sync()
            time.sleep(0.01)


if __name__ == "__main__":
    main()
