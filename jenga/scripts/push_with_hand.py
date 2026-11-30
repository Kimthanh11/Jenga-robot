import math
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

XML_PATH = (
    Path(__file__).resolve().parent.parent
    / "assets"
    / "jenga_with_hand.xml"
)
FINGERS = {
    "index": {
        "index_1": 0,
        "index_2": 0,
        "index_3": 0,
        "index_4": 0,
    },
    "middle": {
        "middle_1": 0,
        "middle_2": 90,
        "middle_3": 110,
        "middle_4": 110,
    },
    "ring": {
        "ring_1": 0,
        "ring_2": 90,
        "ring_3": 110,
        "ring_4": 110,
    },
    "pinky": {
        "pinky_1": 0,
        "pinky_2": 90,
        "pinky_3": 110,
        "pinky_4": 110,
    },
    "thumb": {
        "thumb_mcp": -90,
        "thumb_2": 0,
        "thumb_3": 90,
        "thumb_4": 90,
    },
}


def main():
    model = mujoco.MjModel.from_xml_path(str(XML_PATH))
    data = mujoco.MjData(model)

    mujoco.mj_resetData(model, data)

    data.qvel[:] = 0
    mujoco.mj_forward(model, data)
    for finger in FINGERS.values():
        for joint_name, angle in finger.items():

            joint_id = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_JOINT, joint_name
            )

            qadr = model.jnt_qposadr[joint_id]
            target = math.radians(angle)

            data.qpos[qadr] = target

            actuator_id = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_ACTUATOR, joint_name
            )

            if actuator_id >= 0:
                data.ctrl[actuator_id] = target

    # Hold initial position and orientation
    free_id = mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,"hand_freejoint")

    qqadr = model.jnt_qposadr[free_id]
    dadr = model.jnt_dofadr[free_id]

    # Disable gravity effect on the hand only
    hand_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")

    # Compensate gravity for the entire hand, including fingers
    for body_id in range(model.nbody):
        current = body_id

        while current != 0:
            if current == hand_id:
                model.body_gravcomp[body_id] = 1.0
                break
            current = model.body_parentid[current]

    # Find target block
    block_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_BODY, "b4_1"
    )

    geom_ids = np.where(model.geom_bodyid == block_id)[0]
    geom_id = int(geom_ids[0])

    # Find fingertip site
    joint_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        "index_4"
    )

    mujoco.mj_forward(model, data)


    # Hand freejoint
    free_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, "hand_freejoint"
    )
    qadr = model.jnt_qposadr[free_id]

    # Rotate hand 90 degrees around world Z
    rot = np.zeros(4)
    mujoco.mju_axisAngle2Quat(
        rot, np.array([0., 0., 1.]), np.pi / 2
    )

    current = data.qpos[qadr+3:qadr+7].copy()
    result = np.zeros(4)
    mujoco.mju_mulQuat(result, rot, current)
    data.qpos[qadr+3:qadr+7] = result

    mujoco.mj_forward(model, data)

    # Get contact face center
    center = data.geom_xpos[geom_id].copy()
    rotation = data.geom_xmat[geom_id].reshape(3, 3)

    half_sizes = model.geom_size[geom_id]
    long_axis_index = np.argmax(half_sizes)
    long_axis = rotation[:, long_axis_index]

    contact_pos = center - half_sizes[long_axis_index] * long_axis

    # Target: 10 cm outside contact face
    target_pos = contact_pos - 0.05 * long_axis

    # Move hand based on fingertip position
    offset = np.array([-0.015, 0.007, 0.0])
    tip_pos = data.xanchor[joint_id].copy()
    displacement = target_pos - tip_pos

    data.qpos[qadr:qadr+3] += displacement
    mujoco.mj_forward(model, data)


   # Direction from the selected contact face into the block
    push_dir = long_axis.copy()
    push_dir /= np.linalg.norm(push_dir)

    push_speed = 0.05  # 5 mm per second
    push_distance = 0.14
    pushed = 0.0

    # Open viewer
    with mujoco.viewer.launch_passive(model, data) as viewer:

        viewer.cam.lookat[:] = contact_pos
        viewer.cam.distance = 0.5

        # PUSH
        while viewer.is_running():

            with viewer.lock():
                viewer.user_scn.ngeom = 2

                # Red: fingertip site
                mujoco.mjv_initGeom(
                    viewer.user_scn.geoms[0],
                    mujoco.mjtGeom.mjGEOM_SPHERE,
                    np.array([0.008, 0.008, 0.008]),
                    data.xanchor[joint_id].copy() + [-0.015, 0.007,0.0],
                    np.eye(3).flatten(),
                    np.array([1, 0, 0, 1], dtype=float)
                )

                # Green: contact face center
                mujoco.mjv_initGeom(
                    viewer.user_scn.geoms[1],
                    mujoco.mjtGeom.mjGEOM_SPHERE,
                    np.array([0.008, 0.008, 0.008]),
                    contact_pos.copy(),
                    np.eye(3).flatten(),
                    np.array([0, 1, 0, 1], dtype=float)
                )

            dt = model.opt.timestep

            if pushed < push_distance:
                data.qvel[dadr:dadr + 3] = push_dir * push_speed
                data.qvel[dadr + 3:dadr + 6] = 0.0
                pushed += push_speed * dt
            else:
                data.qvel[dadr:dadr + 6] = 0.0

            # Advance physics simulation
            mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(0.01)

            # Push




if __name__ == "__main__":
    main()