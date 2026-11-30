# This file push and extract the middle block with franka arm and craft hand
# STILL WIP
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

XML_PATH = Path(__file__).with_name(
    "jenga_with_fr3.xml"
)

TARGET_BLOCK = "b8_2"
ODD_REFERENCE_BLOCK = "b5_2"
EVEN_REFERENCE_BLOCK = "b4_2"
POSTURE_GAIN = 0.1
GRASP_POSTURE_GAIN = 0.0
INDEX_BEND_DEG = 30.0

APPROACH_DISTANCE = 0.05
SHORT_PUSH = 0.030
RETREAT_DISTANCE = 0.050
RETREAT_SPEED = 0.020
PUSH_DISTANCE = APPROACH_DISTANCE + SHORT_PUSH + 0.010
PUSH_SPEED = 0.02
CONTACT_Z_OFFSET = -0.003  # 3 mm below block center
ODD_FACE_SIGN = 1.0
EVEN_FACE_SIGN = -1.0

HOME_Q = np.array([
    0.0, -0.5, 0.0, -2.0,
    0.0, 1.8, 0.0
])

FINGERS = {
    "index_1": 0,
    "index_2": INDEX_BEND_DEG,
    "index_3": 0,
    "index_4": 0,

    "middle_1": 0,
    "middle_2": 90,
    "middle_3": 110,
    "middle_4": 110,

    "ring_1": 0,
    "ring_2": 90,
    "ring_3": 110,
    "ring_4": 110,

    "pinky_1": 0,
    "pinky_2": 90,
    "pinky_3": 110,
    "pinky_4": 110,

    "thumb_mcp": -90,
    "thumb_2": 45,
    "thumb_3": 110,
    "thumb_4": 110,
}


def add_ball(scene, pos, color):

    mujoco.mjv_initGeom(
        scene.geoms[scene.ngeom],
        mujoco.mjtGeom.mjGEOM_SPHERE,
        np.array([0.006] * 3),
        pos,
        np.eye(3).flatten(),
        np.array(color, dtype=np.float32)
    )

    scene.ngeom += 1


def main():

    model = mujoco.MjModel.from_xml_path(
        str(XML_PATH)
    )

    data = mujoco.MjData(model)

    # FR3 joints
    names = [
        f"fr3v2_joint{i}"
        for i in range(1, 8)
    ]

    joints = np.array([
        model.joint(name).id
        for name in names
    ])

    qadr = model.jnt_qposadr[joints]
    dadr = model.jnt_dofadr[joints]

    actuators = np.array([
        model.actuator(name).id
        for name in names
    ])

    lower = model.jnt_range[joints, 0]
    upper = model.jnt_range[joints, 1]

    data.qpos[qadr] = HOME_Q
    data.ctrl[actuators] = HOME_Q

    # Set finger configuration
    for name, angle in FINGERS.items():

        jid = model.joint(name).id
        target = np.deg2rad(angle)

        data.qpos[
            model.jnt_qposadr[jid]
        ] = target

        aid = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_ACTUATOR,
            name
        )

        if aid >= 0:

            if name == "thumb_mcp":
                model.actuator_ctrlrange[aid, 0] = (
                    -np.pi / 2
                )

            data.ctrl[aid] = target

    # Gravity compensation for robot and hand
    robot_id = model.body("fr3_mount").id

    for bid in range(model.nbody):

        current = bid

        while current != 0:

            if current == robot_id:
                model.body_gravcomp[bid] = 1.0
                break

            current = model.body_parentid[current]

    mujoco.mj_forward(model, data)

    # Find fingertip
    j3 = model.joint("index_3").id
    j4 = model.joint("index_4").id

    tip_body = model.body("index4").id

    direction = (
        data.xanchor[j4]
        - data.xanchor[j3]
    )

    direction /= np.linalg.norm(direction)

    tip = (
        data.xanchor[j4]
        + 0.015 * direction
    )

    R = data.xmat[tip_body].reshape(3, 3)

    tip_local = R.T @ (
        tip - data.xpos[tip_body]
    )

    def get_tip():

        R = data.xmat[tip_body].reshape(3, 3)

        return (
            data.xpos[tip_body]
            + R @ tip_local
        )

    def get_block_target(block_name, reference_direction=None, opposite=False):

        layer = int(block_name.split("_")[0][1:])

        block_id = model.body(block_name).id

        geom_id = next(
            i for i in range(model.ngeom)
            if model.geom_bodyid[i] == block_id
            and model.geom_type[i]
            == mujoco.mjtGeom.mjGEOM_BOX
        )

        center = data.geom_xpos[geom_id].copy()
        R = data.geom_xmat[geom_id].reshape(3, 3)
        size = model.geom_size[geom_id]

        # Longitudinal axis of the block
        axis = np.argmax(size)
        direction = R[:, axis].copy()

        # Select pushing face based on layer
        if layer % 2 == 0:
            direction *= EVEN_FACE_SIGN
        else:
            direction *= ODD_FACE_SIGN

        # Maintain consistency with reference block
        if reference_direction is not None:
            if direction @ reference_direction < 0:
                direction = -direction

        if opposite:
            direction = -direction

        # Calculate contact point
        contact = center - size[axis] * direction

        # Lower fingertip by 3 mm
        contact[2] += CONTACT_Z_OFFSET

        # Calculate approach position
        approach = contact - APPROACH_DISTANCE * direction

        return contact, approach, direction

    def get_reference_block(block_name):

        layer = int(block_name.split("_")[0][1:])

        if layer % 2 == 1:
            return ODD_REFERENCE_BLOCK
        else:
            return EVEN_REFERENCE_BLOCK

    if TARGET_BLOCK not in {f"b{i}_2" for i in range(1, 10)}:
        raise ValueError("Select a middle block: b1_2 through b9_2")

    contact, approach, push_dir = get_block_target(TARGET_BLOCK)

    REFERENCE_BLOCK = get_reference_block(TARGET_BLOCK)

    _, reference_approach, reference_dir = get_block_target(
        REFERENCE_BLOCK, push_dir
    )

    target = approach.copy()

    print("Contact:", contact)
    print("Approach:", approach)
    print("Push direction:", push_dir)
    print("Index bend (deg):", INDEX_BEND_DEG)

    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))

    ORIENTATION_WEIGHT = 0.05

    # Position and finger-direction inverse kinematics
    def get_finger_direction():

        direction = (
            data.xanchor[j4]
            - data.xanchor[j3]
        )

        return direction / np.linalg.norm(direction)

    def calculate_posture(target, reference_q, desired_dir, max_iters=3000,
                      pos_tol=0.002, angle_tol=2.0,
                      posture_gain=POSTURE_GAIN):

        # Save the current simulation state
        original_qpos = data.qpos.copy()

        try:
            # Start from a consistent arm configuration
            data.qpos[qadr] = np.clip(reference_q, lower, upper)
            mujoco.mj_forward(model, data)

            for iteration in range(max_iters):

                # Fingertip position error
                pos_error = np.linalg.norm(
                    target - get_tip()
                )

                # Finger alignment error
                alignment = np.clip(
                    np.dot(get_finger_direction(), desired_dir),
                    -1.0, 1.0
                )

                angle_error = np.rad2deg(
                    np.arccos(alignment)
                )

                # Check whether the posture is valid
                if pos_error < pos_tol and angle_error < angle_tol:

                    posture = data.qpos[qadr].copy()

                    print("Posture calculated successfully.")
                    print("Iterations:", iteration)
                    print("Position error (mm):", pos_error * 1000)
                    print("Angle error (deg):", angle_error)
                    print("Posture (deg):", np.rad2deg(posture))

                    return posture

                # Calculate joint adjustment
                dq = ik_step(target, reference_q, desired_dir,
                             posture_gain=posture_gain)

                # Update candidate posture
                data.qpos[qadr] = np.clip(
                    data.qpos[qadr] + 0.5 * dq,
                    lower,
                    upper
                )

                mujoco.mj_forward(model, data)

            raise RuntimeError(
                f"Cannot calculate posture: "
                f"position error={pos_error * 1000:.2f} mm, "
                f"angle error={angle_error:.2f} deg"
            )

        finally:
            # Restore the original simulation state
            data.qpos[:] = original_qpos
            mujoco.mj_forward(model, data)

    def ik_step(target, reference_q, desired_dir,
                posture_gain=POSTURE_GAIN):

        tip = get_tip()

        # Position error
        pos_error = target - tip

        # Current finger direction
        current_dir = get_finger_direction()

        # Desired finger direction

        # Orientation error
        cross = np.cross(current_dir, desired_dir)

        sin_angle = np.linalg.norm(cross)

        cos_angle = np.clip(
            np.dot(current_dir, desired_dir),
            -1.0, 1.0
        )

        angle = np.arctan2(sin_angle, cos_angle)

        if sin_angle > 1e-8:

            rot_error = cross / sin_angle * angle

        elif cos_angle < 0:

            # Handle opposite directions (180 degrees)
            ref = np.array([0., 0., 1.])

            if abs(current_dir @ ref) > 0.95:
                ref = np.array([0., 1., 0.])

            axis = np.cross(current_dir, ref)
            axis /= np.linalg.norm(axis)

            rot_error = np.pi * axis

        else:

            rot_error = np.zeros(3)

        # Position and rotation Jacobian
        mujoco.mj_jac(
            model,
            data,
            jacp,
            jacr,
            tip,
            tip_body
        )

        J_pos = jacp[:, dadr]

        # Allow rotation around the finger axis.
        # Only constrain the pushing direction.
        P = (
            np.eye(3)
            - np.outer(current_dir, current_dir)
        )

        J_rot = P @ jacr[:, dadr]

        J = np.vstack([
            J_pos,
            ORIENTATION_WEIGHT * J_rot
        ])

        error = np.concatenate([
            pos_error,
            ORIENTATION_WEIGHT * rot_error
        ])

        damping = 0.03

        J_damped = J.T @ np.linalg.solve(
            J @ J.T + damping**2 * np.eye(6), np.eye(6)
        )
        dq = J_damped @ error

        # Preserve the reference configuration in the task null space.
        if posture_gain > 0:
            N = np.eye(7) - np.linalg.pinv(J, rcond=1e-6) @ J
            dq += posture_gain * N @ (reference_q - data.qpos[qadr])
        return np.clip(dq, -0.05, 0.05)

    block_id = model.body(TARGET_BLOCK).id
    gid = next(i for i in range(model.ngeom)
               if model.geom_bodyid[i] == block_id
               and model.geom_type[i] == mujoco.mjtGeom.mjGEOM_BOX)
    initial_center = data.geom_xpos[gid].copy()

    # Recalculate the middle-block reference at the current base position.
    print("Reference block:", REFERENCE_BLOCK)
    try:
        reference_q = calculate_posture(
            reference_approach, HOME_Q, reference_dir,
            max_iters=5000, posture_gain=0.0
        )
        posture = calculate_posture(approach, reference_q, push_dir)
    except RuntimeError as exc:
        print("Reference-based IK failed:", exc)
        print("Trying selected middle block directly without reference constraint.")
        posture = calculate_posture(
            approach, HOME_Q, push_dir,
            max_iters=5000, posture_gain=0.0
        )
        reference_q = posture.copy()

    # Set the calculated posture
    data.qpos[qadr] = posture
    data.ctrl[actuators] = posture
    data.qvel[:] = 0.0

    mujoco.mj_forward(model, data)

    mujoco.mj_forward(model, data)
    phase = "approach"

    distance = 0.0
    retreat_start = None
    retreat_distance = 0.0
    grasp_dir = None
    grasp_posture = None
    grasp_approach = None
    active_dir = push_dir.copy()

    dt = model.opt.timestep

    # Open viewer immediately
    with mujoco.viewer.launch_passive(
        model, data
    ) as viewer:

        viewer.cam.lookat[:] = [
            0, -0.25, 0.3
        ]

        viewer.cam.distance = 1.3

        print("Moving to block...")

        while viewer.is_running():

            start = time.perf_counter()

            with viewer.lock():

                tip = get_tip()

                error = np.linalg.norm(
                    target - tip
                )
                alignment = np.clip(
                    np.dot(get_finger_direction(), active_dir),
                    -1.0, 1.0
                )

                angle_error = np.rad2deg(
                    np.arccos(alignment)
                )

                # PHASE 1: Move to block
                if phase == "approach":

                    dq = ik_step(approach, reference_q, push_dir)

                    # Direct kinematic positioning
                    data.qpos[qadr] = np.clip(
                        data.qpos[qadr] + 0.3 * dq,
                        lower,
                        upper
                    )

                    data.ctrl[actuators] = (
                        data.qpos[qadr]
                    )

                    mujoco.mj_kinematics(model, data)
                    mujoco.mj_comPos(model, data)

                    if error < 0.002 and angle_error < 2.0:

                        phase = "push"

                        data.qvel[:] = 0

                        mujoco.mj_forward(model, data)

                        print("Reached block approach.")
                        print("Start pushing.")

                # PHASE 2: Push the block
                elif phase == "push":

                    # Advance target only if tracking
                    # error is sufficiently small.
                    if error < 0.005 and angle_error < 3.0:

                        distance = min(
                            distance + PUSH_SPEED * dt,
                            PUSH_DISTANCE
                        )

                    target = (
                        approach
                        + distance * push_dir
                    )

                    dq = ik_step(target, reference_q, push_dir)

                    # Control arm through actuators
                    data.ctrl[actuators] = np.clip(
                        data.qpos[qadr] + 3.0 * dq,
                        lower,
                        upper
                    )

                    mujoco.mj_step(model, data)

                    mujoco.mj_forward(model, data)
                    displacement = float(
                        (data.geom_xpos[gid] - initial_center) @ push_dir
                    )

                    if displacement >= SHORT_PUSH:

                        retreat_start = get_tip().copy()
                        retreat_distance = 0.0
                        target = retreat_start.copy()
                        phase = "retreat"

                        print(
                            "\nShort push completed.",
                            "\nActual block displacement (mm):",
                            displacement * 1000
                        )

                    elif distance >= PUSH_DISTANCE and error < 0.005:

                        phase = "abort"
                        data.ctrl[actuators] = data.qpos[qadr]

                        print(
                            "\nInsufficient block displacement:",
                            displacement * 1000,
                            "mm"
                        )
                # Retract along the original push axis before moving home.
                elif phase == "retreat":

                    if error < 0.005 and angle_error < 3.0:
                        retreat_distance = min(
                            retreat_distance + RETREAT_SPEED * dt,
                            RETREAT_DISTANCE
                        )

                    target = retreat_start - retreat_distance * push_dir
                    dq = ik_step(target, reference_q, push_dir)
                    data.ctrl[actuators] = np.clip(
                        data.qpos[qadr] + 3.0 * dq, lower, upper
                    )
                    mujoco.mj_step(model, data)
                    mujoco.mj_forward(model, data)

                    if (retreat_distance >= RETREAT_DISTANCE
                            and np.linalg.norm(target - get_tip()) < 0.002):
                        phase = "return_home"
                        print("\nRetreat completed. Returning home.")

                elif phase == "return_home":

                    # Move back to home posture
                    data.ctrl[actuators] = HOME_Q

                    mujoco.mj_step(model, data)
                    mujoco.mj_forward(model, data)

                    joint_error = np.max(
                        np.abs(data.qpos[qadr] - HOME_Q)
                    )

                    if joint_error < 0.02:

                        data.qvel[dadr] = 0.0

                        phase = "grasp_setup"

                        print("\nHome posture reached.")

                # PHASE 3: Reuse the same arm IK on the opposite face.
                elif phase == "grasp_setup":

                    contact, grasp_approach, grasp_dir = get_block_target(
                        TARGET_BLOCK,
                        reference_direction=push_dir,
                        opposite=True
                    )

                    try:
                        grasp_posture = calculate_posture(
                            grasp_approach,
                            HOME_Q,
                            grasp_dir,
                            max_iters=5000,
                            posture_gain=GRASP_POSTURE_GAIN
                        )

                        target = grasp_approach.copy()
                        active_dir = grasp_dir.copy()

                        phase = "grasp_ready"
                    except RuntimeError as exc:
                        print("\nOpposite-face IK failed:", exc)
                        phase = "abort"

                # PHASE 4: Maintain the opposite-face approach posture.
                # Finger closing will be added separately.
                elif phase == "grasp_ready":
                    data.ctrl[actuators] = grasp_posture

                    mujoco.mj_step(model, data)

                elif phase == "abort":
                    data.ctrl[actuators] = data.qpos[qadr]
                    print("\\nStopped:", phase)
                    break

                # Visualization
                viewer.user_scn.ngeom = 0

                # Red: fingertip
                add_ball(
                    viewer.user_scn,
                    get_tip(),
                    [1, 0, 0, 1]
                )

                # Green: block face
                add_ball(
                    viewer.user_scn,
                    contact,
                    [0, 1, 0, 1]
                )

                # Blue: moving target
                add_ball(
                    viewer.user_scn,
                    target,
                    [0, 0.4, 1, 1]
                )

            angle_error = np.rad2deg(np.arccos(np.clip(
                get_finger_direction() @ active_dir, -1.0, 1.0
            )))
            viewer.sync()
            print(
                "Phase:", phase,
                "| XYZ error (mm):",
                np.round((target - get_tip()) * 1000, 2),
                "| Angle error:", round(angle_error, 2),
                "| Joint angles:", np.round(
                    np.rad2deg(data.qpos[qadr]), 1
                ),
                end="\r",
                flush=True
            )

            time.sleep(
                max(
                    0,
                    dt - (time.perf_counter() - start)
                )
            )


if __name__ == "__main__":
    main()