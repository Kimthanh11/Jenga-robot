# This file grasp the side block with franka arm and craft hand
# STILL WIP
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

XML_PATH = (
    Path(__file__).resolve().parent.parent
    / "assets"
    / "jenga_with_fr3.xml"
)

TARGET_BLOCK = "b1_1"
PREVIEW_ONLY = True
STEP = 0.002
POSTURE_GAIN = 0.0

APPROACH_DISTANCE = 0.05

HOME_Q = np.array([
    0.0, -0.5, 0.0, -2.0,
    0.0, 1.8, 0.0
])

FINGERS = {
    "index_1": 0,
    "index_2": 30.0,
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

    # Grasp the exposed LONG side, not the short end.
    if TARGET_BLOCK.split("_")[-1] not in ("1", "3"):
        raise ValueError("Choose a side block (_1 or _3).")
    block_id = model.body(TARGET_BLOCK).id
    gid = next(i for i in range(model.ngeom)
               if model.geom_bodyid[i] == block_id
               and model.geom_type[i] == mujoco.mjtGeom.mjGEOM_BOX)
    initial_center = data.geom_xpos[gid].copy()
    R = data.geom_xmat[gid].reshape(3, 3)
    size = model.geom_size[gid].copy()
    height_axis, width_axis, length_axis = np.argsort(size)
    middle_name = TARGET_BLOCK.rsplit("_", 1)[0] + "_2"
    middle_id = model.body(middle_name).id
    middle_geom = next(i for i in range(model.ngeom)
                       if model.geom_bodyid[i] == middle_id
                       and model.geom_type[i] == mujoco.mjtGeom.mjGEOM_BOX)
    outward = R[:, width_axis].copy()
    if outward @ (initial_center - data.geom_xpos[middle_geom]) < 0:
        outward *= -1
    push_dir = -outward  # inward approach only; no pushing
    contact = initial_center + size[width_axis] * outward
    contact[2] -= 0.003  # same approach height offset as middle block
    approach = contact + APPROACH_DISTANCE * outward
    target = approach.copy()
    print("Long-side contact:", contact, "Outward pull:", outward)
    print("Block width (mm):", 2000 * size[width_axis])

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

    # Recompute posture in world coordinates using the current XML base.
    wrist = int(model.jnt_bodyid[joints[-1]])
    def fk(q):
        data.qpos[qadr] = q
        mujoco.mj_forward(model, data)
        return data.xpos[wrist].copy(), data.xmat[wrist].reshape(3, 3).copy()

    def penetrations():
        return {tuple(sorted((int(c.geom1), int(c.geom2))))
                for c in data.contact[:data.ncon] if c.dist < -0.0005}

    def descendant(b, root):
        while b != 0:
            if b == root:
                return True
            b = int(model.body_parentid[b])
        return False

    moving_root = int(model.jnt_bodyid[joints[0]])
    robot_geoms = [g for g in range(model.ngeom)
                   if descendant(int(model.geom_bodyid[g]), moving_root)
                   and (model.geom_contype[g] or model.geom_conaffinity[g])]
    floors = [g for g in range(model.ngeom)
              if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE
              and not descendant(int(model.geom_bodyid[g]), robot_id)]
    if not floors:
        print("WARNING: no floor plane found; floor clearance not evaluated.")
    pairs = [(f, g) for f in floors for g in robot_geoms]
    def clearances():
        return np.array([mujoco.mj_geomDistance(model, data, f, g, 1.0, None)
                         for f, g in pairs])

    elbow_joint = joints[3]
    rng = np.random.default_rng(42)
    home = np.clip(HOME_Q, lower, upper)
    fk(home)
    print("Base rotation (world):", data.xmat[robot_id].reshape(3, 3))
    print("Outward:", outward)
    floor_margin = 0.005
    def solve(goal, reference, seeds):
        def residual(q):
            wp, _ = fk(q)
            elbow = data.xanchor[elbow_joint]
            clearance = clearances()
            return np.r_[
                (get_tip() - goal) / 0.001,
                (get_finger_direction() - push_dir) / 0.017,
                np.maximum(0., floor_margin - clearance) / 0.001,
                max(0., 0.25 - elbow[2]) / 0.05,
                max(0., 0.10 - wp[2]) / 0.04,
                max(0., -np.dot(wp-goal, outward)) / 0.02,
                np.array([1.5]*4 + [0.15]*3)*(q-reference)
            ]
        best = None
        for seed in seeds:
            sol = least_squares(residual, np.clip(seed, lower, upper),
                                bounds=(lower, upper), max_nfev=250)
            fk(sol.x)
            pe = np.linalg.norm(get_tip()-goal)
            ae = np.rad2deg(np.arccos(np.clip(get_finger_direction() @ push_dir,-1,1)))
            cl = clearances()
            safe = not len(cl) or np.min(cl) >= floor_margin-0.0005
            valid = safe and pe <= .002 and ae <= 2 and not penetrations()
            rank = (not valid, np.linalg.norm(sol.fun))
            if best is None or rank < best[0]:
                best = (rank, sol.x.copy())
        fk(best[1])
        return best[1], not best[0][0]

    # Solve a high reference at the same face, then descend in Cartesian space.
    high_goal = approach.copy()
    high_goal[2] = max(approach[2], data.xpos[model.body("b8_2").id, 2] - .003)
    seeds = [home] + [rng.uniform(lower, upper) for _ in range(48)]
    q, ok = solve(high_goal, home, seeds)
    reference = q.copy()
    path = [q.copy()]
    print("High reference valid:", ok)
    for z in np.linspace(high_goal[2], approach[2], max(2, int(np.ceil(abs(high_goal[2]-approach[2])/STEP))+1))[1:]:
        goal = approach.copy()
        goal[2] = z
        q, ok = solve(goal, reference, [q, q + rng.normal(0, .12, 7)])
        path.append(q.copy())
        if not ok:
            print("WARNING: waypoint not validated at z=", z)
    posture = q.copy()
    fk(posture)
    cl = clearances()
    print("Minimum floor clearance (mm):", 1000*np.min(cl) if len(cl) else "unknown")
    print("Final waypoint valid:", ok)
    print("New seed (deg):", np.rad2deg(posture).tolist())
    print("Arm posture (deg):", np.rad2deg(posture))
    print("Fingertip:", get_tip(), "Desired approach:", approach)
    print("Fingertip error (mm):", 1000*np.linalg.norm(get_tip()-approach))
    print("Finger angle error (deg):", np.rad2deg(np.arccos(np.clip(get_finger_direction() @ push_dir, -1, 1))))
    print("Final penetrations:", sorted(penetrations()))
    if PREVIEW_ONLY:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            viewer.cam.lookat[:] = [0, -0.25, 0.3]
            viewer.cam.distance = 1.3
            while viewer.is_running():
                for pose in path + path[-2:0:-1]:
                    if not viewer.is_running():
                        break
                    with viewer.lock():
                        fk(pose)
                        viewer.user_scn.ngeom = 0
                        add_ball(viewer.user_scn, get_tip(), [1,0,0,1])
                        add_ball(viewer.user_scn, approach, [0,0.4,1,1])
                        add_ball(viewer.user_scn, contact, [0,1,0,1])
                    viewer.sync()
                    time.sleep(0.08)
        return
    # Do not silently re-solve the arm pose if the fingers do not align.
    angle = np.rad2deg(np.arccos(np.clip(get_finger_direction() @ push_dir, -1, 1)))
    if not ok or np.linalg.norm(get_tip()-approach) >= .002 or angle >= 2 or penetrations():
        raise RuntimeError("Fixed posture not validated for grasp; inspect preview first.")
    data.ctrl[actuators] = posture
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)

    # Experimental finger closure angles; tune for the actual hand mesh.
    close_angles = {"index_2": 35, "index_3": 45, "index_4": 30,
                    "thumb_2": 35, "thumb_3": 45, "thumb_4": 30}
    finger_commands = []
    for name, angle in close_angles.items():
        aid = model.actuator(name).id
        goal = np.deg2rad(angle)
        if model.actuator_ctrllimited[aid]:
            goal = np.clip(goal, *model.actuator_ctrlrange[aid])
        finger_commands.append((aid, float(data.ctrl[aid]), goal))

    def pinch_contacts():
        hits = set()
        for c in data.contact[:data.ncon]:
            a, b = int(c.geom1), int(c.geom2)
            if gid not in (a, b):
                continue
            other = b if a == gid else a
            name = model.body(int(model.geom_bodyid[other])).name.lower()
            for finger in ("index", "thumb"):
                if finger in name:
                    hits.add(finger)
        return hits

    # During extraction track a rigid palm/wrist frame, not a bending fingertip.
    hand_body = int(model.jnt_bodyid[joints[-1]])
    pull_rotation = None

    def pull_ik(target, rotation):
        pos = data.xpos[hand_body].copy()
        current = data.xmat[hand_body].reshape(3, 3)
        rot_error = 0.5 * sum(np.cross(current[:, i], rotation[:, i]) for i in range(3))
        mujoco.mj_jac(model, data, jacp, jacr, pos, hand_body)
        J = np.vstack((jacp[:, dadr], 0.1 * jacr[:, dadr]))
        e = np.r_[target - pos, 0.1 * rot_error]
        return np.clip(J.T @ np.linalg.solve(J @ J.T + 0.01**2*np.eye(6), e), -0.05, 0.05)

    # Execute approach, close and rigid-frame pull.
    phase = "approach"
    elapsed = 0.0
    distance = 0.0
    dt = model.opt.timestep
    pull_distance = 2 * size[width_axis] + 0.015
    pull_start = None
    grasp_direction = push_dir.copy()
    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.lookat[:] = [0, -0.25, 0.3]
        viewer.cam.distance = 1.3
        while viewer.is_running():
            start = time.perf_counter()
            with viewer.lock():
                elapsed += dt
                error = np.linalg.norm(target - (data.xpos[hand_body] if phase == "pull" else get_tip()))
                if phase == "setup":
                    dq = ik_step(approach, posture, push_dir, posture_gain=0.05)
                    data.qpos[qadr] = np.clip(data.qpos[qadr] + 0.3*dq, lower, upper)
                    data.ctrl[actuators] = data.qpos[qadr]
                    data.qvel[:] = 0.0
                    mujoco.mj_forward(model, data)
                    angle = np.rad2deg(np.arccos(np.clip(get_finger_direction() @ push_dir, -1., 1.)))
                    if error < 0.002 and angle < 2.0:
                        phase, elapsed = "approach", 0.0
                    elif elapsed > 10:
                        phase = "abort"
                elif phase == "approach":
                    if error < 0.005:
                        distance = min(APPROACH_DISTANCE, distance + 0.015 * dt)
                    target = approach + distance * push_dir
                    dq = ik_step(target, posture, push_dir, posture_gain=0.05)
                    data.ctrl[actuators] = np.clip(data.qpos[qadr] + 3*dq, lower, upper)
                    if pinch_contacts() or (distance >= APPROACH_DISTANCE and error < 0.003):
                        phase, elapsed = "close", 0.0
                        data.ctrl[actuators] = data.qpos[qadr]
                    elif elapsed > 15:
                        phase = "abort"
                elif phase == "close":
                    alpha = min(1., elapsed / 2.)
                    for aid, opened, closed in finger_commands:
                        data.ctrl[aid] = opened + alpha*(closed-opened)
                    if elapsed >= 2.5:
                        if pinch_contacts() == {"index", "thumb"}:
                            grasp_direction = get_finger_direction().copy()
                            pull_start = data.xpos[hand_body].copy()
                            pull_rotation = data.xmat[hand_body].reshape(3, 3).copy()
                            target = pull_start.copy()
                            distance = 0.
                            phase, elapsed = "pull", 0.
                        else:
                            print("\nPinch failed:", pinch_contacts())
                            phase = "abort"
                elif phase == "pull":
                    # Keep the grasped finger direction as it was after closure.
                    if error < 0.005:
                        distance = min(pull_distance, distance + 0.015*dt)
                    target = pull_start + distance*outward
                    dq = pull_ik(target, pull_rotation)
                    data.ctrl[actuators] = np.clip(data.qpos[qadr]+3*dq, lower, upper)
                    displacement = (data.geom_xpos[gid]-initial_center) @ outward
                    if displacement >= 2 * size[width_axis] + 0.005:
                        phase = "done"
                    elif elapsed > 20 or (elapsed > 0.5 and pinch_contacts() != {"index", "thumb"}):
                        phase = "abort"
                if phase in ("done", "abort"):
                    print("\n", phase, "block displacement (mm):", 1000*((data.geom_xpos[gid]-initial_center)@outward))
                    break
                if phase != "setup":
                    mujoco.mj_step(model, data)
                mujoco.mj_forward(model, data)
                if phase == "close":
                    grasp_direction = get_finger_direction().copy()
                viewer.user_scn.ngeom = 0
                add_ball(viewer.user_scn, get_tip(), [1,0,0,1])
                add_ball(viewer.user_scn, target, [0,0.4,1,1])
                add_ball(viewer.user_scn, contact, [0,1,0,1])
            viewer.sync()
            print(f"{phase} | error={error*1000:.1f} mm | contacts={pinch_contacts()}", end="\r", flush=True)
            time.sleep(max(0, dt-(time.perf_counter()-start)))

if __name__ == "__main__":
    main()