# This file grasp the side block with craft hand and pull out
# It works by grasp and if the block slips, it will open again and grasp again and continue pull
# until blocks out
# STILL WIP
import time
from pathlib import Path
import mujoco
import mujoco.viewer
import numpy as np

XML_PATH = Path(__file__).resolve().parent.parent / 'assets' / 'jenga_with_hand.xml'
TARGET = 'b4_3'
ROT_X, ROT_Y, ROT_Z = 60, 90, -90
MOVE_SPEED = 0.05  # m/s
START_DISTANCE = 0.08
APPROACH_MARGIN = -0.005
GRIP_FORCE = 0.3  # N per finger
SEEK_FORCE = 0.05
TORQUE_LIMIT = 0.08  # Nm
DAMPING = 0.025
INDEX_CLOSE_DEG = (65, 65)
THUMB_CLOSE_DEG = (50, 50)
INDEX_PRELOAD_DEG = 12
CLOSE_KP = 0.20
HOLD_KP = 0.08
CLOSE_SPEED = np.deg2rad(25)
GRASP_TIMEOUT = 12.0
MAX_SHIFT = 0.003
PULL_SPEED = 0.1
PULL_DISTANCE = 0.1
PULL_TIMEOUT = 30.0
CONTACT_MIN = 0.02
READY_TIME = 0.10
FORCE_RAMP_TIME = 0.75
FIRST_CONTACT_FORCE = 0.03
HARD_FORCE_LIMIT = 1.0
GRASP_DURATION = 3.0
SLIP_THRESHOLD = 0.003  # m of relative hand/block displacement
SLIP_CONFIRM = 0.025  # seconds
REGRASP_OPEN_DEG = 8.0
REGRASP_OPEN_TIME = 0.25
REGRASP_CLOSE_TIME = 0.65
REGRASP_SPEED = 0.04
MAX_REGRASP_RETURN = 0.025
MAX_REGRASPS = 30
TIP_LENGTH = 0.015
GRASP_OFFSET = np.array([0., 0., 0.003])
OPEN = {
    'index_1': -10, 'index_2': 30, 'index_3': 10, 'index_4': 10,
    'middle_1': 0, 'middle_2': 90, 'middle_3': 90, 'middle_4': 90,
    'ring_1': 0, 'ring_2': 90, 'ring_3': 90, 'ring_4': 90,
    'pinky_1': 0, 'pinky_2': 90, 'pinky_3': 90, 'pinky_4': 90,
    'thumb_mcp': -90, 'thumb_2': 90, 'thumb_3': 20, 'thumb_4': 20,
}

def main():
    model = mujoco.MjModel.from_xml_path(str(XML_PATH))
    data = mujoco.MjData(model)
    dt = model.opt.timestep
    free = model.joint('hand_freejoint').id
    q = model.jnt_qposadr[free]
    v = model.jnt_dofadr[free]
    joints = []
    for name, angle in OPEN.items():
        j = model.joint(name).id
        value = np.deg2rad(angle)
        if model.jnt_limited[j]:
            value = np.clip(value, *model.jnt_range[j])
        a = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        if a >= 0:
            data.ctrl[a] = np.clip(value, *model.actuator_ctrlrange[a]) if model.actuator_ctrllimited[a] else value
        joints.append((model.jnt_qposadr[j], model.jnt_dofadr[j], value))
        data.qpos[model.jnt_qposadr[j]] = value

    orientation = np.array([1., 0., 0., 0.])
    for axis, angle in zip(np.eye(3), (ROT_X, ROT_Y, ROT_Z)):
        quat = np.zeros(4)
        result = np.zeros(4)
        mujoco.mju_axisAngle2Quat(quat, axis, np.deg2rad(angle))
        mujoco.mju_mulQuat(result, quat, orientation)
        orientation = result
    data.qpos[q+3:q+7] = orientation
    mujoco.mj_forward(model, data)

    def tip(finger):
        j = model.joint(f'{finger}_4').id
        p = model.joint(f'{finger}_3').id
        direction = data.xanchor[j] - data.xanchor[p]
        direction /= max(np.linalg.norm(direction), 1e-9)
        quat, rotated = np.zeros(4), np.zeros(3)
        mujoco.mju_axisAngle2Quat(quat, data.xaxis[j], data.qpos[model.jnt_qposadr[j]])
        mujoco.mju_rotVecQuat(rotated, direction, quat)
        return data.xanchor[j] + TIP_LENGTH * rotated

    offset = (tip('index') + tip('thumb')) / 2 - data.qpos[q:q+3]
    block = model.body(TARGET).id
    g = next(i for i in range(model.ngeom) if model.geom_bodyid[i] == block and model.geom_type[i] == mujoco.mjtGeom.mjGEOM_BOX)
    center = data.geom_xpos[g].copy()
    axis = int(np.argsort(model.geom_size[g])[1])
    outward = data.geom_xmat[g].reshape(3, 3)[:, axis].copy()
    if outward @ np.array([0., -1., 0.]) < 0:
        outward *= -1
    target = center - offset + outward * (model.geom_size[g, axis] + APPROACH_MARGIN) + GRASP_OFFSET
    position = target + START_DISTANCE * outward

    root = int(model.jnt_bodyid[free])
    for b in range(1, model.nbody):
        parent = b
        while parent:
            if parent == root:
                model.body_gravcomp[b] = 1.0
                break
            parent = int(model.body_parentid[parent])

    # Only the distal index and thumb joints are free to move.
    fingers = {}
    for finger in ('index', 'thumb'):
        ids = [model.joint(f'{finger}_{k}').id for k in (3, 4)]
        fingers[finger] = (model.jnt_qposadr[ids], model.jnt_dofadr[ids],
                           int(model.jnt_bodyid[ids[-1]]))
        for k in (3, 4):
            a = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f'{finger}_{k}')
            if a >= 0:
                model.actuator_gainprm[a, :] = 0
                model.actuator_biasprm[a, :] = 0
    dynamic = {int(d) for _, dofs, _ in fingers.values() for d in dofs}
    jac = np.zeros((3, model.nv))
    wrench = np.zeros(6)

    def hold_pose(grasp=False):
        # Fix the hand root and the unused finger joints.
        data.qpos[q:q+3] = position
        data.qpos[q+3:q+7] = orientation
        data.qvel[v:v+6] = 0
        for qa, da, value in joints:
            if not grasp or da not in dynamic:
                data.qpos[qa] = value
                data.qvel[da] = 0

    def contact_samples(finger):
        samples = []
        for k in range(data.ncon):
            c = data.contact[k]
            if c.efc_address < 0:
                continue
            b1, b2 = model.geom_bodyid[c.geom1], model.geom_bodyid[c.geom2]
            other = b2 if b1 == block else b1 if b2 == block else -1
            if other < 0 or not model.body(other).name.startswith(finger):
                continue
            mujoco.mj_contactForce(model, data, k, wrench)
            if wrench[0] > 0:
                normal = c.frame[:3].copy() * (1 if b2 == block else -1)
                samples.append((other, c.pos.copy(), normal, float(wrench[0])))
        return samples

    bilateral_time = 0.0
    desired = FIRST_CONTACT_FORCE
    close_targets = {f: data.qpos[qa].copy() for f, (qa, _, _) in fingers.items()}
    closed_targets = {}
    for f in fingers:
        limits = np.deg2rad(INDEX_CLOSE_DEG if f == "index" else THUMB_CLOSE_DEG)
        for i, k in enumerate((3, 4)):
            j = model.joint(f'{f}_{k}').id
            if model.jnt_limited[j]:
                limits[i] = np.clip(limits[i], *model.jnt_range[j])
        closed_targets[f] = limits

    recovery_targets = {}

    def grasp_step(opening=False):
        nonlocal bilateral_time, desired
        samples = {f: contact_samples(f) for f in fingers}
        forces = {f: sum(c[3] for c in samples[f]) for f in fingers}
        bilateral = min(forces.values()) >= CONTACT_MIN
        bilateral_time = min(FORCE_RAMP_TIME, bilateral_time + dt) if bilateral else max(0.0, bilateral_time - 0.25 * dt)
        desired = FIRST_CONTACT_FORCE + (GRIP_FORCE - FIRST_CONTACT_FORCE) * bilateral_time / FORCE_RAMP_TIME
        if phase in ('pull', 'hold'):
            desired = GRIP_FORCE
        for finger, (qa, dofs, body) in fingers.items():
            angles = data.qpos[qa]
            # Maintain a persistent closing target, even during contact loss.
            close_targets[finger] += np.clip(
                (recovery_targets[finger] if opening else closed_targets[finger]) - close_targets[finger],
                -(np.deg2rad(60) if opening else CLOSE_SPEED) * dt,
                (np.deg2rad(60) if opening else CLOSE_SPEED) * dt)
            tau = CLOSE_KP * (close_targets[finger] - angles)
            measured = forces[finger]
            if measured >= CONTACT_MIN and not opening:
                command = np.clip(desired - measured, 0.0, GRIP_FORCE)
                for b, point, normal, weight in samples[finger]:
                    mujoco.mj_jac(model, data, jac, None, point, b)
                    tau += jac[:, dofs].T @ (normal * command * weight / measured)
            tau -= DAMPING * data.qvel[dofs]
            data.qfrc_applied[dofs] = np.clip(tau, -TORQUE_LIMIT, TORQUE_LIMIT)
        return forces

    hold_pose()
    mujoco.mj_forward(model, data)
    for _ in range(round(2.0 / dt)):
        hold_pose()
        mujoco.mj_step(model, data)
    hold_pose()
    mujoco.mj_forward(model, data)
    shift = data.geom_xpos[g] - center
    target += shift
    position += shift
    center = data.geom_xpos[g].copy()
    phase = 'approach'
    ready = 0.0
    last_log = 0.0
    reference = center.copy()
    pull_start = None
    pull_direction = outward.copy()
    pull_begin = 0.0
    grasp_begin = 0.0
    filtered = np.zeros(2)
    lost_time = 0.0
    slip_origin = 0.0
    recovery_count = 0
    recovery_begin = 0.0
    recovery_position = None
    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.lookat[:] = center
        viewer.cam.distance = 0.55
        while viewer.is_running():
            tick = time.perf_counter()
            steps = max(1, round(1 / 60 / dt))
            with viewer.lock():
                for _ in range(steps):
                    if phase == 'approach':
                        delta = target - position
                        distance = np.linalg.norm(delta)
                        if distance <= MOVE_SPEED * dt:
                            position[:] = target
                            phase = 'grasp'
                            grasp_begin = data.time
                            reference = data.geom_xpos[g].copy()
                            print('Phase: grasp', flush=True)
                        else:
                            position += MOVE_SPEED * dt * delta / distance
                    hold_pose(phase != 'approach')
                    mujoco.mj_forward(model, data)
                    if phase in ('grasp', 'pull', 'hold', 'regrasp_open', 'regrasp_return', 'regrasp_close'):
                        forces = grasp_step(phase in ('regrasp_open', 'regrasp_return'))
                        fi, ft = forces['index'], forces['thumb']
                        filtered[:] += (1 - np.exp(-dt / 0.05)) * (np.array([fi, ft]) - filtered)
                        shift = np.linalg.norm(data.geom_xpos[g] - reference)
                        # Force and displacement are monitored but do not abort the grasp.
                        # Start retracting after a fixed closing interval.
                        if phase == 'grasp' and data.time - grasp_begin >= GRASP_DURATION:
                            print(f'Pull start forces: index={fi:.3f} N thumb={ft:.3f} N', flush=True)
                            phase = 'pull'
                            pull_start = position.copy()
                            pull_begin = data.time
                            reference = data.geom_xpos[g].copy()
                            print('Phase: pull', flush=True)
                        if phase == 'grasp' and data.time - grasp_begin >= GRASP_TIMEOUT:
                            phase = 'failed'
                            print('Grasp timeout: bilateral grip not established', flush=True)
                        if data.time - last_log >= 0.25:
                            last_log = data.time
                            print(f'index angles={np.rad2deg(data.qpos[fingers["index"][0]]).round(1)} deg | limits={np.rad2deg(closed_targets["index"]).round(1)} deg', flush=True)
                            print(f'{phase}: index={fi:.3f} N thumb={ft:.3f} N | target={desired:.3f} N | ramp={bilateral_time:.2f} s', flush=True)
                        if phase in ('pull', 'regrasp_open', 'regrasp_return', 'regrasp_close') and data.time - pull_begin > PULL_TIMEOUT:
                            phase = 'failed'
                            print('Pull/regrasp timeout', flush=True)
                        if phase == 'regrasp_open' and data.time - recovery_begin >= REGRASP_OPEN_TIME:
                            phase = 'regrasp_return'
                        if phase == 'regrasp_return':
                            delta = recovery_position - position
                            distance = np.linalg.norm(delta)
                            if distance <= REGRASP_SPEED * dt:
                                position[:] = recovery_position
                                phase = 'regrasp_close'
                                recovery_begin = data.time
                                bilateral_time = 0.0
                                print('Phase: regrasp_close', flush=True)
                            else:
                                position += delta / distance * REGRASP_SPEED * dt
                                hold_pose(True)
                                data.qvel[v:v+3] = delta / distance * REGRASP_SPEED
                        if phase == 'regrasp_close' and data.time - recovery_begin >= REGRASP_CLOSE_TIME:
                            phase = 'pull'
                            slip_origin = float(((position - pull_start) - (data.geom_xpos[g] - reference)) @ pull_direction)
                            lost_time = 0.0
                            print(f'Phase: pull resumed | retry={recovery_count}', flush=True)
                        if phase == 'pull':
                            travelled = float((position - pull_start) @ pull_direction)
                            remaining = PULL_DISTANCE - travelled
                            progress = float((data.geom_xpos[g] - reference) @ pull_direction)
                            slip = travelled - progress - slip_origin
                            lost_time = lost_time + dt if slip >= SLIP_THRESHOLD else 0.0
                            if lost_time >= SLIP_CONFIRM and recovery_count < MAX_REGRASPS:
                                recovery_count += 1
                                recovery_begin = data.time
                                phase = 'regrasp_open'
                                # Return toward the moving block, not the original tower pose.
                                back = min(MAX_REGRASP_RETURN, max(0.0, travelled - progress))
                                recovery_position = position - back * pull_direction
                                for f, (qa, _, _) in fingers.items():
                                    angles = data.qpos[qa].copy()
                                    open_angle = max(0.0, float(np.mean(angles)) - np.deg2rad(REGRASP_OPEN_DEG))
                                    recovery_targets[f] = np.full(2, open_angle)
                                    close_targets[f] = angles
                                print(f'Slip={slip*1000:.1f} mm | regrasp {recovery_count} | return={back*1000:.1f} mm', flush=True)
                            elif lost_time >= SLIP_CONFIRM:
                                phase = 'failed'
                                print('Regrasp retry limit reached', flush=True)
                            elif remaining <= 1e-6:
                                phase = 'hold'
                                print(f'Hand travel completed: block moved {progress*1000:.1f} mm | extraction={progress >= PULL_DISTANCE-0.002}', flush=True)
                            elif data.time - pull_begin > PULL_TIMEOUT:
                                phase = 'failed'
                                print('Pull timeout', flush=True)
                            else:
                                # Always retract, even if contact is lost.
                                step_distance = min(PULL_SPEED * dt, remaining)
                                position += pull_direction * step_distance
                                hold_pose(True)
                                data.qvel[v:v+3] = (step_distance / dt) * pull_direction
                                if data.time - last_log < dt:
                                    print(f'Hand={travelled*1000:.1f} mm | Block={progress*1000:.1f} mm', flush=True)
                        if phase != 'failed':
                            mujoco.mj_step(model, data)
                    if phase == 'failed':
                        data.qfrc_applied[:] = 0
                        break
                hold_pose(phase != 'approach')
                mujoco.mj_forward(model, data)
            viewer.sync()
            time.sleep(max(0, steps * dt - (time.perf_counter() - tick)))

if __name__ == '__main__':
    main()
