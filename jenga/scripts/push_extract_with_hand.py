"""Experimental MuJoCo Jenga: index push, then index+thumb grip and pull.

Place next to jenga_with_hand.xml. The hand is teleported between phases.
Grip alignment is heuristic and must be tuned to the hand mesh/actuators.
"""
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
TARGET_BLOCK = 'b6_1'
PUSH_SPEED = 0.05
PUSH_Z_OFFSET = -0.006  # Raise push contact by 3 mm
PULL_SPEED = 0.025
INITIAL_GAP = 0.05
MAX_FIRST_PUSH = 0.1
MAX_PULL = 0.22
GRIP_SETTLE_STEPS = 180
GRIP_OPEN_STEPS = 70
GRIP_CLOSE_STEPS = 180
EXTRACTION_MARGIN = 0.012
# Approximate local fingertip marker offsets. Replace with actual fingertip sites if available.
INDEX_TIP_OFFSET = np.array([-0.015, 0.007, 0.0])
THUMB_TIP_OFFSET = np.zeros(3)
FINGERS = {
    'index': {'index_1': 0, 'index_2': 0, 'index_3': 0, 'index_4': 0},
    'middle': {'middle_1': 0, 'middle_2': 90, 'middle_3': 110, 'middle_4': 110},
    'ring': {'ring_1': 0, 'ring_2': 90, 'ring_3': 110, 'ring_4': 110},
    'pinky': {'pinky_1': 0, 'pinky_2': 90, 'pinky_3': 110, 'pinky_4': 110},
    'thumb': {'thumb_mcp': -90, 'thumb_2': 0, 'thumb_3': 90, 'thumb_4': 90},
}
# Must be tuned to actual hand geometry. Values are joint targets in degrees.
OPEN_GRIP = {'index_1': 0, 'index_2': 0, 'index_3': 0, 'index_4': 0,
             'thumb_mcp': -90, 'thumb_2': 0, 'thumb_3': 0, 'thumb_4': 0}
CLOSED_GRIP = {'index_1': 0, 'index_2': 25, 'index_3': 35, 'index_4': 20,
               'thumb_mcp': -60, 'thumb_2': 25, 'thumb_3': 35, 'thumb_4': 25}

def objid(model, kind, name):
    i = mujoco.mj_name2id(model, kind, name)
    if i < 0:
        raise ValueError(f'Missing {name} in XML')
    return i

def children(model, root):
    out = set()
    for b in range(model.nbody):
        p = b
        while p:
            if p == root:
                out.add(b)
                break
            p = int(model.body_parentid[p])
    return out

def finger_geoms(model, finger):
    bodies = set()
    for b in range(model.nbody):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or ''
        if finger in name.lower():
            bodies |= children(model, b)
    return {g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in bodies or
            finger in (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or '').lower()}

def touching(data, aa, bb):
    return any((int(c.geom1) in aa and int(c.geom2) in bb) or
               (int(c.geom2) in aa and int(c.geom1) in bb)
               for c in data.contact[:data.ncon])

def joint_target(model, data, name, angle):
    jid = objid(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
    if aid >= 0:
        low, high = model.actuator_ctrlrange[aid]
        if model.actuator_ctrllimited[aid]:
            angle = float(np.clip(angle, low, high))
        data.ctrl[aid] = angle
    else:
        data.qpos[model.jnt_qposadr[jid]] = angle

def apply_pose(model, data, pose):
    for name, deg in pose.items():
        joint_target(model, data, name, math.radians(deg))

def interpolate_pose(model, data, pose_a, pose_b, fraction):
    apply_pose(model, data, {name: (1-fraction)*pose_a[name] + fraction*pose_b[name]
                             for name in pose_a})

def set_hand_at(model, data, qadr, dadr, anchor_joint, target, quat):
    data.qpos[qadr+3:qadr+7] = quat
    mujoco.mj_forward(model, data)
    delta = target - (data.xanchor[anchor_joint].copy() + INDEX_TIP_OFFSET)
    data.qpos[qadr:qadr+3] += delta
    data.qvel[dadr:dadr+6] = 0
    mujoco.mj_forward(model, data)

def block_frame(model, data, geom):
    center = data.geom_xpos[geom].copy()
    rotation = data.geom_xmat[geom].reshape(3, 3)
    sizes = model.geom_size[geom]
    k = int(np.argmax(sizes))
    axis = rotation[:, k].copy()
    axis /= np.linalg.norm(axis)
    # Narrowest of the two transverse axes is used as the nominal gripping axis.
    other = [i for i in range(3) if i != k]
    width_index = min(other, key=lambda i: sizes[i])
    width_axis = rotation[:, width_index].copy()
    return center, axis, width_axis, float(sizes[k]), float(sizes[width_index])

def main():
    model = mujoco.MjModel.from_xml_path(str(XML_PATH))
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    hand = objid(model, mujoco.mjtObj.mjOBJ_BODY, 'base')
    free = objid(model, mujoco.mjtObj.mjOBJ_JOINT, 'hand_freejoint')
    qadr, dadr = int(model.jnt_qposadr[free]), int(model.jnt_dofadr[free])
    index_anchor = objid(model, mujoco.mjtObj.mjOBJ_JOINT, 'index_4')
    block = objid(model, mujoco.mjtObj.mjOBJ_BODY, TARGET_BLOCK)
    geoms = np.flatnonzero(model.geom_bodyid == block)
    if not len(geoms):
        raise RuntimeError('Target block has no geom')
    geom = int(geoms[0])
    for b in children(model, hand):
        model.body_gravcomp[b] = 1.0
    apply_pose(model, data, {k: v for finger in FINGERS.values() for k,v in finger.items()})
    for finger in FINGERS.values():
        for name, deg in finger.items():
            j = objid(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            data.qpos[model.jnt_qposadr[j]] = math.radians(deg)
    mujoco.mj_forward(model, data)
    center, axis, width_axis, half_len, half_width = block_frame(model, data, geom)
    initial_min = float(np.dot(center, axis) - half_len)
    initial_max = float(np.dot(center, axis) + half_len)
    initial_quat = data.qpos[qadr+3:qadr+7].copy()
    rot = np.zeros(4)
    mujoco.mju_axisAngle2Quat(rot, np.array([0., 0., 1.]), np.pi/2)
    push_quat = np.zeros(4)
    mujoco.mju_mulQuat(push_quat, rot, initial_quat)
    first_face = center - half_len*axis
    set_hand_at(model, data, qadr, dadr, index_anchor,
                first_face - INITIAL_GAP*axis + np.array([0., 0., PUSH_Z_OFFSET]), push_quat)
    push_base_z = float(data.qpos[qadr+2])
    mid_geoms = finger_geoms(model, 'middle')
    idx_geoms = finger_geoms(model, 'index')
    thumb_geoms = finger_geoms(model, 'thumb')
    hand_bodies = children(model, hand)
    tower_geoms = {g for g in range(model.ngeom)
                   if int(model.geom_bodyid[g]) not in hand_bodies and
                   (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY,
                                      int(model.geom_bodyid[g])) or '').startswith('b')}
    target_geoms = set(map(int, geoms))
    print(f'Middle geoms={len(mid_geoms)}, index geoms={len(idx_geoms)}, thumb geoms={len(thumb_geoms)}')
    if not mid_geoms or not idx_geoms or not thumb_geoms:
        raise RuntimeError('Finger geometry not found: inspect XML names')
    phase, distance, step_count = 'push', 0.0, 0
    pull_dir = axis.copy()  # Same direction as first push, NOT the reverse.
    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.lookat[:] = center
        viewer.cam.distance = 0.65
        while viewer.is_running() and phase != 'done':
            if phase == 'push':
                if touching(data, mid_geoms, tower_geoms):
                    print(f'Middle finger contacted tower at {distance:.3f} m; stop and switch to grip')
                    data.qvel[dadr:dadr+6] = 0
                    phase = 'open'
                    step_count = 0
                elif distance >= MAX_FIRST_PUSH:
                    print('First push safety limit reached; no middle-finger contact')
                    phase = 'done'
                else:
                    data.qpos[qadr+2] = push_base_z
                    data.qpos[qadr+3:qadr+7] = push_quat
                    data.qvel[dadr:dadr+3] = axis*PUSH_SPEED
                    data.qvel[dadr+2:dadr+6] = 0
                    mujoco.mj_forward(model, data)
                    mujoco.mj_step(model, data)
                    data.qpos[qadr+2] = push_base_z
                    data.qpos[qadr+3:qadr+7] = push_quat
                    data.qvel[dadr+2:dadr+6] = 0
                    mujoco.mj_forward(model, data)
                    distance += PUSH_SPEED*model.opt.timestep
            elif phase == 'open':
                # Move hand clear of tower before changing finger pose.
                data.qvel[dadr:dadr+6] = 0
                interpolate_pose(model, data,
                                 {k:v for k,v in FINGERS['index'].items()} | FINGERS['thumb'],
                                 OPEN_GRIP, min(1., (step_count+1)/GRIP_OPEN_STEPS))
                mujoco.mj_step(model, data)
                step_count += 1
                if step_count >= GRIP_OPEN_STEPS:
                    phase = 'reposition'
            elif phase == 'reposition':
                # Approach the protruding +axis end. Index is aligned near one side
                # of the block; the thumb should lie on the opposite side after
                # tuning hand orientation and finger joint targets to your mesh.
                center_now, axis_now, width_now, half_now, half_w_now = block_frame(model, data, geom)
                exposed_face = center_now + half_now*axis_now
                # The fingertip is placed slightly beyond the exposed end and
                # to one side, so the fingers can close around the protruding block.
                grip_target = exposed_face + 0.012*axis_now + (half_w_now + 0.007)*width_now
                # Rotate hand 180 degrees relative to first push to face the exposed end.
                flip = np.zeros(4)
                mujoco.mju_axisAngle2Quat(flip, np.array([0., 0., 1.]), np.pi)
                grip_quat = np.zeros(4)
                mujoco.mju_mulQuat(grip_quat, flip, push_quat)
                set_hand_at(model, data, qadr, dadr, index_anchor, grip_target, grip_quat)
                print('Repositioned at exposed end; check index/thumb alignment visually')
                step_count = 0
                phase = 'close'
            elif phase == 'close':
                interpolate_pose(model, data, OPEN_GRIP, CLOSED_GRIP,
                                 min(1., (step_count+1)/GRIP_CLOSE_STEPS))
                data.qvel[dadr:dadr+6] = 0
                mujoco.mj_step(model, data)
                step_count += 1
                if step_count >= GRIP_CLOSE_STEPS:
                    print('Grip closing finished. Index contact:', touching(data, idx_geoms, target_geoms),
                          'thumb contact:', touching(data, thumb_geoms, target_geoms))
                    if not (touching(data, idx_geoms, target_geoms) and
                            touching(data, thumb_geoms, target_geoms)):
                        print('WARNING: two-finger grip not confirmed; stopping rather than pulling')
                        phase = 'done'
                    else:
                        phase, distance = 'pull', 0.0
                        print('Both fingers contact block; pulling outward')
            elif phase == 'pull':
                # Stop if either grip contact is lost; prevents blindly dragging hand.
                if not (touching(data, idx_geoms, target_geoms) and
                        touching(data, thumb_geoms, target_geoms)):
                    print('Grip lost during pull; stopping')
                    phase = 'done'
                elif distance >= MAX_PULL:
                    print('Pull distance limit reached; extraction not confirmed')
                    phase = 'done'
                else:
                    data.qvel[dadr:dadr+3] = pull_dir*PULL_SPEED
                    data.qvel[dadr+3:dadr+6] = 0
                    mujoco.mj_step(model, data)
                    distance += PULL_SPEED*model.opt.timestep
                    now = float(np.dot(data.geom_xpos[geom], axis))
                    if now - half_len > initial_max + EXTRACTION_MARGIN:
                        print('EXTRACTED: block cleared its original tower span')
                        phase = 'done'
            viewer.sync()
            time.sleep(model.opt.timestep)
        data.qvel[dadr:dadr+6] = 0
        print('Finished. Close viewer to exit.')
        while viewer.is_running():
            viewer.sync()
            time.sleep(0.02)

if __name__ == '__main__':
    main()
