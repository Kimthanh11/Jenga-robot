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

TARGET_BLOCK = "b8_3"
COLLISION_MARGIN = 0.002
PENETRATION_TOL = 0.0005
STEP = 0.002
POSTURE_GAIN = 0.0

APPROACH_DISTANCE = 0.05

HOME_Q = np.array([
    0.0, -0.5, 0.0, -2.0,
    0.0, 1.8, 0.0
])

FINGERS = {
    # Index
    "index_1": 0,
    "index_2": 30,
    "index_3": 0,
    "index_4": 0,

    # Middle
    "middle_1": 0,
    "middle_2": 75,
    "middle_3": 65,
    "middle_4": 65,

    # Ring
    "ring_1": 0,
    "ring_2": 75,
    "ring_3": 65,
    "ring_4": 65,

    # Pinky
    "pinky_1": 0,
    "pinky_2": 75,
    "pinky_3": 65,
    "pinky_4": 65,

    # Thumb
    "thumb_mcp": -90,
    "thumb_2": 35,
    "thumb_3": 45,
    "thumb_4": 45,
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

    
    spec = mujoco.MjSpec.from_file(str(XML_PATH))

    for finger in [
        "index2",
        "middle2",
        "ring2",
        "pinky2",
        "thumb2",
    ]:
        if any({e.bodyname1, e.bodyname2} == {"base", finger} for e in spec.excludes):
            continue
        spec.add_exclude(
            bodyname1="base",
            bodyname2=finger,
        )

    model = spec.compile()

    print("Loaded XML:", XML_PATH.resolve())
    print("Number of exclusions:", model.nexclude)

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

    length_dir = R[:, length_axis].copy()
    GAP = 0.005
    # Contact near the exposed edge of each short end, not inside the tower.
    center = initial_center + 0.65 * size[width_axis] * outward
    ends = np.array([center + size[length_axis]*length_dir,
                     center - size[length_axis]*length_dir])
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    tip_bodies = [model.body(f"{f}4").id for f in ("index", "thumb")]
    tip_local = []
    for f, b in zip(("index", "thumb"), tip_bodies):
        sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f+"_tip")
        if sid >= 0 and model.site_bodyid[sid] == b:
            tip_local.append(model.site_pos[sid].copy())
        else:
            j3, j4 = [model.joint(f+"_"+str(i)).id for i in (3,4)]
            v = data.xanchor[j4]-data.xanchor[j3]
            v /= np.linalg.norm(v)
            point = data.xanchor[j4]+0.015*v
            tip_local.append(data.xmat[b].reshape(3,3).T @ (point-data.xpos[b]))
            print("WARNING: estimated fingertip for", f)
    def tips():
        return np.array([data.xpos[b]+data.xmat[b].reshape(3,3)@p
                         for b,p in zip(tip_bodies,tip_local)])

    # Recompute posture in world coordinates using the current XML base.
    wrist = int(model.jnt_bodyid[joints[-1]])
    def fk(q):
        data.qpos[qadr] = q
        mujoco.mj_forward(model, data)
        return data.xpos[wrist].copy(), data.xmat[wrist].reshape(3, 3).copy()

    def penetrations():
        return {tuple(sorted((int(c.geom1), int(c.geom2))))
                for c in data.contact[:data.ncon]
                if c.dist < -PENETRATION_TOL}

    def report_penetrations(label):
        print(label)
        for a, b in sorted(penetrations()):
            ba = model.body(int(model.geom_bodyid[a])).name
            bb = model.body(int(model.geom_bodyid[b])).name
            print(f"  {a} ({ba}) <-> {b} ({bb})")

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

    # Fixed-length collision residual: aggregate detected contacts per geom.
    # This respects MuJoCo collision filtering and avoids changing the
    # residual dimension as contacts appear or disappear.
    robot_set = set(robot_geoms)
    def collision_residual():
        penalty = np.zeros(model.ngeom)
        for c in data.contact[:data.ncon]:
            a, b = int(c.geom1), int(c.geom2)
            if a not in robot_set and b not in robot_set:
                continue
            depth = max(0., COLLISION_MARGIN - float(c.dist))
            penalty[a] = max(penalty[a], depth)
            penalty[b] = max(penalty[b], depth)
        return 5.0 * penalty / 0.001

    rng = np.random.default_rng(42)
    floor_margin = 0.005
    finger_names = ["index_1", "index_2", "index_3", "thumb_mcp", "thumb_2", "thumb_3"]
    fj = np.array([model.joint(n).id for n in finger_names])
    fa = np.array([model.actuator(n).id for n in finger_names])
    fq = model.jnt_qposadr[fj]
    flo, fhi = model.jnt_range[fj].T.copy()
    for i,a in enumerate(fa):
        if model.actuator_ctrllimited[a]:
            flo[i] = max(flo[i], model.actuator_ctrlrange[a,0])
            fhi[i] = min(fhi[i], model.actuator_ctrlrange[a,1])
    coupled = [(2, model.joint("index_4").id), (5, model.joint("thumb_4").id)]
    for i,j in coupled:
        flo[i] = max(flo[i], model.jnt_range[j,0])
        fhi[i] = min(fhi[i], model.jnt_range[j,1])
    lo, hi = np.r_[lower,flo], np.r_[upper,fhi]
    x0 = np.clip(np.r_[HOME_Q,data.qpos[fq]],lo,hi)
    def apply(x):
        data.qpos[fq] = x[7:]
        for i,j in coupled:
            data.qpos[model.jnt_qposadr[j]] = x[7+i]
        fk(x[:7])
    def valid_collision():
        cl = clearances()
        return not penetrations() and (not len(cl) or min(cl)>=floor_margin)
    def solve(goals, ref, seeds, fixed_arm=False, fixed_hand=False):
        best = None
        def expand(y):
            return np.r_[ref[:7],y] if fixed_arm else (np.r_[y,ref[7:]] if fixed_hand else y)
        def residual(y):
            x = expand(y)
            apply(x)
            return np.r_[((tips()-goals)/0.001).ravel(),
                         np.maximum(0.,floor_margin-clearances())/0.001,
                         collision_residual(),
                         max(0., -np.dot(data.xpos[wrist]-center,outward))/0.005,
                         0.03*(x-ref)]
        sl = slice(7,None) if fixed_arm else (slice(0,7) if fixed_hand else slice(None))
        for seed in seeds:
            sol = least_squares(residual,np.clip(seed[sl],lo[sl],hi[sl]),
                                bounds=(lo[sl],hi[sl]),max_nfev=350)
            x = expand(sol.x).copy()
            apply(x)
            err = np.linalg.norm(tips()-goals,axis=1)
            ok = max(err)<=(0.004 if fixed_arm else 0.002) and valid_collision()
            rank = (not ok, np.linalg.norm(sol.fun))
            if best is None or rank<best[0]: best = (rank,x,err)
            if ok: break
        apply(best[1])
        return best[1], not best[0][0], best[2]
    print("Block length (mm):", 2000*size[length_axis])
    print("Initial fingertip opening (mm):",1000*np.linalg.norm(np.diff(tips(),axis=0)))
    def segment_ok(a,b):
        for t in np.linspace(0,1,max(3,int(np.ceil(np.max(abs(b-a))/0.02))+1)):
            apply(a+t*(b-a))
            if not valid_collision(): return False
        return True

    plan = None
    for sign in (1,-1):
        ordered = ends if sign==1 else ends[::-1]
        dirs = np.array([sign*length_dir,-sign*length_dir])
        pre = ordered + GAP*dirs
        # Find the final open configuration first; freeze it during approach.
        for attempt in range(12):
            seed = x0 if attempt==0 else rng.uniform(lo,hi)
            opened,ok,err = solve(pre,x0,[seed])
            if not ok: continue
            closed,ok,err = solve(ordered,opened,[opened]+[opened+rng.normal(0,.1,13) for _ in range(8)],True)
            if not ok or not segment_ok(opened,closed): continue
            reverse = [opened.copy()]
            for offset in np.linspace(0,APPROACH_DISTANCE,26)[1:]:
                prev = reverse[-1]
                nxt,ok,err = solve(pre+offset*outward,prev,[prev]+[prev+rng.normal(0,.08,13) for _ in range(4)],fixed_hand=True)
                if not ok or not segment_ok(prev,nxt): break
                reverse.append(nxt.copy())
            if len(reverse)!=26: continue
            path = reverse[::-1]
            home_open = np.r_[x0[:7],opened[7:]]
            if not segment_ok(x0,home_open): continue
            # Search a simple collision-checked joint-space transfer from home.
            transfer = None
            if segment_ok(home_open,path[0]):
                transfer = [path[0]]
            else:
                for _ in range(100):
                    mid = np.r_[rng.uniform(lower,upper),opened[7:]]
                    if segment_ok(home_open,mid) and segment_ok(mid,path[0]):
                        transfer = [mid,path[0]]
                        break
            if transfer is None: continue
            plan = (path,closed,ordered,dirs,home_open,transfer)
            break
        if plan is not None: break
    if plan is None:
        report_penetrations("Last IK penetrations:")
        raise RuntimeError("No collision-checked fixed-hand path from HOME. Try another home pose or grasp seed.")
    path,closed,ordered,dirs,home_open,transfer = plan
    print("Open finger angles (deg):",np.rad2deg(home_open[7:]))
    print("Close finger angles (deg):",np.rad2deg(closed[7:]))
    apply(x0)
    data.qvel[:] = 0
    data.ctrl[actuators] = x0[:7]
    data.ctrl[fa] = x0[7:]
    mujoco.mj_forward(model,data)
    def pinch_contacts():
        hits = set()
        for c in data.contact[:data.ncon]:
            if gid not in (c.geom1,c.geom2) or c.dist>0.0005: continue
            other = c.geom2 if c.geom1==gid else c.geom1
            name = model.body(int(model.geom_bodyid[other])).name.lower()
            for i,f in enumerate(("index","thumb")):
                # Verify contact near the assigned short end.
                if name.startswith(f) and np.dot(c.pos-data.geom_xpos[gid],dirs[i]) >= size[length_axis]-0.008:
                    hits.add(f)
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

    phase = "open"
    elapsed = 0.
    dt = model.opt.timestep
    k = 0
    transfer_start = home_open[:7].copy()
    grasp_q = path[-1][:7].copy()
    opened = path[-1][7:]
    close_goal = np.clip(closed[7:]+0.15*(closed[7:]-opened),flo,fhi)
    distance = 0.
    stable = 0.
    with mujoco.viewer.launch_passive(model,data) as viewer:
        viewer.cam.lookat[:] = [0,-0.25,0.3]
        viewer.cam.distance = 1.3
        while viewer.is_running():
            start = time.perf_counter()
            with viewer.lock():
                elapsed += dt
                hits = pinch_contacts()
                if phase == "open":
                    data.ctrl[actuators] = x0[:7]
                    alpha = min(1.,elapsed/3.)
                    data.ctrl[fa] = x0[7:]+alpha*(home_open[7:]-x0[7:])
                    if alpha==1 and np.max(abs(data.qpos[fq]-home_open[7:]))<0.05:
                        phase,elapsed,k = "move_arm",0.,0
                    elif elapsed>12:
                        print("\\nOpen timeout:",np.rad2deg(data.qpos[fq]-home_open[7:]))
                        phase = "abort"
                elif phase == "move_arm":
                    goal = transfer[k][:7]
                    duration = max(2.,np.max(abs(goal-transfer_start))/0.25)
                    alpha = min(1.,elapsed/duration)
                    data.ctrl[actuators] = transfer_start+alpha*(goal-transfer_start)
                    data.ctrl[fa] = home_open[7:]
                    if alpha==1 and np.max(abs(data.qpos[qadr]-goal))<0.025:
                        transfer_start = goal.copy()
                        k += 1
                        elapsed = 0.
                        if k==len(transfer):
                            phase,k = "approach",0
                    elif elapsed>duration+10:
                        print("\\nArm transfer timeout")
                        phase = "abort"
                elif phase == "approach":
                    x = path[k]
                    data.ctrl[actuators] = x[:7]
                    data.ctrl[fa] = home_open[7:]
                    ae = np.max(abs(data.qpos[qadr]-x[:7]))
                    he = np.max(abs(data.qpos[fq]-home_open[7:]))
                    if ae<0.025 and he<0.05:
                        k += 1
                        elapsed = 0.
                        if k == len(path):
                            phase = "close"
                            print("\\nPregrasp reached; tip errors (mm):",1000*np.linalg.norm(tips()-(ordered+GAP*dirs),axis=1))
                    elif elapsed>10:
                        print("\\nApproach timeout; arm/hand error (deg):",np.rad2deg([ae,he]))
                        phase = "abort"
                elif phase == "close":
                    data.ctrl[actuators] = grasp_q
                    alpha = min(1.,elapsed/2.)
                    data.ctrl[fa] = opened+alpha*(close_goal-opened)
                    stable = stable+dt if hits=={"index","thumb"} else 0.
                    if stable>=0.25:
                        pull_start = data.xpos[hand_body].copy()
                        pull_rotation = data.xmat[hand_body].reshape(3,3).copy()
                        phase,elapsed = "pull",0.
                        print("\nLongitudinal pinch confirmed")
                    elif elapsed>8:
                        print("\\nClosure timeout; target/actual (deg):",np.rad2deg(close_goal),np.rad2deg(data.qpos[fq]))
                        print("Tip errors (mm):",1000*np.linalg.norm(tips()-ordered,axis=1))
                        for c in data.contact[:data.ncon]:
                            if gid in (c.geom1,c.geom2):
                                other = c.geom2 if c.geom1==gid else c.geom1
                                print("Block contact:",model.body(int(model.geom_bodyid[other])).name,c.pos,c.dist)
                        phase = "abort"
                elif phase == "pull":
                    distance = min(2*size[width_axis]+0.015,distance+0.01*dt)
                    target = pull_start+distance*outward
                    dq = pull_ik(target,pull_rotation)
                    data.ctrl[actuators] = np.clip(data.qpos[qadr]+3*dq,lower,upper)
                    if (data.geom_xpos[gid]-initial_center)@outward>=2*size[width_axis]+0.005:
                        phase = "done"
                    elif elapsed>20 or (elapsed>0.3 and hits!={"index","thumb"}): phase = "abort"
                # Reject unexpected robot penetration, allowing only the intended pinch.
                for a,b in penetrations():
                    if a not in robot_set and b not in robot_set: continue
                    other = b if a==gid else a
                    name = model.body(int(model.geom_bodyid[other])).name
                    if phase in ("close","pull","done") and gid in (a,b) and name.startswith(("index","thumb")): continue
                    print("\nUnexpected penetration:",a,b)
                    phase = "abort"
                    break
                if phase in ("done","abort"):
                    print("\n",phase,"contacts:",hits,"displacement (mm):",1000*((data.geom_xpos[gid]-initial_center)@outward))
                    break
                mujoco.mj_step(model,data)
                mujoco.mj_forward(model,data)
                viewer.user_scn.ngeom = 0
                for p in tips(): add_ball(viewer.user_scn,p,[1,0,0,1])
                for p in ordered: add_ball(viewer.user_scn,p,[0,1,0,1])
            viewer.sync()
            print(f"{phase} | contacts={hits}",end="\r",flush=True)
            time.sleep(max(0,dt-(time.perf_counter()-start)))

if __name__ == "__main__":
    main()
