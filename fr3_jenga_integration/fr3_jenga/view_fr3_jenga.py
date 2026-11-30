"""View assembled FR3 + Craft Hand + Jenga; no pushing controller yet."""
from pathlib import Path
import math
import time
import mujoco
import mujoco.viewer

XML = Path(__file__).with_name('jenga_with_fr3.xml')
FR3_HOME = [0, 0, 0, -1.57079, 0, 1.57079, -0.7853]
FINGERS_DEG = {
    'index_1': 0, 'index_2': 0, 'index_3': 0,
    'middle_1': 0, 'middle_2': 90, 'middle_3': 110,
    'ring_1': 0, 'ring_2': 90, 'ring_3': 110,
    'pinky_1': 0, 'pinky_2': 90, 'pinky_3': 110,
    'thumb_mcp': -45, 'thumb_2': 0, 'thumb_3': 90,
}

def set_joint(model, data, name, value):
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    if jid < 0:
        raise ValueError(f'Joint not found: {name}')
    data.qpos[model.jnt_qposadr[jid]] = value
    aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
    if aid >= 0:
        data.ctrl[aid] = value

def main():
    model = mujoco.MjModel.from_xml_path(str(XML))
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    for i, angle in enumerate(FR3_HOME, 1):
        set_joint(model, data, f'fr3v2_joint{i}', angle)
    for name, degrees in FINGERS_DEG.items():
        set_joint(model, data, name, math.radians(degrees))
    # Coupled fourth joints are constrained by equality, not separately actuated.
    for finger in ('index', 'middle', 'ring', 'pinky', 'thumb'):
        j3 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f'{finger}_3')
        j4 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f'{finger}_4')
        data.qpos[model.jnt_qposadr[j4]] = data.qpos[model.jnt_qposadr[j3]]
    mujoco.mj_forward(model, data)
    
    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.lookat[:] = [0, -0.15, 0.25]
        viewer.cam.distance = 1.7
        while viewer.is_running():
            mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(model.opt.timestep)

if __name__ == '__main__':
    main()
