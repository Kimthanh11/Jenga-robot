"""Merge the provided Craft Hand/Jenga scene with local MuJoCo Menagerie FR3 v2.
Usage: python build_fr3_jenga.py --fr3 /path/to/franka_fr3_v2/fr3v2.xml
The merged XML is written beside this script; original files are untouched.
"""
import argparse
import copy
import math
from pathlib import Path
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent

def convert_angle_values(root):
    # Hand source uses compiler angle=degree, while FR3 uses radians.
    for elem in root.iter():
        if elem.tag == 'joint':
            for attr in ('range', 'ref'):
                if attr in elem.attrib:
                    elem.set(attr, ' '.join(f'{math.radians(float(v)):.12g}' for v in elem.get(attr).split()))
        if elem.tag in ('position', 'velocity', 'motor', 'general') and elem.get('joint'):
            for attr in ('ctrlrange',):
                if attr in elem.attrib:
                    elem.set(attr, ' '.join(f'{math.radians(float(v)):.12g}' for v in elem.get(attr).split()))
        if 'euler' in elem.attrib:
            elem.set('euler', ' '.join(f'{math.radians(float(v)):.12g}' for v in elem.get('euler').split()))
        if 'axisangle' in elem.attrib:
            values = [float(v) for v in elem.get('axisangle').split()]
            values[3] = math.radians(values[3])
            elem.set('axisangle', ' '.join(f'{v:.12g}' for v in values))

def resolve_mesh_paths(root, src):
    compiler = root.find('compiler')
    meshdir = compiler.get('meshdir', '') if compiler is not None else ''
    # For standalone source XMLs, mesh file paths are relative to meshdir/source.
    for mesh in root.findall('./asset/mesh'):
        if mesh.get('file'):
            path = Path(mesh.get('file'))
            if not path.is_absolute():
                path = (src.parent / meshdir / path).resolve()
            mesh.set('file', str(path))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--fr3', type=Path, required=True, help='Path to fr3v2.xml')
    parser.add_argument('--hand', type=Path, default=HERE / 'jenga_with_hand.xml')
    parser.add_argument('--output', type=Path, default=HERE / 'jenga_with_fr3.xml')
    parser.add_argument('--arm-x', type=float, default=0.0)
    parser.add_argument('--arm-y', type=float, default=-0.65)
    parser.add_argument('--arm-z', type=float, default=0.0)
    args = parser.parse_args()
    fr3_path = args.fr3.resolve()
    hand_path = args.hand.resolve()
    fr3 = ET.parse(fr3_path).getroot()
    scene = ET.parse(hand_path).getroot()
    resolve_mesh_paths(fr3, fr3_path)
    resolve_mesh_paths(scene, hand_path)
    convert_angle_values(scene)
    scene.set('model', 'fr3_craft_hand_jenga')
    scene.find('compiler').set('angle', 'radian')
    scene.find('compiler').set('meshdir', '')
    # Copy FR3 defaults (fr3v2/visual/collision classes) into scene's defaults.
    fr3_defaults = fr3.find('default')
    if fr3_defaults is not None:
        for node in fr3_defaults:
            scene.find('default').append(copy.deepcopy(node))
    # Copy FR3 materials and meshes.
    for node in fr3.find('asset'):
        scene.find('asset').append(copy.deepcopy(node))
    # Rename FR3's world root 'base' to avoid collision with Craft Hand base.
    fr3_base = copy.deepcopy(fr3.find('./worldbody/body[@name="base"]'))
    if fr3_base is None:
        raise ValueError('FR3 XML must contain worldbody/body[@name="base"]')
    fr3_base.set('name', 'fr3_mount')
    fr3_base.set('pos', f'{args.arm_x} {args.arm_y} {args.arm_z}')
    # Mount hand on the flange. No free joint: arm joints move the entire hand.
    hand = scene.find('./worldbody/body[@name="base"]')
    if hand is None:
        raise ValueError('Hand XML must contain worldbody/body[@name="base"]')
    scene.find('worldbody').remove(hand)
    for node in list(hand):
        if node.tag == 'freejoint' or (node.tag == 'joint' and node.get('type') == 'free'):
            hand.remove(node)
    hand.set('pos', '0 0 0')
    # Keep original hand orientation; initial mount orientation may need calibration.
    flange = fr3_base.find('.//body[@name="fr3v2_link8"]')
    if flange is None:
        raise ValueError('FR3 XML must contain fr3v2_link8')
    flange.append(hand)
    scene.find('worldbody').append(fr3_base)
    for actuator in fr3.find('actuator'):
        scene.find('actuator').append(copy.deepcopy(actuator))
    # FR3 keyframe qpos/ctrl lengths do not cover 20 hand joints and 27 free blocks.
    # Remove keyframes; use Python to set the desired home pose.
    for keyframe in scene.findall('keyframe'):
        scene.remove(keyframe)
    ET.indent(scene, space='  ')
    out = args.output.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(scene).write(out, encoding='utf-8', xml_declaration=True)
    print('Wrote:', out)
    print('FR3 mount:', (args.arm_x, args.arm_y, args.arm_z))
    print('Hand freejoint removed; hand is attached to fr3v2_link8')
    missing = [str(Path(m.get('file'))) for m in scene.findall('./asset/mesh') if m.get('file') and not Path(m.get('file')).exists()]
    if missing:
        print(f'WARNING: {len(missing)} mesh files missing. First 5:')
        for path in missing[:5]: print(' ', path)
    else:
        print('All referenced mesh files exist')

if __name__ == '__main__':
    main()
