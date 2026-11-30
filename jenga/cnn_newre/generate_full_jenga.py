import xml.etree.ElementTree as ET

OUTPUT_FILE = 'jenga_full_9_layers.xml'
LAYERS = 9
BLOCK_SIZE = (0.05, 0.15, 0.03)
PLANE_SIZE = (0.3, 0.3, 0.01)
FRICTION = (0.32, 0.04, 0.001)
SIDE_SPACING = 0.0505
START_Z = 0.0155
LAYER_HEIGHT = 0.0305

def vec(values):
    return ' '.join(f'{value:g}' for value in values)

root = ET.Element('mujoco', model='jenga_full_9_layers')
ET.SubElement(root, 'compiler', angle='degree', coordinate='local')
ET.SubElement(root, 'option', gravity='0 0 -9.81', timestep='0.002', iterations='200', solver='Newton', cone='pyramidal')
default = ET.SubElement(root, 'default')
ET.SubElement(default, 'geom', density='650', margin='0.0005', gap='0.0005')
world = ET.SubElement(root, 'worldbody')
ET.SubElement(world, 'light', diffuse='.5 .5 .5', pos='0 0 4', dir='0 0 -1')
ET.SubElement(world, 'geom', name='floor', type='plane', size=vec(PLANE_SIZE), rgba='0.96 0.93 0.73 1', friction='0.8 0.001 0.0001')
half_size = tuple(v / 2 for v in BLOCK_SIZE)
for layer in range(1, LAYERS + 1):
    z = START_Z + (layer - 1) * LAYER_HEIGHT
    for slot in range(1, 4):
        offset = (slot - 2) * SIDE_SPACING
        if layer % 2:
            x, y, yaw = offset, 0.0, 0.0
        else:
            x, y, yaw = 0.0, offset, 90.0
        body = ET.SubElement(world, 'body', name=f'b{layer}_{slot}', pos=vec((x,y,z)), euler=vec((0,0,yaw)))
        ET.SubElement(body, 'joint', type='free')
        ET.SubElement(body, 'geom', type='box', size=vec(half_size), rgba='0.68 0.85 0.90 1', friction=vec(FRICTION))
ET.indent(root, space='  ')
ET.ElementTree(root).write(OUTPUT_FILE, encoding='utf-8', xml_declaration=True)
print(f'Wrote {OUTPUT_FILE} with {LAYERS * 3} blocks')
