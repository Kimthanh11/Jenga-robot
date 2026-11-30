import csv
import json
import xml.etree.ElementTree as ET
LAYERS = 9
BLOCKS_PER_LAYER = 3
OUTPUT_FILE = "jenga.xml"

def generate_test_tower():
    """Generate one standard tower with 9 layers and 27 blocks."""
    blocks = []

    for layer in range(1, LAYERS + 1):
        z = 0.0155 + (layer - 1) * 0.0305
        yaw = 0 if layer % 2 == 1 else 90

        if yaw == 0:
            positions = [(-0.0505, 0), (0, 0), (0.0505, 0)]
        else:
            positions = [(0, 0.0505), (0, 0), (0, -0.0505)]

        for slot, (x, y) in enumerate(positions, start=1):
            blocks.append({
                "layer": layer,
                "slot": slot,
                "x": x,
                "y": y,
                "z": z,
                "yaw": yaw,
            })

    return blocks


blocks = generate_test_tower()


BLOCK_SIZE = (0.05, 0.15, 0.03)  # Full dimensions in metres
PLANE_SIZE = (0.3, 0.3, 0.01)
FRICTION = (0.32, 0.04, 0.001)


def vec(values):
    return " ".join(f"{value:g}" for value in values)


root = ET.Element("mujoco", model="jenga_9_layer_test")
ET.SubElement(root, "compiler", angle="degree", coordinate="local")
ET.SubElement(
    root,
    "option",
    gravity="0 0 -9.81",
    timestep="0.002",
    iterations="200",
    solver="Newton",
    integrator="implicitfast",
    cone="elliptic",
    impratio="5",
)

default = ET.SubElement(root, "default")
ET.SubElement(default, "geom", density="650", margin="0.0005", gap="0.0005")

world = ET.SubElement(root, "worldbody")
ET.SubElement(world, "light", diffuse=".5 .5 .5", pos="0 0 4", dir="0 0 -1")
ET.SubElement(
    world,
    "geom",
    type="plane",
    size=vec(PLANE_SIZE),
    rgba="0.96 0.93 0.73 1",
    friction="0.8 0.001 0.0001",
)

half_size = tuple(size / 2 for size in BLOCK_SIZE)

for block in blocks:
    body = ET.SubElement(
        world,
        "body",
        name=f"b{block['layer']}_{block['slot']}",
        pos=vec((block["x"], block["y"], block["z"])),
        euler=vec((0, 0, block["yaw"])),
    )
    ET.SubElement(body, "joint", type="free")
    ET.SubElement(
        body,
        "geom",
        type="box",
        size=vec(half_size),
        rgba="0.68 0.85 0.90 1",
        friction=vec(FRICTION),
    )

ET.indent(root, space="  ")
ET.ElementTree(root).write(
    OUTPUT_FILE,
    encoding="utf-8",
    xml_declaration=True,
)

print(f"Wrote {OUTPUT_FILE} with {len(blocks)} blocks")