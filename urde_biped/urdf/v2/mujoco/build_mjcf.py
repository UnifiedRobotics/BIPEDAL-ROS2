#!/usr/bin/env python3
"""Build the MuJoCo model from ../robot.urdf. Run in the gmr conda env.

  robot.urdf -> robot_mujoco.urdf -> robot_raw.xml (MuJoCo's direct conversion)
             -> urde_biped.xml (free base, floor, light, feet resting on the floor)

Meshes come from ./meshes; see decimate_meshes.py.
"""
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
SRC_URDF = HERE.parent / "robot.urdf"
MJ_URDF = HERE / "robot_mujoco.urdf"
RAW_XML = HERE / "robot_raw.xml"
OUT_XML = HERE / "urde_biped.xml"

ROOT_LINK = "hips_y"
FLOOR_CLEARANCE = 0.001  # m

MUJOCO_BLOCK = """  <mujoco>
    <compiler meshdir="meshes" balanceinertia="true" discardvisual="false" fusestatic="false"/>
  </mujoco>
"""

SCENE = """
<mujoco>
  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3" specular="0 0 0"/>
    <global azimuth="120" elevation="-20"/>
  </visual>
  <asset>
    <texture name="skybox" type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0 0 0" width="512" height="3072"/>
    <texture name="grid" type="2d" builtin="checker" mark="edge" rgb1="0.2 0.3 0.4" rgb2="0.1 0.2 0.3" markrgb="0.8 0.8 0.8" width="300" height="300"/>
    <material name="grid" texture="grid" texuniform="true" texrepeat="5 5" reflectance="0.2"/>
  </asset>
  <worldbody>
    <light name="sun" pos="0 0 3" dir="0 0 -1" directional="true"/>
    <geom name="floor" type="plane" size="0 0 0.05" material="grid"/>
  </worldbody>
</mujoco>
"""


def clean_urdf():
    text = SRC_URDF.read_text()
    text = re.sub(r"<!--.*?-->\s*", "", text, flags=re.S)
    text = re.sub(r'package://urde_biped/meshes/v2/', "", text)
    # Redundant, non-URDF attributes: the inertia tensor is symmetric.
    text = re.sub(r' i(yx|zx|zy)="[^"]*"', "", text)
    # Empty root link: the free joint goes on hips_y (the pelvis) instead.
    text = re.sub(r'\s*<link name="base_link"/>', "", text)
    text = re.sub(r'\s*<joint name="base_joint".*?</joint>', "", text, flags=re.S)
    text = re.sub(r"(<robot [^>]*>\n)", lambda m: m.group(1) + MUJOCO_BLOCK, text, count=1)
    MJ_URDF.write_text(text)


def convert_to_raw_mjcf():
    model = mujoco.MjModel.from_xml_path(str(MJ_URDF))
    mujoco.mj_saveLastXML(str(RAW_XML), model)


def lowest_point(model, data):
    lowest = np.inf
    for g in range(model.ngeom):
        mesh = model.geom_dataid[g]
        if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or mesh < 0:
            continue
        start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        world = model.mesh_vert[start:start + count] @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]
        lowest = min(lowest, world[:, 2].min())
    return lowest


def add_scene_and_free_base():
    tree = ET.parse(RAW_XML)
    root = tree.getroot()
    scene = ET.fromstring(SCENE)
    world = root.find("worldbody")
    base = world.find(f"body[@name='{ROOT_LINK}']")
    assert base is not None, f"{ROOT_LINK} is not a direct child of worldbody"
    base.insert(0, ET.Element("freejoint", name="root"))
    # MuJoCo omits the default axis when saving, but GMR's kinematics parser requires it.
    for joint in root.iter("joint"):
        joint.set("axis", joint.get("axis", "0 0 1"))

    world_children = list(scene.find("worldbody"))
    for i, element in enumerate(world_children):
        world.insert(i, element)
    root.insert(0, scene.find("visual"))
    asset = root.find("asset")
    for element in scene.find("asset"):
        asset.append(element)

    # Start the feet just above the floor.
    base.set("pos", "0 0 0")
    ET.indent(tree, space="  ")
    tree.write(OUT_XML)
    probe = mujoco.MjModel.from_xml_path(str(OUT_XML))
    data = mujoco.MjData(probe)
    mujoco.mj_forward(probe, data)
    height = FLOOR_CLEARANCE - lowest_point(probe, data)
    base.set("pos", f"0 0 {height:.4f}")
    tree.write(OUT_XML)


def main():
    clean_urdf()
    convert_to_raw_mjcf()
    add_scene_and_free_base()
    model = mujoco.MjModel.from_xml_path(str(OUT_XML))
    print(f"{OUT_XML.name}: {model.nbody - 1} bodies, {model.njnt} joints, "
          f"nq={model.nq}, nv={model.nv}, mass={mujoco.mj_getTotalmass(model):.3f} kg")


if __name__ == "__main__":
    main()
