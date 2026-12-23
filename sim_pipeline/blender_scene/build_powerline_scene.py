#!/usr/bin/env python3
"""Photorealistic Procedural Blender 4.5 builder for the video-matched powerline scene.

Run inside Blender:
  blender --background \
      --python sim_pipeline/blender_scene/build_powerline_scene.py

Produces:
  1. sim_assets/powerline_scene.blend          (editable Blender scene + animation + cameras)
  2. sim_assets/mesh_structures.ply            (towers, insulators, dampers, buildings, road, poles)
  3. sim_assets/mesh_wire_main.ply             (28 mm traversed ACSR main conductor)
  4. sim_assets/mesh_wires_parallel.ply        (parallel phases & overhead ground wires)
  5. sim_assets/mesh_terrain_foliage.ply       (valley/hillside terrain + foliage proxy canopies)
  6. sim_assets/mesh_robot_body.ply            (robot chassis in IMU frame {I} for LiDAR self-occlusion)
  7. sim_data/video_timeline.npz & sim_data/still_frames.json
"""
from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import bpy
import bmesh
from mathutils import Euler, Matrix, Quaternion, Vector
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "sim_pipeline" / "sensor_sim"))
from catenary_and_trajectory import CatenarySpan, terrain_height  # noqa: E402


def load_sim_config() -> Dict:
    cfg_path = PROJECT_ROOT / "sim_pipeline" / "config" / "sim_config.yaml"
    try:
        import yaml
        with open(cfg_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    except ImportError:
        import subprocess
        code = (
            "import yaml, json; "
            f"print(json.dumps(yaml.safe_load(open({str(cfg_path)!r}))))"
        )
        out = subprocess.check_output(["python3", "-c", code], text=True)
        return json.loads(out)


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def get_or_create_collection(name: str, parent=None) -> bpy.types.Collection:
    if name in bpy.data.collections:
        return bpy.data.collections[name]
    col = bpy.data.collections.new(name)
    if parent is None:
        bpy.context.scene.collection.children.link(col)
    else:
        parent.children.link(col)
    return col


def link_obj(obj: bpy.types.Object, col: bpy.types.Collection) -> bpy.types.Object:
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    col.objects.link(obj)
    return obj


def set_bsdf(bsdf, name: str, val) -> None:
    if name in bsdf.inputs:
        bsdf.inputs[name].default_value = val


def set_smooth(mesh: bpy.types.Mesh) -> None:
    for p in mesh.polygons:
        p.use_smooth = True


def make_pbr_material(
    name: str,
    base_color: Tuple[float, float, float, float],
    metallic: float = 0.0,
    roughness: float = 0.5,
    noise_scale: float = 0.0,
    noise_rough_amp: float = 0.0,
    noise_color_var: float = 0.0,
    transmission: float = 0.0,
    ior: float = 1.45,
    bump_strength: float = 0.0,
    bump_scale: float = 20.0,
    emission_color: Tuple[float, float, float, float] | None = None,
    emission_strength: float = 0.0,
) -> bpy.types.Material:
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (600, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (260, 0)
    set_bsdf(bsdf, "Base Color", base_color)
    set_bsdf(bsdf, "Metallic", metallic)
    set_bsdf(bsdf, "Roughness", roughness)
    set_bsdf(bsdf, "IOR", ior)
    if transmission > 0.0:
        set_bsdf(bsdf, "Transmission Weight", transmission)
    if emission_color is not None and emission_strength > 0.0:
        set_bsdf(bsdf, "Emission Color", emission_color)
        set_bsdf(bsdf, "Emission Strength", emission_strength)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    if noise_scale > 0.0 or bump_strength > 0.0:
        tex_coord = nt.nodes.new("ShaderNodeTexCoord")
        tex_coord.location = (-650, 0)

        if noise_scale > 0.0:
            noise = nt.nodes.new("ShaderNodeTexNoise")
            noise.location = (-400, 120)
            noise.inputs["Scale"].default_value = noise_scale
            noise.inputs["Detail"].default_value = 7.0
            noise.inputs["Roughness"].default_value = 0.62
            nt.links.new(tex_coord.outputs["Object"], noise.inputs["Vector"])

            if noise_color_var > 0.0:
                mix = nt.nodes.new("ShaderNodeMix")
                mix.data_type = "RGBA"
                mix.location = (-80, 220)
                c_dark = tuple(max(0.0, c * (1.0 - noise_color_var)) for c in base_color[:3]) + (1.0,)
                c_lite = tuple(min(1.0, c * (1.0 + noise_color_var)) for c in base_color[:3]) + (1.0,)
                mix.inputs[6].default_value = c_dark
                mix.inputs[7].default_value = c_lite
                nt.links.new(noise.outputs["Fac"], mix.inputs[0])
                nt.links.new(mix.outputs[2], bsdf.inputs["Base Color"])

            if noise_rough_amp > 0.0:
                mr = nt.nodes.new("ShaderNodeMapRange")
                mr.location = (-80, 0)
                mr.inputs["From Min"].default_value = 0.25
                mr.inputs["From Max"].default_value = 0.75
                mr.inputs["To Min"].default_value = max(0.05, roughness - noise_rough_amp)
                mr.inputs["To Max"].default_value = min(0.98, roughness + noise_rough_amp)
                nt.links.new(noise.outputs["Fac"], mr.inputs["Value"])
                nt.links.new(mr.outputs["Result"], bsdf.inputs["Roughness"])

        if bump_strength > 0.0:
            bnoise = nt.nodes.new("ShaderNodeTexNoise")
            bnoise.location = (-400, -180)
            bnoise.inputs["Scale"].default_value = bump_scale
            bnoise.inputs["Detail"].default_value = 9.0
            bnoise.inputs["Roughness"].default_value = 0.68
            nt.links.new(tex_coord.outputs["Object"], bnoise.inputs["Vector"])
            bump = nt.nodes.new("ShaderNodeBump")
            bump.location = (-50, -180)
            bump.inputs["Strength"].default_value = bump_strength
            nt.links.new(bnoise.outputs["Fac"], bump.inputs["Height"])
            nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    return mat


def make_terrain_material() -> bpy.types.Material:
    """Rich multi-scale southern-China hilly grass / forest floor / rocky soil shader."""
    mat = bpy.data.materials.new(name="Mat_Terrain")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (820, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (480, 0)
    set_bsdf(bsdf, "Roughness", 0.92)
    set_bsdf(bsdf, "Specular IOR Level", 0.12)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    geom.location = (-820, 120)
    sep_n = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep_n.location = (-560, 260)
    nt.links.new(geom.outputs["Normal"], sep_n.inputs["Vector"])

    # Macro vegetation color patches
    noise_macro = nt.nodes.new("ShaderNodeTexNoise")
    noise_macro.location = (-580, 30)
    noise_macro.inputs["Scale"].default_value = 0.045
    noise_macro.inputs["Detail"].default_value = 10.0
    noise_macro.inputs["Roughness"].default_value = 0.68
    nt.links.new(geom.outputs["Position"], noise_macro.inputs["Vector"])

    # Medium mottled ground breakup (eliminates smooth CGI plastic look!)
    noise_mid = nt.nodes.new("ShaderNodeTexNoise")
    noise_mid.location = (-580, -180)
    noise_mid.inputs["Scale"].default_value = 0.35
    noise_mid.inputs["Detail"].default_value = 10.0
    noise_mid.inputs["Roughness"].default_value = 0.72
    nt.links.new(geom.outputs["Position"], noise_mid.inputs["Vector"])

    mix_grass = nt.nodes.new("ShaderNodeMix")
    mix_grass.data_type = "RGBA"
    mix_grass.location = (-240, 40)
    mix_grass.inputs[6].default_value = (0.048, 0.095, 0.032, 1.0)  # deep forest moss green
    mix_grass.inputs[7].default_value = (0.145, 0.175, 0.055, 1.0)  # warm hillside meadow green
    nt.links.new(noise_macro.outputs["Fac"], mix_grass.inputs[0])

    mix_mottle = nt.nodes.new("ShaderNodeMix")
    mix_mottle.data_type = "RGBA"
    mix_mottle.location = (-20, -40)
    mix_mottle.inputs[6].default_value = (0.095, 0.088, 0.048, 1.0)  # dry grass / leaf litter
    nt.links.new(noise_mid.outputs["Fac"], mix_mottle.inputs[0])
    nt.links.new(mix_grass.outputs[2], mix_mottle.inputs[7])

    # Steep slopes reveal mottled rocky hillside soil (like video 17e0!)
    slope_map = nt.nodes.new("ShaderNodeMapRange")
    slope_map.location = (-260, 260)
    slope_map.inputs["From Min"].default_value = 0.62
    slope_map.inputs["From Max"].default_value = 0.90
    slope_map.inputs["To Min"].default_value = 0.0
    slope_map.inputs["To Max"].default_value = 1.0
    nt.links.new(sep_n.outputs["Z"], slope_map.inputs["Value"])

    mix_rock = nt.nodes.new("ShaderNodeMix")
    mix_rock.data_type = "RGBA"
    mix_rock.location = (-20, 180)
    mix_rock.inputs[6].default_value = (0.11, 0.095, 0.075, 1.0)
    mix_rock.inputs[7].default_value = (0.21, 0.185, 0.145, 1.0)
    nt.links.new(noise_mid.outputs["Fac"], mix_rock.inputs[0])

    mix_soil = nt.nodes.new("ShaderNodeMix")
    mix_soil.data_type = "RGBA"
    mix_soil.location = (220, 110)
    nt.links.new(slope_map.outputs["Result"], mix_soil.inputs[0])
    nt.links.new(mix_rock.outputs[2], mix_soil.inputs[6])
    nt.links.new(mix_mottle.outputs[2], mix_soil.inputs[7])
    nt.links.new(mix_soil.outputs[2], bsdf.inputs["Base Color"])

    # Strong multi-scale terrain bump
    noise_fine = nt.nodes.new("ShaderNodeTexNoise")
    noise_fine.location = (-240, -280)
    noise_fine.inputs["Scale"].default_value = 2.4
    noise_fine.inputs["Detail"].default_value = 12.0
    noise_fine.inputs["Roughness"].default_value = 0.75
    nt.links.new(geom.outputs["Position"], noise_fine.inputs["Vector"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.location = (200, -220)
    bump.inputs["Strength"].default_value = 0.65
    bump.inputs["Distance"].default_value = 0.45
    nt.links.new(noise_fine.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    return mat


def make_foliage_material(name: str, c_dark, c_mid, c_tip) -> bpy.types.Material:
    """Organic world-space varied foliage shader so instanced pines have rich natural variation."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (640, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (300, 0)
    set_bsdf(bsdf, "Roughness", 0.80)
    set_bsdf(bsdf, "Specular IOR Level", 0.22)
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.12
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    geom.location = (-680, 80)
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.location = (-420, 120)
    noise.inputs["Scale"].default_value = 0.55
    noise.inputs["Detail"].default_value = 8.0
    noise.inputs["Roughness"].default_value = 0.68
    nt.links.new(geom.outputs["Position"], noise.inputs["Vector"])

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.location = (-100, 140)
    ramp.color_ramp.elements[0].position = 0.28
    ramp.color_ramp.elements[0].color = c_dark
    ramp.color_ramp.elements[1].position = 0.72
    ramp.color_ramp.elements[1].color = c_tip
    e_mid = ramp.color_ramp.elements.new(0.50)
    e_mid.color = c_mid
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])

    bnoise = nt.nodes.new("ShaderNodeTexNoise")
    bnoise.location = (-420, -160)
    bnoise.inputs["Scale"].default_value = 6.0
    bnoise.inputs["Detail"].default_value = 10.0
    nt.links.new(geom.outputs["Position"], bnoise.inputs["Vector"])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.location = (-20, -160)
    bump.inputs["Strength"].default_value = 0.55
    nt.links.new(bnoise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def create_materials() -> Dict[str, bpy.types.Material]:
    return {
        "steel_tower": make_pbr_material(
            "Mat_GalvanizedSteel", (0.43, 0.45, 0.47, 1.0),
            metallic=0.82, roughness=0.44, noise_scale=2.8,
            noise_rough_amp=0.14, noise_color_var=0.18, bump_strength=0.07, bump_scale=24.0,
        ),
        "steel_dark": make_pbr_material(
            "Mat_DarkHardware", (0.14, 0.15, 0.17, 1.0),
            metallic=0.86, roughness=0.38, noise_scale=8.0, noise_rough_amp=0.10,
        ),
        "conductor": make_pbr_material(
            "Mat_ACSR_Conductor", (0.58, 0.60, 0.62, 1.0),
            metallic=0.88, roughness=0.30, bump_strength=0.09, bump_scale=90.0,
        ),
        "ground_wire": make_pbr_material(
            "Mat_GroundWire", (0.34, 0.36, 0.38, 1.0),
            metallic=0.85, roughness=0.38,
        ),
        "glass_insulator": make_pbr_material(
            "Mat_GreenGlassInsulator", (0.08, 0.48, 0.35, 1.0),
            metallic=0.04, roughness=0.08, transmission=0.72, ior=1.52,
        ),
        "damper_iron": make_pbr_material(
            "Mat_DamperIron", (0.25, 0.21, 0.17, 1.0),
            metallic=0.68, roughness=0.52, noise_scale=14.0, noise_color_var=0.22, bump_strength=0.12,
        ),
        "concrete": make_pbr_material(
            "Mat_Concrete", (0.52, 0.51, 0.48, 1.0),
            metallic=0.0, roughness=0.86, noise_scale=1.5, noise_color_var=0.16, bump_strength=0.18,
        ),
        "rock": make_pbr_material(
            "Mat_HillsideRock", (0.24, 0.22, 0.19, 1.0),
            metallic=0.0, roughness=0.88, noise_scale=2.5, noise_color_var=0.24, bump_strength=0.45, bump_scale=10.0,
        ),
        "asphalt": make_pbr_material(
            "Mat_Asphalt", (0.11, 0.115, 0.12, 1.0),
            metallic=0.0, roughness=0.82, noise_scale=3.5, noise_color_var=0.15, bump_strength=0.20,
        ),
        "road_marking": make_pbr_material(
            "Mat_RoadMarking", (0.85, 0.85, 0.80, 1.0), metallic=0.0, roughness=0.70,
        ),
        "house_wall": make_pbr_material(
            "Mat_SuburbanWall", (0.68, 0.64, 0.58, 1.0),
            metallic=0.0, roughness=0.82, noise_scale=0.8, noise_color_var=0.14, bump_strength=0.08,
        ),
        "house_roof": make_pbr_material(
            "Mat_TiledRoof", (0.20, 0.22, 0.26, 1.0),
            metallic=0.05, roughness=0.74, noise_scale=3.5, noise_color_var=0.16, bump_strength=0.15,
        ),
        "city_haze": make_pbr_material(
            "Mat_CitySkyline", (0.52, 0.55, 0.58, 1.0), metallic=0.05, roughness=0.75,
        ),
        "terrain": make_terrain_material(),
        "bark": make_pbr_material(
            "Mat_TreeBark", (0.15, 0.10, 0.068, 1.0),
            metallic=0.0, roughness=0.92, noise_scale=6.0, noise_color_var=0.22, bump_strength=0.42,
        ),
        "pine_dark": make_foliage_material(
            "Mat_PineDark",
            (0.028, 0.072, 0.025, 1.0),
            (0.048, 0.118, 0.036, 1.0),
            (0.088, 0.165, 0.048, 1.0),
        ),
        "pine_mid": make_foliage_material(
            "Mat_PineMid",
            (0.042, 0.095, 0.028, 1.0),
            (0.078, 0.158, 0.042, 1.0),
            (0.140, 0.220, 0.058, 1.0),
        ),
        "shrub": make_foliage_material(
            "Mat_ShrubGreen",
            (0.055, 0.105, 0.032, 1.0),
            (0.105, 0.175, 0.048, 1.0),
            (0.185, 0.235, 0.068, 1.0),
        ),
        # Hybrid Robot materials (matching company prototype in field videos!)
        "robot_white": make_pbr_material(
            "Mat_RobotWhite", (0.87, 0.88, 0.90, 1.0),
            metallic=0.16, roughness=0.30, noise_scale=25.0, noise_rough_amp=0.04,
        ),
        "robot_carbon": make_pbr_material(
            "Mat_RobotCarbon", (0.065, 0.070, 0.080, 1.0),
            metallic=0.18, roughness=0.34, noise_scale=55.0, noise_rough_amp=0.08,
        ),
        "robot_aluminum": make_pbr_material(
            "Mat_RobotAluminum", (0.64, 0.67, 0.70, 1.0),
            metallic=0.90, roughness=0.26,
        ),
        "robot_battery_blue": make_pbr_material(
            "Mat_BatteryBlue", (0.035, 0.23, 0.76, 1.0),
            metallic=0.12, roughness=0.25,
        ),
        "robot_orange_accent": make_pbr_material(
            "Mat_RobotAccent", (0.76, 0.44, 0.10, 1.0),
            metallic=0.32, roughness=0.35,
        ),
        "lidar_window": make_pbr_material(
            "Mat_LidarWindow", (0.015, 0.020, 0.030, 1.0),
            metallic=0.22, roughness=0.05,
        ),
        "led_green": make_pbr_material(
            "Mat_LED_Green", (0.1, 0.95, 0.3, 1.0),
            roughness=0.2, emission_color=(0.15, 1.0, 0.35, 1.0), emission_strength=4.0,
        ),
    }


def add_strut(bm: bmesh.types.BMesh, p0: Vector, p1: Vector, width: float) -> None:
    vec = p1 - p0
    length = vec.length
    if length < 1e-5:
        return
    mid = (p0 + p1) * 0.5
    z_axis = vec.normalized()
    up = Vector((0, 0, 1)) if abs(z_axis.z) < 0.95 else Vector((1, 0, 0))
    x_axis = up.cross(z_axis).normalized()
    y_axis = z_axis.cross(x_axis).normalized()
    rot = Matrix((x_axis, y_axis, z_axis)).transposed().to_4x4()
    mat = Matrix.Translation(mid) @ rot @ Matrix.Diagonal((width, width, length, 1.0))
    bmesh.ops.create_cube(bm, size=1.0, matrix=mat)


def add_cylinder_segment(
    bm: bmesh.types.BMesh, p0: Vector, p1: Vector, r1: float, r2: float | None = None, segs: int = 10
) -> None:
    if r2 is None:
        r2 = r1
    vec = p1 - p0
    length = vec.length
    if length < 1e-5:
        return
    mid = (p0 + p1) * 0.5
    z_axis = vec.normalized()
    up = Vector((0, 0, 1)) if abs(z_axis.z) < 0.95 else Vector((1, 0, 0))
    x_axis = up.cross(z_axis).normalized()
    y_axis = z_axis.cross(x_axis).normalized()
    rot = Matrix((x_axis, y_axis, z_axis)).transposed().to_4x4()
    mat = Matrix.Translation(mid) @ rot
    bmesh.ops.create_cone(
        bm, cap_ends=True, cap_tris=False, segments=segs,
        radius1=r1, radius2=r2, depth=length, matrix=mat,
    )


def add_box(bm: bmesh.types.BMesh, center: Vector, size: Tuple[float, float, float], rot_euler=(0, 0, 0)) -> None:
    mat = (
        Matrix.Translation(center)
        @ Euler(rot_euler, "XYZ").to_matrix().to_4x4()
        @ Matrix.Diagonal((size[0], size[1], size[2], 1.0))
    )
    bmesh.ops.create_cube(bm, size=1.0, matrix=mat)


# ---------------------------------------------------------------------------
# 1. Double-Circuit Lattice Steel Transmission Tower + Catenary-Aligned Insulators
# ---------------------------------------------------------------------------
def build_lattice_tower(
    name: str,
    x_pos: float,
    y_center: float,
    base_z: float,
    mid_arm_z: float,
    arm_half_span: float,
    mats: Dict[str, bpy.types.Material],
    col: bpy.types.Collection,
    insulator_slope_pos: float = -0.24,  # dz/dx departure slope on +X side
    insulator_slope_neg: float = -0.24,  # dz/dx departure slope on -X side (magnitude downward)
    insulator_len: float = 2.05,
) -> bpy.types.Object:
    bm_steel = bmesh.new()

    z_arm_mid = mid_arm_z - base_z
    z_arm_low = z_arm_mid - 4.2
    z_arm_top = z_arm_mid + 4.2
    z_peak = z_arm_mid + 8.8

    levels = [
        (0.0, 2.55, 2.55),
        (4.5, 2.05, 2.05),
        (9.0, 1.62, 1.62),
        (13.5, 1.25, 1.25),
        (z_arm_low - 1.2, 1.02, 1.02),
        (z_arm_low, 0.95, 0.95),
        (z_arm_low + 1.8, 0.92, 0.92),
        (z_arm_mid, 0.88, 0.88),
        (z_arm_mid + 1.8, 0.85, 0.85),
        (z_arm_top, 0.82, 0.82),
        (z_arm_top + 1.8, 0.72, 0.72),
        (z_peak - 1.5, 0.55, 0.55),
        (z_peak, 0.35, 0.35),
    ]
    levels.sort(key=lambda item: item[0])

    bm_conc = bmesh.new()
    _, hx0, hy0 = levels[0]
    for sx in (-1, 1):
        for sy in (-1, 1):
            add_box(bm_conc, Vector((sx * hx0, sy * hy0, -0.35)), (0.95, 0.95, 1.3))

    for i in range(len(levels) - 1):
        z0, hx0, hy0 = levels[i]
        z1, hx1, hy1 = levels[i + 1]
        if z1 - z0 < 0.3:
            continue
        c0 = [Vector((-hx0, -hy0, z0)), Vector((hx0, -hy0, z0)), Vector((hx0, hy0, z0)), Vector((-hx0, hy0, z0))]
        c1 = [Vector((-hx1, -hy1, z1)), Vector((hx1, -hy1, z1)), Vector((hx1, hy1, z1)), Vector((-hx1, hy1, z1))]
        leg_w = 0.16 if z0 < 12.0 else 0.12
        brace_w = 0.075 if z0 < 12.0 else 0.06
        for k in range(4):
            kn = (k + 1) % 4
            add_strut(bm_steel, c0[k], c1[k], leg_w)
            add_strut(bm_steel, c1[k], c1[kn], brace_w)
            add_strut(bm_steel, c0[k], c1[kn], brace_w)
            add_strut(bm_steel, c0[kn], c1[k], brace_w)
            if z1 - z0 > 3.2:
                add_strut(bm_steel, 0.5 * (c0[k] + c1[k]), 0.5 * (c0[kn] + c1[kn]), brace_w * 0.8)
        if i % 2 == 1:
            add_strut(bm_steel, c1[0], c1[2], brace_w * 0.75)

    def add_cross_arm(z_bot: float, z_top: float, tip_y: float, root_hx: float, root_hy: float) -> None:
        for sy in (-1.0, 1.0):
            r_bl, r_br = Vector((-root_hx, sy * root_hy, z_bot)), Vector((root_hx, sy * root_hy, z_bot))
            r_tl, r_tr = Vector((-root_hx, sy * root_hy, z_top)), Vector((root_hx, sy * root_hy, z_top))
            ym = sy * (root_hy + 0.55 * (tip_y - root_hy))
            xm = root_hx * 0.55
            zm_t = z_bot + 0.58 * (z_top - z_bot)
            m_bl, m_br = Vector((-xm, ym, z_bot)), Vector((xm, ym, z_bot))
            m_tl, m_tr = Vector((-xm, ym, zm_t)), Vector((xm, ym, zm_t))
            t_l, t_r, t_c = Vector((-0.20, sy * tip_y, z_bot)), Vector((0.20, sy * tip_y, z_bot)), Vector((0.0, sy * tip_y, z_bot + 0.25))
            for a, b, w in [
                (r_bl, m_bl, 0.095), (r_br, m_br, 0.095), (r_tl, m_tl, 0.085), (r_tr, m_tr, 0.085),
                (m_bl, t_l,  0.085), (m_br, t_r,  0.085), (m_tl, t_c,  0.075), (m_tr, t_c,  0.075),
                (m_bl, m_br, 0.06),  (m_tl, m_tr, 0.06),  (m_bl, m_tl, 0.06),  (m_br, m_tr, 0.06),
                (r_bl, m_tl, 0.055), (r_tl, m_bl, 0.055), (r_br, m_tr, 0.055), (r_tr, m_br, 0.055),
                (r_bl, m_br, 0.055), (r_br, m_bl, 0.055), (m_bl, t_c,  0.055), (m_br, t_c,  0.055),
                (t_l,  t_r,  0.07),  (t_l,  t_c,  0.06),  (t_r,  t_c,  0.06),
            ]:
                add_strut(bm_steel, a, b, w)

    add_cross_arm(z_arm_low, z_arm_low + 1.5, arm_half_span + 0.2, 0.95, 0.95)
    add_cross_arm(z_arm_mid, z_arm_mid + 1.5, arm_half_span,       0.88, 0.88)
    add_cross_arm(z_arm_top, z_arm_top + 1.4, arm_half_span,       0.82, 0.82)
    add_cross_arm(z_peak - 0.1, z_peak + 0.6, 1.8,                 0.35, 0.35)

    mesh_steel = bpy.data.meshes.new(f"{name}_SteelMesh")
    bm_steel.to_mesh(mesh_steel)
    bm_steel.free()
    obj_tower = bpy.data.objects.new(name, mesh_steel)
    obj_tower.location = Vector((x_pos, y_center, base_z))
    obj_tower.data.materials.append(mats["steel_tower"])
    link_obj(obj_tower, col)

    mesh_conc = bpy.data.meshes.new(f"{name}_FootMesh")
    bm_conc.to_mesh(mesh_conc)
    bm_conc.free()
    obj_conc = bpy.data.objects.new(f"{name}_Footings", mesh_conc)
    obj_conc.location = Vector((x_pos, y_center, base_z))
    obj_conc.data.materials.append(mats["concrete"])
    link_obj(obj_conc, col)

    # Catenary-aligned green glass tension insulator strings (exact alignment with conductor!)
    bm_glass = bmesh.new()
    bm_caps = bmesh.new()
    arm_tips = [
        (arm_half_span + 0.2, z_arm_low), (-arm_half_span - 0.2, z_arm_low),
        (arm_half_span, z_arm_mid),       (-arm_half_span, z_arm_mid),
        (arm_half_span, z_arm_top),       (-arm_half_span, z_arm_top),
    ]
    n_discs = 13
    for ty, tz in arm_tips:
        for sx, dz_per_m in ((1.0, insulator_slope_pos), (-1.0, insulator_slope_neg)):
            p_start = Vector((sx * 0.16, ty, tz))
            p_end = Vector((sx * (0.16 + insulator_len), ty, tz + dz_per_m * insulator_len))
            axis = (p_end - p_start).normalized()
            add_cylinder_segment(bm_caps, p_start, p_end + 0.12 * axis, 0.024, segs=8)
            for j in range(n_discs):
                f = (j + 0.5) / n_discs
                pc = p_start.lerp(p_end, f)
                # Tempered glass bell disc + iron cap
                add_cylinder_segment(bm_glass, pc - 0.026 * axis, pc + 0.026 * axis, 0.132, 0.118, segs=16)
                add_cylinder_segment(bm_caps, pc - 0.048 * axis, pc - 0.024 * axis, 0.052, 0.052, segs=10)
        # Hanging jumper loop connecting -X and +X tension clamps underneath cross-arm
        p_j0 = Vector((-(0.16 + insulator_len), ty, tz + insulator_slope_neg * insulator_len))
        p_j1 = Vector((+(0.16 + insulator_len), ty, tz + insulator_slope_pos * insulator_len))
        for j in range(12):
            u0, u1 = j / 12.0, (j + 1) / 12.0
            q0 = p_j0.lerp(p_j1, u0) - Vector((0, 0, 1.05 * math.sin(math.pi * u0)))
            q1 = p_j0.lerp(p_j1, u1) - Vector((0, 0, 1.05 * math.sin(math.pi * u1)))
            add_cylinder_segment(bm_caps, q0, q1, 0.013, segs=6)

    m_glass = bpy.data.meshes.new(f"{name}_InsGlass")
    bm_glass.to_mesh(m_glass)
    bm_glass.free()
    set_smooth(m_glass)
    o_glass = bpy.data.objects.new(f"{name}_Insulators_Glass", m_glass)
    o_glass.location = Vector((x_pos, y_center, base_z))
    o_glass.data.materials.append(mats["glass_insulator"])
    link_obj(o_glass, col)

    m_caps = bpy.data.meshes.new(f"{name}_InsCaps")
    bm_caps.to_mesh(m_caps)
    bm_caps.free()
    o_caps = bpy.data.objects.new(f"{name}_Insulators_Hardware", m_caps)
    o_caps.location = Vector((x_pos, y_center, base_z))
    o_caps.data.materials.append(mats["steel_dark"])
    link_obj(o_caps, col)

    return obj_tower


# ---------------------------------------------------------------------------
# 2. Catenary Conductors & Sculpted Stockbridge Vibration Dampers
# ---------------------------------------------------------------------------
def build_catenary_tube(
    name: str,
    span: CatenarySpan,
    radius: float,
    mat: bpy.types.Material,
    col: bpy.types.Collection,
    n_len: int = 280,
    n_ring: int = 10,
    x_clip_margin: float = 2.05,
) -> bpy.types.Object:
    bm = bmesh.new()
    xs = np.linspace(span.tower_a[0] + x_clip_margin, span.tower_b[0] - x_clip_margin, n_len)
    rings = []
    for x in xs:
        s = float(span.arc_from_x(x))
        p = Vector(span.point_from_arc(s))
        _, b_v, n_v = span.frenet_from_arc(s)
        b_vec, n_vec = Vector(b_v), Vector(n_v)
        ring = [
            bm.verts.new(p + radius * (math.cos(2 * math.pi * k / n_ring) * b_vec + math.sin(2 * math.pi * k / n_ring) * n_vec))
            for k in range(n_ring)
        ]
        rings.append(ring)

    for i in range(len(rings) - 1):
        r0, r1 = rings[i], rings[i + 1]
        for k in range(n_ring):
            kn = (k + 1) % n_ring
            bm.faces.new((r0[k], r0[kn], r1[kn], r1[k]))

    mesh = bpy.data.meshes.new(f"{name}_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    set_smooth(mesh)
    obj = bpy.data.objects.new(name, mesh)
    obj.data.materials.append(mat)
    link_obj(obj, col)
    return obj


def build_stockbridge_damper(
    name: str,
    span: CatenarySpan,
    x_pos: float,
    mats: Dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> bpy.types.Object:
    """Authentic sculpted Stockbridge vibration damper (防振锤)."""
    s = float(span.arc_from_x(x_pos))
    p = Vector(span.point_from_arc(s))
    t_v, _, n_v = span.frenet_from_arc(s)
    t_vec, n_vec = Vector(t_v), Vector(n_v)

    bm = bmesh.new()
    # Bolted clamp saddle gripping wire
    add_cylinder_segment(bm, p - 0.045 * t_vec, p + 0.045 * t_vec, 0.026, segs=12)
    p_stem = p - 0.115 * n_vec
    add_cylinder_segment(bm, p, p_stem, 0.013, 0.011, segs=10)
    # Messenger steel cable
    p_l = p_stem - 0.21 * t_vec - 0.012 * n_vec
    p_r = p_stem + 0.24 * t_vec - 0.015 * n_vec
    add_cylinder_segment(bm, p_l, p_r, 0.0065, segs=8)
    # Sculpted tapered bell/tulip counterweights (multi-frustum)
    add_cylinder_segment(bm, p_l + 0.03 * t_vec, p_l - 0.02 * t_vec, 0.022, 0.036, segs=14)
    add_cylinder_segment(bm, p_l - 0.02 * t_vec, p_l - 0.065 * t_vec, 0.036, 0.029, segs=14)
    add_cylinder_segment(bm, p_r - 0.03 * t_vec, p_r + 0.025 * t_vec, 0.023, 0.038, segs=14)
    add_cylinder_segment(bm, p_r + 0.025 * t_vec, p_r + 0.072 * t_vec, 0.038, 0.030, segs=14)

    mesh = bpy.data.meshes.new(f"{name}_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    set_smooth(mesh)
    obj = bpy.data.objects.new(name, mesh)
    obj.data.materials.append(mats["damper_iron"])
    link_obj(obj, col)
    return obj


# ---------------------------------------------------------------------------
# 3. Organic Procedural Conifer Pines, Shrubs, Rocks & Endless Mountain Terrain
# ---------------------------------------------------------------------------
def build_pine_prototype(
    name: str, seed: int, mat_bark: bpy.types.Material, mat_foliage: bpy.types.Material
) -> bpy.types.Mesh:
    """Create a rich, organically clustered conifer/pine prototype mesh (unit height = 10 m).

    Uses ~55 irregular drooping needle-frond clusters with 3D jitter so it looks genuinely organic!
    """
    rng = random.Random(seed)
    bm = bmesh.new()

    # Tapered trunk with slight natural bend (material index 0 = bark)
    h = 10.0
    n_seg = 6
    prev = Vector((0, 0, -0.6))
    for k in range(1, n_seg + 1):
        f = k / n_seg
        nxt = Vector((rng.uniform(-0.08, 0.08) * f, rng.uniform(-0.08, 0.08) * f, h * 0.90 * f))
        r0 = 0.24 * (1.0 - 0.72 * ((k - 1) / n_seg))
        r1 = 0.24 * (1.0 - 0.72 * f)
        res = bmesh.ops.create_cone(
            bm, cap_ends=True, cap_tris=False, segments=6,
            radius1=r0, radius2=r1, depth=(nxt - prev).length,
            matrix=Matrix.Translation(0.5 * (prev + nxt)),
        )
        for v in res["verts"]:
            for face in v.link_faces:
                face.material_index = 0
        prev = nxt

    # Layered organic needle bough clusters from z = 2.0 m to z = 10.2 m (material index 1 = foliage)
    whorl_zs = [2.1, 2.8, 3.5, 4.2, 4.9, 5.6, 6.3, 7.0, 7.7, 8.35, 8.95, 9.5, 9.95]
    for w_i, wz in enumerate(whorl_zs):
        frac = (wz - 2.0) / 8.0
        # Conical pine envelope with slight irregular fullness
        r_env = max(0.32, 2.45 * ((1.0 - 0.88 * frac) ** 0.85) * rng.uniform(0.88, 1.14))
        n_boughs = 7 if frac < 0.45 else (5 if frac < 0.80 else 3)
        ang_off = rng.uniform(0, 6.28)
        for b in range(n_boughs):
            ang = ang_off + 2.0 * math.pi * b / n_boughs + rng.uniform(-0.28, 0.28)
            r_dist = r_env * rng.uniform(0.45, 0.88)
            bx = r_dist * math.cos(ang)
            by = r_dist * math.sin(ang)
            bz = wz - 0.28 * r_dist + rng.uniform(-0.22, 0.18)  # natural drooping pine boughs!

            # Elongated irregular bough cluster puff
            sx = r_env * rng.uniform(0.44, 0.62)
            sy = r_env * rng.uniform(0.32, 0.46)
            sz = max(0.30, r_env * rng.uniform(0.24, 0.36))
            tilt = rng.uniform(0.18, 0.42)
            mat_b = (
                Matrix.Translation((bx, by, bz))
                @ Matrix.Rotation(ang, 4, "Z")
                @ Matrix.Rotation(tilt, 4, "Y")
                @ Matrix.Diagonal((sx, sy, sz, 1.0))
            )
            res = bmesh.ops.create_icosphere(bm, subdivisions=1, radius=1.0, matrix=mat_b)
            # Jitter vertices organically to break geometric symmetry
            for v in res["verts"]:
                v.co.x += rng.uniform(-0.16, 0.16) * sx
                v.co.y += rng.uniform(-0.16, 0.16) * sy
                v.co.z += rng.uniform(-0.18, 0.14) * sz
                for face in v.link_faces:
                    face.material_index = 1

    # Crown spire tuft at top
    res = bmesh.ops.create_cone(
        bm, cap_ends=True, cap_tris=True, segments=7, radius1=0.52, radius2=0.05, depth=1.35,
        matrix=Matrix.Translation((0, 0, 10.15)),
    )
    for v in res["verts"]:
        v.co.x += rng.uniform(-0.08, 0.08)
        v.co.y += rng.uniform(-0.08, 0.08)
        for face in v.link_faces:
            face.material_index = 1

    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    set_smooth(mesh)
    mesh.materials.append(mat_bark)
    mesh.materials.append(mat_foliage)
    return mesh


def build_shrub_prototype(name: str, seed: int, mat_shrub: bpy.types.Material) -> bpy.types.Mesh:
    """Organic multi-lobe shrub bush cluster (zero geometric diamond look!)."""
    rng = random.Random(seed)
    bm = bmesh.new()
    n_lobes = 7
    for _ in range(n_lobes):
        ox = rng.uniform(-0.65, 0.65)
        oy = rng.uniform(-0.65, 0.65)
        oz = rng.uniform(0.25, 0.72)
        rx = rng.uniform(0.45, 0.80)
        ry = rng.uniform(0.45, 0.80)
        rz = rng.uniform(0.38, 0.68)
        res = bmesh.ops.create_icosphere(
            bm, subdivisions=2, radius=1.0,
            matrix=Matrix.Translation((ox, oy, oz)) @ Matrix.Diagonal((rx, ry, rz, 1.0)),
        )
        for v in res["verts"]:
            v.co.x += rng.uniform(-0.14, 0.14)
            v.co.y += rng.uniform(-0.14, 0.14)
            v.co.z += rng.uniform(-0.12, 0.12)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    set_smooth(mesh)
    mesh.materials.append(mat_shrub)
    return mesh


def build_rock_prototype(name: str, seed: int, mat_rock: bpy.types.Material) -> bpy.types.Mesh:
    rng = random.Random(seed)
    bm = bmesh.new()
    res = bmesh.ops.create_icosphere(bm, subdivisions=2, radius=1.0)
    for v in res["verts"]:
        n = 0.85 + 0.35 * math.sin(2.3 * v.co.x + seed) * math.cos(2.7 * v.co.y) + rng.uniform(-0.10, 0.10)
        v.co *= n
        v.co.z *= 0.62
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(mat_rock)
    return mesh


def load_cc0_mesh_list(
    blend_rel: str,
    obj_names: List[str],
    add_color_variation: bool = True,
    hue_var: float = 0.025,
    val_range: Tuple[float, float] = (0.74, 1.18),
) -> List[Tuple[bpy.types.Mesh, float]]:
    """Append photorealistic CC0 Poly Haven meshes with verified texture paths & per-instance color variation.

    Returns list of (mesh_datablock, native_height_m). Falls back cleanly if missing.
    """
    bpath = PROJECT_ROOT / "sim_assets" / "foliage_cc0" / blend_rel
    if not bpath.exists():
        print(f"[Warn] Missing CC0 asset {bpath}, falling back to procedural")
        return []

    imgs_before = set(bpy.data.images.keys())
    mats_before = set(bpy.data.materials.keys())
    objs_before = set(bpy.data.objects.keys())

    with bpy.data.libraries.load(str(bpath), link=False) as (data_from, data_to):
        avail = set(data_from.objects)
        data_to.objects = [n for n in obj_names if n in avail]

    # Fix any //textures/... relative image paths against source .blend parent directory!
    for iname in set(bpy.data.images.keys()) - imgs_before:
        img = bpy.data.images[iname]
        fp = img.filepath
        if fp.startswith("//"):
            resolved = (bpath.parent / fp[2:]).resolve()
            if resolved.exists():
                img.filepath = str(resolved)
                img.reload()
        elif fp and not Path(fp).exists():
            cand = (bpath.parent / "textures" / Path(fp).name).resolve()
            if cand.exists():
                img.filepath = str(cand)
                img.reload()

    # Add subtle Object Info -> Random per-instance Hue/Value variation so 800 instanced trees look naturally varied!
    if add_color_variation:
        for mname in set(bpy.data.materials.keys()) - mats_before:
            mat = bpy.data.materials[mname]
            if not mat or not mat.use_nodes:
                continue
            # Ensure crisp alpha sorting in Blender 4.5 EEVEE Next viewport too
            if hasattr(mat, "surface_render_method"):
                mat.surface_render_method = "DITHERED"
            nt = mat.node_tree
            bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if not bsdf:
                continue
            bc_in = bsdf.inputs.get("Base Color")
            if not bc_in or not bc_in.is_linked:
                continue
            orig_sock = bc_in.links[0].from_socket
            nt.links.remove(bc_in.links[0])

            obj_info = nt.nodes.new("ShaderNodeObjectInfo")
            obj_info.location = (bsdf.location.x - 520, bsdf.location.y + 220)

            map_h = nt.nodes.new("ShaderNodeMapRange")
            map_h.location = (bsdf.location.x - 340, bsdf.location.y + 300)
            map_h.inputs["To Min"].default_value = 0.5 - hue_var
            map_h.inputs["To Max"].default_value = 0.5 + hue_var
            nt.links.new(obj_info.outputs["Random"], map_h.inputs["Value"])

            map_v = nt.nodes.new("ShaderNodeMapRange")
            map_v.location = (bsdf.location.x - 340, bsdf.location.y + 120)
            map_v.inputs["To Min"].default_value = val_range[0]
            map_v.inputs["To Max"].default_value = val_range[1]
            nt.links.new(obj_info.outputs["Random"], map_v.inputs["Value"])

            hsv = nt.nodes.new("ShaderNodeHueSaturation")
            hsv.location = (bsdf.location.x - 160, bsdf.location.y + 160)
            hsv.inputs["Saturation"].default_value = 1.04
            nt.links.new(map_h.outputs["Result"], hsv.inputs["Hue"])
            nt.links.new(map_v.outputs["Result"], hsv.inputs["Value"])
            nt.links.new(orig_sock, hsv.inputs["Color"])
            nt.links.new(hsv.outputs["Color"], bc_in)

    results: List[Tuple[bpy.types.Mesh, float]] = []
    new_objs = [bpy.data.objects[n] for n in (set(bpy.data.objects.keys()) - objs_before)]
    # Preserve requested order
    by_name = {o.name: o for o in new_objs}
    for req_n in obj_names:
        o = by_name.get(req_n)
        if not o or o.type != "MESH" or not o.data:
            continue
        me = o.data
        zs = [v.co.z for v in me.vertices]
        h_nat = max(0.25, float(max(zs) - min(zs))) if zs else 1.0
        # Remove temporary imported object wrapper while keeping the Mesh datablock (users will be our instances)
        me.use_fake_user = True
        bpy.data.objects.remove(o, do_unlink=True)
        results.append((me, h_nat))
    return results


def build_terrain_and_environment(
    cfg: Dict,
    mats: Dict[str, bpy.types.Material],
    col_terrain_raycast: bpy.types.Collection,
    col_foliage_visual: bpy.types.Collection,
    col_struct: bpy.types.Collection,
    col_visual_only: bpy.types.Collection,
) -> None:
    rng = random.Random(int(cfg["project"]["seed"]) + 101)

    # --- 3.1 Endless Horizon Terrain Heightfield ---
    # Dense corridor + broad perimeter mountains so horizon never clips!
    xs = np.concatenate([
        np.linspace(-260.0, -70.0, 32, endpoint=False),
        np.linspace(-70.0, 230.0, 140, endpoint=False),
        np.linspace(230.0, 440.0, 36),
    ])
    ys = np.concatenate([
        np.linspace(-260.0, -80.0, 28, endpoint=False),
        np.linspace(-80.0, 80.0, 90, endpoint=False),
        np.linspace(80.0, 260.0, 28),
    ])
    nx, ny = len(xs), len(ys)
    XX, YY = np.meshgrid(xs, ys, indexing="ij")
    ZZ = terrain_height(XX, YY, cfg)

    bm = bmesh.new()
    verts = [[bm.verts.new((float(XX[i, j]), float(YY[i, j]), float(ZZ[i, j]))) for j in range(ny)] for i in range(nx)]
    for i in range(nx - 1):
        for j in range(ny - 1):
            bm.faces.new((verts[i][j], verts[i + 1][j], verts[i + 1][j + 1], verts[i][j + 1]))
    mesh_t = bpy.data.meshes.new("Terrain_Mesh")
    bm.to_mesh(mesh_t)
    bm.free()
    set_smooth(mesh_t)
    obj_t = bpy.data.objects.new("Terrain_ValleyAndHills", mesh_t)
    obj_t.data.materials.append(mats["terrain"])
    link_obj(obj_t, col_terrain_raycast)

    # --- 3.2 Suburban highway + guardrails + light poles + houses near Tower A (video 17e0!) ---
    bm_road, bm_mark, bm_poles = bmesh.new(), bmesh.new(), bmesh.new()
    road_xs = np.linspace(-110.0, 36.0, 68)
    road_w = 5.4
    r_verts = []
    for rx in road_xs:
        ry = -22.0 + 0.12 * rx
        rz = float(terrain_height(rx, ry, cfg)) + 0.12
        r_verts.append((
            bm_road.verts.new((float(rx), float(ry + road_w), rz)),
            bm_road.verts.new((float(rx), float(ry - road_w), rz)),
        ))
    for i in range(len(r_verts) - 1):
        bm_road.faces.new((r_verts[i][0], r_verts[i + 1][0], r_verts[i + 1][1], r_verts[i][1]))
        rx0, rx1 = road_xs[i], road_xs[i + 1]
        ry0, ry1 = -22.0 + 0.12 * rx0, -22.0 + 0.12 * rx1
        rz0, rz1 = float(terrain_height(rx0, ry0, cfg)) + 0.15, float(terrain_height(rx1, ry1, cfg)) + 0.15
        if i % 2 == 0:
            add_box(bm_mark, Vector((0.5 * (rx0 + rx1), 0.5 * (ry0 + ry1), 0.5 * (rz0 + rz1))), (1.3, 0.15, 0.03))
        for side in (-1.0, 1.0):
            add_strut(bm_poles, Vector((rx0, ry0 + side * (road_w + 0.3), rz0 + 0.55)),
                      Vector((rx1, ry1 + side * (road_w + 0.3), rz1 + 0.55)), 0.10)
        if i % 8 == 0:
            px, py = float(rx0), float(ry0 + road_w + 0.8)
            pz = float(terrain_height(px, py, cfg))
            add_cylinder_segment(bm_poles, Vector((px, py, pz)), Vector((px, py, pz + 7.5)), 0.09, 0.06, segs=6)
            add_strut(bm_poles, Vector((px, py, pz + 7.4)), Vector((px, py - 1.6, pz + 7.7)), 0.08)

    for nm, bmm, mat in [
        ("Suburban_Highway", bm_road, mats["asphalt"]),
        ("Highway_Markings", bm_mark, mats["road_marking"]),
        ("Highway_PolesAndRails", bm_poles, mats["steel_tower"]),
    ]:
        m = bpy.data.meshes.new(f"{nm}_Mesh")
        bmm.to_mesh(m)
        bmm.free()
        o = bpy.data.objects.new(nm, m)
        o.data.materials.append(mat)
        link_obj(o, col_struct)

    bm_walls, bm_roofs = bmesh.new(), bmesh.new()
    houses = [
        (-14.0, -34.0, 11.5, 8.5, 9.0, 0.12),
        (-28.0, -36.0, 10.0, 8.0, 7.5, 0.08),
        (  6.0, -35.0, 12.0, 9.0, 8.5, 0.15),
        (-22.0,  11.0,  9.5, 7.5, 6.5, -0.05),
        (-42.0, -39.0, 13.0, 9.0, 9.5, 0.10),
    ]
    for hx, hy, sx, sy, sz, yaw in houses:
        hz = float(terrain_height(hx, hy, cfg))
        add_box(bm_walls, Vector((hx, hy, hz + sz * 0.5 - 0.8)), (sx, sy, sz + 1.6), (0, 0, yaw))
        add_box(bm_roofs, Vector((hx, hy, hz + sz + 0.55)), (sx + 0.7, sy + 0.7, 1.1), (0, 0, yaw))
    for nm, bmm, mat in [("Suburban_Houses_Walls", bm_walls, mats["house_wall"]), ("Suburban_Houses_Roofs", bm_roofs, mats["house_roof"])]:
        m = bpy.data.meshes.new(f"{nm}_Mesh")
        bmm.to_mesh(m)
        bmm.free()
        o = bpy.data.objects.new(nm, m)
        o.data.materials.append(mat)
        link_obj(o, col_struct)

    # Distant hazy urban apartment skyline behind Tower A (visual backdrop only, >120 m away!)
    bm_city = bmesh.new()
    for _ in range(24):
        cx = rng.uniform(-190.0, -110.0)
        cy = rng.uniform(-140.0, 140.0)
        if abs(cy) < 16.0:
            continue
        bw, bd, bh = rng.uniform(12.0, 24.0), rng.uniform(10.0, 18.0), rng.uniform(28.0, 68.0)
        cz = float(terrain_height(cx, cy, cfg))
        add_box(bm_city, Vector((cx, cy, cz + bh * 0.5 - 3.0)), (bw, bd, bh), (0, 0, rng.uniform(-0.2, 0.2)))
    m_city = bpy.data.meshes.new("Distant_City_Skyline_Mesh")
    bm_city.to_mesh(m_city)
    bm_city.free()
    o_city = bpy.data.objects.new("Distant_City_Skyline", m_city)
    o_city.data.materials.append(mats["city_haze"])
    link_obj(o_city, col_visual_only)

    # --- 3.3 Instanced Photorealistic CC0 Conifer Forest + Shrubs + Mossy Rocks ---
    pine_cc0 = load_cc0_mesh_list(
        "fir_sapling_medium/fir_sapling_medium_1k.blend",
        ["fir_sapling_medium_a_LOD1", "fir_sapling_medium_b_LOD1", "fir_sapling_medium_c_LOD1"],
        add_color_variation=True, hue_var=0.025, val_range=(0.70, 1.18),
    )
    if pine_cc0:
        pine_protos = pine_cc0
    else:
        pine_protos = [
            (build_pine_prototype("Proto_Pine_0", 11, mats["bark"], mats["pine_dark"]), 10.0),
            (build_pine_prototype("Proto_Pine_1", 23, mats["bark"], mats["pine_mid"]), 10.0),
            (build_pine_prototype("Proto_Pine_2", 37, mats["bark"], mats["pine_dark"]), 10.0),
        ]

    shrub_cc0 = (
        load_cc0_mesh_list(
            "shrub_02/shrub_02_1k.blend",
            ["shrub_02_a_LOD0", "shrub_02_b_LOD0", "shrub_02_c_LOD0", "shrub_02_d_LOD0"],
            add_color_variation=True, hue_var=0.03, val_range=(0.72, 1.16),
        )
        + load_cc0_mesh_list(
            "pine_sapling_small/pine_sapling_small_1k.blend",
            ["pine_sapling_small_a"],
            add_color_variation=True, hue_var=0.02, val_range=(0.78, 1.15),
        )
        + load_cc0_mesh_list(
            "fir_sapling/fir_sapling_1k.blend",
            ["fir_sapling_a"],
            add_color_variation=True, hue_var=0.02, val_range=(0.78, 1.15),
        )
    )
    if shrub_cc0:
        shrub_protos = shrub_cc0
    else:
        shrub_protos = [
            (build_shrub_prototype("Proto_Shrub_0", 51, mats["shrub"]), 1.0),
            (build_shrub_prototype("Proto_Shrub_1", 67, mats["pine_mid"]), 1.0),
        ]

    rock_cc0 = load_cc0_mesh_list(
        "rock_moss_set_01/rock_moss_set_01_1k.blend",
        ["rock_moss_set_01_rock01", "rock_moss_set_01_rock02", "rock_moss_set_01_rock03", "rock_moss_set_01_rock04"],
        add_color_variation=True, hue_var=0.015, val_range=(0.82, 1.15),
    )
    if rock_cc0:
        rock_protos = rock_cc0
    else:
        rock_protos = [(build_rock_prototype("Proto_Rock_0", 83, mats["rock"]), 1.2)]

    print(
        f"[CC0 Foliage Loaded] conifers={len(pine_protos)}, shrubs/saplings={len(shrub_protos)}, rocks={len(rock_protos)}"
    )

    # Lightweight organic raycast proxies (NOT stored in .blend to keep .blend at ~13 MB!):
    #   bm_fol_proxy   -> porous leafy pine crowns & shrubs (exported to mesh_foliage.ply)
    #   bm_solid_props -> solid pine trunks & hillside boulders (merged into mesh_terrain.ply)
    bm_fol_proxy = bmesh.new()
    bm_solid_props = bmesh.new()
    rng_proxy = random.Random(int(cfg["project"]["seed"]) + 909)

    ty_center = float(cfg["towers"]["centerline_y"])
    tower_xs = [
        float(cfg["towers"]["tower_a_x"]), float(cfg["towers"]["tower_b_x"]),
        float(cfg["towers"]["tower_c_x"]), float(cfg["towers"]["tower_prev_x"]),
    ]

    def clear_of_towers_and_road(tx: float, ty: float) -> bool:
        for twx in tower_xs:
            if (tx - twx) ** 2 + (ty - ty_center) ** 2 < 9.5 ** 2:
                return False
        if tx < 38.0 and abs(ty - (-22.0 + 0.12 * tx)) < 9.5:
            return False
        for hx, hy, sx, sy, _, _ in houses:
            if abs(tx - hx) < sx * 0.7 + 3.0 and abs(ty - hy) < sy * 0.7 + 3.0:
                return False
        return True

    tree_id = 0

    def place_pine(tx: float, ty: float, h: float, add_proxy: bool = True) -> None:
        nonlocal tree_id
        tz = float(terrain_height(tx, ty, cfg))
        proto, h_nat = pine_protos[tree_id % len(pine_protos)]
        scale = h / h_nat
        o = bpy.data.objects.new(f"Pine_{tree_id:04d}", proto)
        o.location = Vector((tx, ty, tz - 0.35))
        o.rotation_euler = Euler((rng.uniform(-0.05, 0.05), rng.uniform(-0.05, 0.05), rng.uniform(0, 6.28)), "XYZ")
        o.scale = Vector((scale * rng.uniform(0.85, 1.18), scale * rng.uniform(0.85, 1.18), scale))
        link_obj(o, col_foliage_visual)
        tree_id += 1
        if add_proxy and -52.0 <= tx <= 212.0 and -72.0 <= ty <= 72.0:
            # Solid tapered trunk -> goes to non-porous terrain/wood mesh
            add_cylinder_segment(
                bm_solid_props, Vector((tx, ty, tz - 0.3)), Vector((tx, ty, tz + h * 0.82)),
                h * 0.032, h * 0.012, segs=6,
            )
            # Organic multi-tier ruffled pine bough clusters -> porous foliage mesh (zero hollow cone!)
            # 4 staggered tiers + crown apex = 13 irregular deformed low-poly lobes (~260 tris/tree)
            tier_specs = [
                (0.28, 0.25, 4, 0.145),
                (0.46, 0.20, 4, 0.125),
                (0.64, 0.14, 3, 0.105),
                (0.80, 0.07, 2, 0.085),
            ]
            for h_frac, rad_frac, n_lobes, lobe_r_frac in tier_specs:
                z_tier = tz + h * h_frac
                r_ring = h * rad_frac
                base_ang = rng_proxy.uniform(0.0, 2.0 * math.pi)
                for k in range(n_lobes):
                    ang = base_ang + (2.0 * math.pi * k) / n_lobes + rng_proxy.uniform(-0.35, 0.35)
                    rr = r_ring * rng_proxy.uniform(0.65, 1.15)
                    lx = tx + rr * math.cos(ang)
                    ly = ty + rr * math.sin(ang)
                    lz = z_tier + rng_proxy.uniform(-0.04, 0.05) * h
                    rx = h * lobe_r_frac * rng_proxy.uniform(0.85, 1.35)
                    ry = h * lobe_r_frac * rng_proxy.uniform(0.85, 1.35)
                    rz = h * lobe_r_frac * rng_proxy.uniform(0.55, 0.85)
                    res = bmesh.ops.create_icosphere(
                        bm_fol_proxy, subdivisions=1, radius=1.0,
                        matrix=Matrix.Translation((lx, ly, lz)) @ Matrix.Diagonal((rx, ry, rz, 1.0)),
                    )
                    for v in res["verts"]:
                        v.co.x += rng_proxy.uniform(-0.18, 0.18) * rx
                        v.co.y += rng_proxy.uniform(-0.18, 0.18) * ry
                        v.co.z += rng_proxy.uniform(-0.18, 0.18) * rz
            # Irregular crown tip cluster
            res_top = bmesh.ops.create_icosphere(
                bm_fol_proxy, subdivisions=1, radius=1.0,
                matrix=Matrix.Translation((tx, ty, tz + h * 0.93)) @ Matrix.Diagonal((h * 0.065, h * 0.065, h * 0.09, 1.0)),
            )
            for v in res_top["verts"]:
                v.co.x += rng_proxy.uniform(-0.015, 0.015) * h
                v.co.y += rng_proxy.uniform(-0.015, 0.015) * h

    def place_shrub(tx: float, ty: float, r: float, add_proxy: bool = True) -> None:
        nonlocal tree_id
        tz = float(terrain_height(tx, ty, cfg))
        proto, h_nat = shrub_protos[tree_id % len(shrub_protos)]
        sc_base = (r * 1.15) / max(0.6, h_nat)
        o = bpy.data.objects.new(f"Shrub_{tree_id:04d}", proto)
        o.location = Vector((tx, ty, tz - 0.15))
        o.rotation_euler = Euler((0, 0, rng.uniform(0, 6.28)), "XYZ")
        o.scale = Vector((sc_base * rng.uniform(0.85, 1.25), sc_base * rng.uniform(0.85, 1.25), sc_base * rng.uniform(0.75, 1.15)))
        link_obj(o, col_foliage_visual)
        tree_id += 1
        if add_proxy and -52.0 <= tx <= 212.0 and -72.0 <= ty <= 72.0:
            # Multi-lobe organic shrub proxy (3 irregular lobes)
            for _ in range(3):
                ox = rng_proxy.uniform(-0.45, 0.45) * r
                oy = rng_proxy.uniform(-0.45, 0.45) * r
                oz = rng_proxy.uniform(0.25, 0.60) * r
                rx = r * rng_proxy.uniform(0.45, 0.72)
                ry = r * rng_proxy.uniform(0.45, 0.72)
                rz = r * rng_proxy.uniform(0.35, 0.60)
                res = bmesh.ops.create_icosphere(
                    bm_fol_proxy, subdivisions=1, radius=1.0,
                    matrix=Matrix.Translation((tx + ox, ty + oy, tz + oz)) @ Matrix.Diagonal((rx, ry, rz, 1.0)),
                )
                for v in res["verts"]:
                    v.co.x += rng_proxy.uniform(-0.15, 0.15) * rx
                    v.co.y += rng_proxy.uniform(-0.15, 0.15) * ry
                    v.co.z += rng_proxy.uniform(-0.15, 0.15) * rz

    def place_rock(tx: float, ty: float, r: float) -> None:
        nonlocal tree_id
        tz = float(terrain_height(tx, ty, cfg))
        proto, h_nat = rock_protos[tree_id % len(rock_protos)]
        sc_r = r / max(0.8, h_nat)
        o = bpy.data.objects.new(f"Rock_{tree_id:04d}", proto)
        o.location = Vector((tx, ty, tz - 0.08 * r))
        o.rotation_euler = Euler((rng.uniform(-0.18, 0.18), rng.uniform(-0.18, 0.18), rng.uniform(0, 6.28)), "XYZ")
        o.scale = Vector((sc_r * rng.uniform(0.8, 1.4), sc_r * rng.uniform(0.8, 1.4), sc_r * rng.uniform(0.6, 1.1)))
        link_obj(o, col_foliage_visual)
        tree_id += 1
        if -52.0 <= tx <= 212.0 and -72.0 <= ty <= 72.0:
            bmesh.ops.create_icosphere(
                bm_solid_props, subdivisions=1, radius=r * 0.95,
                matrix=Matrix.Translation((tx, ty, tz + 0.25 * r)) @ Matrix.Diagonal((1.0, 1.0, 0.62, 1.0)),
            )

    # Zone A: Rich shrubby hillside + scattered pines & rocks behind Tower A (matching video 17e0!)
    for _ in range(210):
        tx, ty = rng.uniform(-65.0, 36.0), rng.uniform(-85.0, 95.0)
        if not clear_of_towers_and_road(tx, ty):
            continue
        p_roll = rng.random()
        if p_roll < 0.50:
            place_shrub(tx, ty, rng.uniform(1.0, 2.6))
        elif p_roll < 0.85:
            place_pine(tx, ty, rng.uniform(6.5, 12.0))
        else:
            place_rock(tx, ty, rng.uniform(0.8, 2.2))

    # Zone B: Sparse trees down on the deep valley floor (far below LiDAR range, adds depth!)
    for _ in range(110):
        tx, ty = rng.uniform(36.0, 114.0), rng.uniform(-110.0, 110.0)
        tz = float(terrain_height(tx, ty, cfg))
        if tz > -16.0:
            continue
        place_pine(tx, ty, rng.uniform(9.0, 15.0), add_proxy=False)

    # Zone C: Dense lush conifer / pine mountain forest on Tower B & C ridge (matching video 741c!)
    for _ in range(560):
        tx, ty = rng.uniform(114.0, 330.0), rng.uniform(-125.0, 125.0)
        if not clear_of_towers_and_road(tx, ty):
            continue
        if abs(ty) < 6.5 and tx < 168.0:
            place_shrub(tx, ty, rng.uniform(1.2, 2.8))
        else:
            place_pine(tx, ty, rng.uniform(9.5, 17.5))

    return bm_fol_proxy, bm_solid_props


# ---------------------------------------------------------------------------
# 4. Hybrid Flying-Crawling Powerline Robot (Exact Match to Company Prototype!)
# ---------------------------------------------------------------------------
def build_hybrid_robot(
    cfg: Dict,
    mats: Dict[str, bpy.types.Material],
    col_robot: bpy.types.Collection,
) -> Tuple[bpy.types.Object, List[bpy.types.Object], List[bpy.types.Object]]:
    r_cfg = cfg["robot"]
    l_cfg = cfg["lidar"]
    wb = float(r_cfg["wheel_base"])
    cz = float(r_cfg["contact_lever_imu"][2])  # -0.18 m
    by = float(r_cfg["battery_offset_y"])
    bz = float(r_cfg["battery_offset_z"])

    root = bpy.data.objects.new("Robot_IMU_Root", None)
    root.empty_display_type = "ARROWS"
    root.empty_display_size = 0.25
    link_obj(root, col_robot)

    def make_part(
        name: str, bm: bmesh.types.BMesh, mat: bpy.types.Material,
        parent=root, loc=(0, 0, 0), rot=(0, 0, 0), smooth: bool = False
    ) -> bpy.types.Object:
        m = bpy.data.meshes.new(f"{name}_Mesh")
        bm.to_mesh(m)
        bm.free()
        if smooth:
            set_smooth(m)
        o = bpy.data.objects.new(name, m)
        o.data.materials.append(mat)
        o.parent = parent
        o.location = Vector(loc)
        o.rotation_euler = Euler(rot, "XYZ")
        link_obj(o, col_robot)
        return o

    # --- 4.1 Beveled White Avionics Housing + Status LEDs + Antennas ---
    bm_body = bmesh.new()
    add_box(bm_body, Vector((0.0, 0.0, 0.02)), (0.36, 0.24, 0.095))
    add_box(bm_body, Vector((-0.02, 0.0, 0.078)), (0.28, 0.19, 0.032))
    add_box(bm_body, Vector((0.0, 0.0, -0.04)), (0.44, 0.16, 0.025))
    add_box(bm_body, Vector((-0.24, 0.0, 0.04)), (0.11, 0.14, 0.075))
    bmesh.ops.bevel(bm_body, geom=list(bm_body.edges), offset=0.006, segments=2, affect="EDGES", clamp_overlap=True)
    make_part("Robot_AvionicsBody", bm_body, mats["robot_white"])

    # Status LEDs on sides of avionics box
    bm_led = bmesh.new()
    for sy in (-0.122, 0.122):
        add_box(bm_led, Vector((0.08, sy, 0.03)), (0.025, 0.005, 0.008))
    make_part("Robot_StatusLED", bm_led, mats["led_green"])

    bm_ant = bmesh.new()
    for ax, ay, tilt_y in [(-0.14, 0.07, 0.22), (-0.14, -0.07, -0.22), (0.04, 0.09, 0.18), (0.04, -0.09, -0.18)]:
        add_cylinder_segment(bm_ant, Vector((ax, ay, 0.07)), Vector((ax - 0.03, ay + tilt_y * 0.35, 0.20)), 0.0045, segs=6)
    make_part("Robot_Antennas", bm_ant, mats["robot_carbon"], smooth=True)

    # --- 4.2 Quadrotor X-Arms, Brushless Motors & Parked Carbon Propellers ---
    bm_arms, bm_motors, bm_props = bmesh.new(), bmesh.new(), bmesh.new()
    arm_r = float(r_cfg["arm_span_diag"]) * 0.5
    for idx, adeg in enumerate((42.0, 138.0, -138.0, -42.0)):
        arad = math.radians(adeg)
        dx, dy = math.cos(arad), math.sin(arad)
        p_in, p_out = Vector((0.10 * dx, 0.09 * dy, 0.02)), Vector((arm_r * dx, arm_r * dy, 0.035))
        add_cylinder_segment(bm_arms, p_in, p_out, 0.015, segs=12)
        add_cylinder_segment(bm_arms, p_in + Vector((0, 0, -0.028)), p_out + Vector((0, 0, -0.018)), 0.010, segs=10)
        add_cylinder_segment(bm_motors, p_out + Vector((0, 0, -0.01)), p_out + Vector((0, 0, 0.048)), 0.036, segs=16)
        prop_yaw = arad + (0.45 if idx % 2 == 0 else -0.45)
        add_box(bm_props, p_out + Vector((0, 0, 0.056)), (0.44, 0.038, 0.006), (0.0, 0.0, prop_yaw))
    make_part("Robot_QuadArms", bm_arms, mats["robot_white"], smooth=True)
    make_part("Robot_Motors", bm_motors, mats["robot_carbon"], smooth=True)
    make_part("Robot_Propellers", bm_props, mats["robot_carbon"])

    # --- 4.3 Dual Hanging Angled Perforated Blue Battery Packs (signature video feature!) ---
    bm_cage, bm_cells = bmesh.new(), bmesh.new()
    for side in (-1.0, 1.0):
        top_f, top_r = Vector((0.14, side * 0.10, -0.03)), Vector((-0.14, side * 0.10, -0.03))
        bot_f, bot_r = Vector((0.14, side * (by + 0.04), bz - 0.08)), Vector((-0.14, side * (by + 0.04), bz - 0.08))
        add_cylinder_segment(bm_cage, top_f, bot_f, 0.011, segs=10)
        add_cylinder_segment(bm_cage, top_r, bot_r, 0.011, segs=10)
        add_cylinder_segment(bm_cage, bot_f, bot_r, 0.011, segs=10)
        add_cylinder_segment(bm_cage, top_f, Vector((0.0, side * by, bz + 0.06)), 0.008, segs=8)
        add_cylinder_segment(bm_cage, top_r, Vector((0.0, side * by, bz + 0.06)), 0.008, segs=8)

        tilt = side * math.radians(16.0)
        pack_c = Vector((0.0, side * by, bz))
        add_box(bm_cells, pack_c, (0.20, 0.075, 0.25), (tilt, 0.0, 0.0))
        rot_m = Euler((tilt, 0.0, 0.0), "XYZ").to_matrix()
        for rx_off in (-0.10, -0.035, 0.035, 0.10):
            for sgn in (1.0, -1.0):
                add_strut(bm_cage, pack_c + rot_m @ Vector((rx_off, sgn * side * 0.042, -0.13)),
                          pack_c + rot_m @ Vector((rx_off, sgn * side * 0.042, 0.13)), 0.014)
        for rz_off in (-0.125, -0.06, 0.0, 0.06, 0.125):
            for sgn in (1.0, -1.0):
                add_strut(bm_cage, pack_c + rot_m @ Vector((-0.105, sgn * side * 0.042, rz_off)),
                          pack_c + rot_m @ Vector((0.105, sgn * side * 0.042, rz_off)), 0.014)
    make_part("Robot_BatteryCages", bm_cage, mats["robot_white"])
    make_part("Robot_BatteryCells_Blue", bm_cells, mats["robot_battery_blue"])

    # --- 4.4 Front & Rear Motorized Drive Pulleys + Obstacle-Crossing Arms ---
    wheel_objs, arm_objs = [], []
    for idx, wx in enumerate((+wb * 0.5, -wb * 0.5)):
        label = "Front" if idx == 0 else "Rear"
        arm_pivot = bpy.data.objects.new(f"Robot_CrawlerArmPivot_{label}", None)
        arm_pivot.parent = root
        arm_pivot.location = Vector((wx, 0.0, -0.04))
        link_obj(arm_pivot, col_robot)
        arm_objs.append(arm_pivot)

        bm_carr, bm_clamp = bmesh.new(), bmesh.new()
        for sy in (-0.038, 0.038):
            add_box(bm_carr, Vector((0.0, sy, (cz + 0.04) * 0.5)), (0.065, 0.012, abs(cz + 0.04) + 0.05))
        add_box(bm_clamp, Vector((0.025, 0.03, cz - 0.025)), (0.09, 0.022, 0.042), (0.0, 0.22, 0.0))
        add_cylinder_segment(bm_clamp, Vector((0.0, -0.04, cz - 0.022)), Vector((0.0, 0.04, cz - 0.022)), 0.013, segs=12)
        make_part(f"Robot_WheelCarriage_{label}", bm_carr, mats["robot_aluminum"], parent=arm_pivot)
        make_part(f"Robot_ClampArm_{label}", bm_clamp, mats["robot_orange_accent"], parent=arm_pivot)

        bm_w = bmesh.new()
        r_pulley = 0.048
        add_cylinder_segment(bm_w, Vector((0, -0.028, 0)), Vector((0, -0.014, 0)), r_pulley, segs=20)
        add_cylinder_segment(bm_w, Vector((0,  0.014, 0)), Vector((0,  0.028, 0)), r_pulley, segs=20)
        add_cylinder_segment(bm_w, Vector((0, -0.016, 0)), Vector((0,  0.016, 0)), r_pulley * 0.72, segs=18)
        # Positioned so grooved rim hugs top of 28 mm wire snugly!
        w_obj = make_part(
            f"Robot_DriveWheel_{label}", bm_w, mats["robot_carbon"],
            parent=arm_pivot, loc=(0.0, 0.0, cz + 0.034 + 0.04), smooth=True,
        )
        wheel_objs.append(w_obj)

    # --- 4.5 Livox Mid-360 on Front Nose Inverted Aerial Mount ---
    t_il = Vector(l_cfg["extrinsic_T"])
    roll_rad = math.radians(float(l_cfg.get("extrinsic_roll_deg", 0.0)))
    pitch_rad = math.radians(float(l_cfg["extrinsic_pitch_deg"]))
    bm_mount = bmesh.new()
    add_strut(bm_mount, Vector((0.17, 0.0, 0.035)), t_il + Vector((-0.02, 0.0, 0.035)), 0.024)
    make_part("Robot_LidarMount", bm_mount, mats["robot_aluminum"])

    bm_l_base, bm_l_win = bmesh.new(), bmesh.new()
    add_box(bm_l_base, Vector((0.0, 0.0, -0.022)), (0.065, 0.065, 0.020))
    add_cylinder_segment(bm_l_base, Vector((0, 0, 0.014)), Vector((0, 0, 0.030)), 0.031, segs=20)
    make_part("Livox_Mid360_Housing", bm_l_base, mats["robot_carbon"], loc=t_il, rot=(roll_rad, pitch_rad, 0.0), smooth=True)
    add_cylinder_segment(bm_l_win, Vector((0, 0, -0.012)), Vector((0, 0, 0.015)), 0.032, segs=20)
    make_part("Livox_Mid360_Window", bm_l_win, mats["lidar_window"], loc=t_il, rot=(roll_rad, pitch_rad, 0.0), smooth=True)

    return root, wheel_objs, arm_objs


# ---------------------------------------------------------------------------
# 5. Procedural Overcast Cloud Sky, Diffused Sunlight & Mist Pass Haze
# ---------------------------------------------------------------------------
def setup_world_and_lighting(col_lights: bpy.types.Collection) -> None:
    scene = bpy.context.scene
    world = bpy.data.worlds.new("PowerlineOvercastWorld")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputWorld")
    out.location = (760, 0)
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.location = (480, 0)
    bg.inputs["Strength"].default_value = 1.35

    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    tex_coord.location = (-820, 120)
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep.location = (-580, 220)
    nt.links.new(tex_coord.outputs["Generated"], sep.inputs["Vector"])

    # Sky vertical gradient (pale misty horizon -> soft overcast blue-grey zenith)
    ramp_sky = nt.nodes.new("ShaderNodeValToRGB")
    ramp_sky.location = (-260, 240)
    ramp_sky.color_ramp.elements[0].position = 0.0
    ramp_sky.color_ramp.elements[0].color = (0.76, 0.80, 0.84, 1.0)
    ramp_sky.color_ramp.elements[1].position = 0.30
    ramp_sky.color_ramp.elements[1].color = (0.50, 0.60, 0.72, 1.0)
    e2 = ramp_sky.color_ramp.elements.new(0.85)
    e2.color = (0.34, 0.46, 0.64, 1.0)
    nt.links.new(sep.outputs["Z"], ramp_sky.inputs["Fac"])

    # Stretched procedural overcast stratocumulus clouds
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.location = (-600, -100)
    mapping.inputs["Scale"].default_value = (2.2, 2.2, 9.0)
    nt.links.new(tex_coord.outputs["Generated"], mapping.inputs["Vector"])

    cloud_noise = nt.nodes.new("ShaderNodeTexNoise")
    cloud_noise.location = (-380, -100)
    cloud_noise.inputs["Scale"].default_value = 2.6
    cloud_noise.inputs["Detail"].default_value = 8.0
    cloud_noise.inputs["Roughness"].default_value = 0.65
    nt.links.new(mapping.outputs["Vector"], cloud_noise.inputs["Vector"])

    cloud_ramp = nt.nodes.new("ShaderNodeValToRGB")
    cloud_ramp.location = (-120, -100)
    cloud_ramp.color_ramp.elements[0].position = 0.38
    cloud_ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
    cloud_ramp.color_ramp.elements[1].position = 0.78
    cloud_ramp.color_ramp.elements[1].color = (0.68, 0.68, 0.68, 1.0)
    nt.links.new(cloud_noise.outputs["Fac"], cloud_ramp.inputs["Fac"])

    mix_clouds = nt.nodes.new("ShaderNodeMix")
    mix_clouds.data_type = "RGBA"
    mix_clouds.location = (220, 80)
    mix_clouds.inputs[7].default_value = (0.86, 0.88, 0.90, 1.0)  # soft overcast cloud deck
    nt.links.new(cloud_ramp.outputs["Color"], mix_clouds.inputs[0])
    nt.links.new(ramp_sky.outputs["Color"], mix_clouds.inputs[6])
    nt.links.new(mix_clouds.outputs[2], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    # Atmospheric mountain haze via Mist Pass + Compositor (zero noise, infinite sky preserved!)
    scene.view_layers[0].use_pass_mist = True
    world.mist_settings.use_mist = True
    world.mist_settings.start = 42.0
    world.mist_settings.depth = 380.0
    world.mist_settings.falloff = "QUADRATIC"

    scene.use_nodes = True
    cnt = scene.node_tree
    cnt.nodes.clear()
    rl = cnt.nodes.new("CompositorNodeRLayers")
    rl.location = (-300, 0)
    mist_mul = cnt.nodes.new("CompositorNodeMath")
    mist_mul.operation = "MULTIPLY"
    mist_mul.inputs[1].default_value = 0.62
    mist_mul.location = (-50, -140)
    mix_haze = cnt.nodes.new("CompositorNodeMixRGB")
    mix_haze.blend_type = "MIX"
    mix_haze.inputs[2].default_value = (0.76, 0.80, 0.84, 1.0)
    mix_haze.location = (180, 0)
    comp_out = cnt.nodes.new("CompositorNodeComposite")
    comp_out.location = (440, 0)
    cnt.links.new(rl.outputs["Mist"], mist_mul.inputs[0])
    cnt.links.new(mist_mul.outputs["Value"], mix_haze.inputs["Fac"])
    cnt.links.new(rl.outputs["Image"], mix_haze.inputs["Image"] if "Image" in mix_haze.inputs else mix_haze.inputs[1])
    cnt.links.new(mix_haze.outputs["Image"], comp_out.inputs["Image"])

    sun_data = bpy.data.lights.new(name="Sun_Daylight", type="SUN")
    sun_data.energy = 3.8
    sun_data.color = (1.0, 0.97, 0.92)
    sun_data.angle = math.radians(6.0)
    sun_obj = bpy.data.objects.new(name="Sun_Daylight", object_data=sun_data)
    sun_obj.rotation_euler = Euler((math.radians(48.0), math.radians(16.0), math.radians(-36.0)), "XYZ")
    link_obj(sun_obj, col_lights)

    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        pass
    scene.view_settings.exposure = 0.12


def export_collection_to_ply(col: bpy.types.Collection, out_path: Path, exclude_prefixes: Tuple[str, ...] = ()) -> int:
    depsgraph = bpy.context.evaluated_depsgraph_get()
    all_verts, all_faces = [], []
    v_offset = 0
    for obj in col.objects:
        if obj.type != "MESH":
            continue
        if any(obj.name.startswith(p) for p in exclude_prefixes):
            continue
        ev_obj = obj.evaluated_get(depsgraph)
        me = ev_obj.to_mesh()
        me.calc_loop_triangles()
        mw = obj.matrix_world
        nv = len(me.vertices)
        if nv == 0 or len(me.loop_triangles) == 0:
            ev_obj.to_mesh_clear()
            continue
        coords = np.empty((nv, 3), dtype=np.float32)
        for i, v in enumerate(me.vertices):
            p = mw @ v.co
            coords[i] = (p.x, p.y, p.z)
        tris = np.empty((len(me.loop_triangles), 3), dtype=np.int32)
        for i, tri in enumerate(me.loop_triangles):
            tris[i] = (tri.vertices[0] + v_offset, tri.vertices[1] + v_offset, tri.vertices[2] + v_offset)
        all_verts.append(coords)
        all_faces.append(tris)
        v_offset += nv
        ev_obj.to_mesh_clear()

    if not all_verts:
        return 0
    V = np.vstack(all_verts)
    F = np.vstack(all_faces)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        header = (
            "ply\nformat binary_little_endian 1.0\n"
            f"element vertex {len(V)}\nproperty float x\nproperty float y\nproperty float z\n"
            f"element face {len(F)}\nproperty list uchar int vertex_indices\nend_header\n"
        )
        f.write(header.encode("ascii"))
        V.astype("<f4").tofile(f)
        face_dtype = np.dtype([("cnt", "<u1"), ("idx", "<i4", (3,))])
        fdata = np.empty(len(F), dtype=face_dtype)
        fdata["cnt"] = 3
        fdata["idx"] = F.astype("<i4")
        fdata.tofile(f)
    return len(F)


def export_bmesh_to_ply(bm: bmesh.types.BMesh, out_path: Path, extra_col: bpy.types.Collection | None = None) -> int:
    """Export an in-memory BMesh (optionally merged with a Blender Collection) to binary PLY without bloating .blend."""
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    all_verts = []
    all_faces = []
    v_offset = 0

    if len(bm.verts) > 0 and len(bm.faces) > 0:
        coords = np.array([(v.co.x, v.co.y, v.co.z) for v in bm.verts], dtype=np.float32)
        tris = np.array([(f.verts[0].index, f.verts[1].index, f.verts[2].index) for f in bm.faces], dtype=np.int32)
        all_verts.append(coords)
        all_faces.append(tris)
        v_offset += len(coords)

    if extra_col is not None:
        depsgraph = bpy.context.evaluated_depsgraph_get()
        for obj in extra_col.objects:
            if obj.type != "MESH":
                continue
            ev_obj = obj.evaluated_get(depsgraph)
            me = ev_obj.to_mesh()
            me.calc_loop_triangles()
            mw = obj.matrix_world
            nv = len(me.vertices)
            if nv == 0 or len(me.loop_triangles) == 0:
                ev_obj.to_mesh_clear()
                continue
            coords = np.empty((nv, 3), dtype=np.float32)
            for i, v in enumerate(me.vertices):
                p = mw @ v.co
                coords[i] = (p.x, p.y, p.z)
            tris = np.empty((len(me.loop_triangles), 3), dtype=np.int32)
            for i, tri in enumerate(me.loop_triangles):
                tris[i] = (tri.vertices[0] + v_offset, tri.vertices[1] + v_offset, tri.vertices[2] + v_offset)
            all_verts.append(coords)
            all_faces.append(tris)
            v_offset += nv
            ev_obj.to_mesh_clear()

    if not all_verts:
        return 0
    V = np.vstack(all_verts)
    F = np.vstack(all_faces)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        header = (
            "ply\nformat binary_little_endian 1.0\n"
            f"element vertex {len(V)}\nproperty float x\nproperty float y\nproperty float z\n"
            f"element face {len(F)}\nproperty list uchar int vertex_indices\nend_header\n"
        )
        f.write(header.encode("ascii"))
        V.astype("<f4").tofile(f)
        face_dtype = np.dtype([("cnt", "<u1"), ("idx", "<i4", (3,))])
        fdata = np.empty(len(F), dtype=face_dtype)
        fdata["cnt"] = 3
        fdata["idx"] = F.astype("<i4")
        fdata.tofile(f)
    return len(F)


def build_video_timeline(cfg: Dict, t_max: float) -> Tuple[np.ndarray, List[str], np.ndarray]:
    vp = cfg["video_pacing"]
    fps = int(vp["fps"])
    segs = vp["segments"]
    sim_times, labels, speeds = [], [], []
    for idx, (t0, t1, spd, label) in enumerate(segs):
        t0 = float(t0)
        t1 = float(t_max if idx == len(segs) - 1 else min(float(t1), t_max))
        spd = float(spd)
        if t1 <= t0:
            continue
        n_f = max(1, int(round(((t1 - t0) / spd) * fps)))
        ts = np.linspace(t0, t1, n_f, endpoint=(idx == len(segs) - 1))
        for tv in ts:
            sim_times.append(float(tv))
            labels.append(str(label))
            speeds.append(spd)
    return np.asarray(sim_times, dtype=np.float64), labels, np.asarray(speeds, dtype=np.float64)


def animate_scene_and_cameras(
    cfg: Dict,
    robot_root: bpy.types.Object,
    wheel_objs: List[bpy.types.Object],
    arm_objs: List[bpy.types.Object],
    col_cams: bpy.types.Collection,
) -> None:
    gt = np.load(PROJECT_ROOT / "sim_data" / "gt_trajectory.npz")
    t_gt, p_imu, q_gi, s_arr, damp_arr = gt["t"], gt["p_imu"], gt["q_gi"], gt["s"], gt["damper_phase"]

    sim_times, labels, speeds = build_video_timeline(cfg, float(t_gt[-1]))
    n_frames = len(sim_times)
    fps = int(cfg["video_pacing"]["fps"])

    scene = bpy.context.scene
    scene.render.fps = fps
    scene.frame_start = 1
    scene.frame_end = n_frames

    np.savez(
        PROJECT_ROOT / "sim_data" / "video_timeline.npz",
        frame=np.arange(1, n_frames + 1, dtype=np.int32),
        sim_time=sim_times,
        speed=speeds,
        label=np.array(labels),
        fps=np.array([fps]),
    )

    robot_root.rotation_mode = "QUATERNION"
    cam_target = bpy.data.objects.new("Cam_TrackTarget", None)
    link_obj(cam_target, col_cams)

    cam_data = bpy.data.cameras.new("Camera_MainFollow")
    cam_data.lens = 38.0
    cam_data.clip_start = 0.1
    cam_data.clip_end = 1200.0
    cam_data.dof.use_dof = True
    cam_data.dof.focus_object = cam_target
    cam_data.dof.aperture_fstop = 5.6
    cam_obj = bpy.data.objects.new("Camera_MainFollow", cam_data)
    link_obj(cam_obj, col_cams)
    trk = cam_obj.constraints.new(type="TRACK_TO")
    trk.target = cam_target
    trk.track_axis = "TRACK_NEGATIVE_Z"
    trk.up_axis = "UP_Y"
    scene.camera = cam_obj

    r_pulley = 0.048
    s0 = float(s_arr[0])

    for f_idx in range(n_frames):
        frame = f_idx + 1
        ts = float(sim_times[f_idx])
        idx = int(np.clip(np.searchsorted(t_gt, ts), 0, len(t_gt) - 1))

        pos = Vector(p_imu[idx])
        qx, qy, qz, qw = q_gi[idx]
        robot_root.location = pos
        robot_root.rotation_quaternion = Quaternion((qw, qx, qy, qz)).normalized()
        robot_root.keyframe_insert(data_path="location", frame=frame)
        robot_root.keyframe_insert(data_path="rotation_quaternion", frame=frame)

        ang_w = (float(s_arr[idx]) - s0) / r_pulley
        for w_obj in wheel_objs:
            w_obj.rotation_euler = Euler((0.0, ang_w, 0.0), "XYZ")
            w_obj.keyframe_insert(data_path="rotation_euler", frame=frame)

        dp = float(damp_arr[idx])
        if len(arm_objs) == 2:
            arm_objs[0].rotation_euler = Euler((0.0, -0.32 * dp, 0.0), "XYZ")
            arm_objs[1].rotation_euler = Euler((0.0,  0.24 * dp, 0.0), "XYZ")
            arm_objs[0].keyframe_insert(data_path="rotation_euler", frame=frame)
            arm_objs[1].keyframe_insert(data_path="rotation_euler", frame=frame)

        if ts < 6.0:
            u = ts / 6.0
            cam_off = Vector((-4.2 + 1.8 * u, 6.2 - 2.4 * u, 1.3 - 0.5 * u))
            lens = 36.0 + 10.0 * u
        elif ts < 16.0:
            u = (ts - 6.0) / 10.0
            cam_off = Vector((-2.4 + 4.4 * u, 3.8 - 0.6 * math.sin(math.pi * u), 0.75 - 0.25 * u))
            lens = 48.0 - 6.0 * u
        elif ts < 82.0:
            u = (ts - 16.0) / 66.0
            cam_off = Vector((
                -5.4 - 3.2 * math.sin(math.pi * u),
                5.8 + 4.0 * math.sin(math.pi * u),
                1.7 + 1.6 * math.sin(math.pi * u),
            ))
            lens = 32.0
        else:
            u = min(1.0, (ts - 82.0) / max(1.0, float(t_gt[-1]) - 82.0))
            cam_off = Vector((-5.5 + 1.0 * u, 4.8 + 1.4 * u, 1.4 - 0.2 * u))
            lens = 38.0

        cam_target.location = pos + Vector((0.35, 0.0, -0.15))
        cam_target.keyframe_insert(data_path="location", frame=frame)
        cam_obj.location = pos + cam_off
        cam_obj.keyframe_insert(data_path="location", frame=frame)
        cam_data.lens = lens
        cam_data.keyframe_insert(data_path="lens", frame=frame)

    # Exact frame lookup for our 4 Cycles hero showcase stills (robot always framed dead-center!)
    def frame_for_x(target_x: float) -> Tuple[int, Vector]:
        gt_idx = int(np.argmin(np.abs(gt["x"] - target_x)))
        t_target = float(t_gt[gt_idx])
        f_idx = int(np.argmin(np.abs(sim_times - t_target)))
        return f_idx + 1, Vector(p_imu[gt_idx])

    f1, p1 = frame_for_x(5.2)
    f2, p2 = frame_for_x(10.5)
    f3, p3 = frame_for_x(76.0)
    f4, p4 = frame_for_x(142.5)

    still_specs = [
        ("Cam_Still_01_TowerA_Hero",     p1 + Vector((-5.2, 7.6, 1.3)), p1 + Vector((-0.8, -0.5, -0.1)), 35.0, f1, "still_01_tower_a_hero.png"),
        ("Cam_Still_02_Damper_Closeup",  p2 + Vector((-1.4, 2.5, 0.45)), p2 + Vector((0.0, 0.0, -0.18)), 52.0, f2, "still_02_damper_closeup.png"),
        ("Cam_Still_03_MidSpan_Valley",  p3 + Vector((-8.5, 9.5, 3.2)),  p3 + Vector((0.5, 0.0, -0.4)),  30.0, f3, "still_03_midspan_valley.png"),
        ("Cam_Still_04_TowerB_Forest",   p4 + Vector((-7.8, 5.8, 1.6)),  p4 + Vector((2.5, -1.2, 0.2)),  35.0, f4, "still_04_tower_b_forest.png"),
    ]
    still_meta = []
    for cname, cloc, ctgt, clens, fr, fname in still_specs:
        cd = bpy.data.cameras.new(cname)
        cd.lens = clens
        cd.clip_end = 1200.0
        co = bpy.data.objects.new(cname, cd)
        co.location = cloc
        co.rotation_euler = (ctgt - cloc).normalized().to_track_quat("-Z", "Y").to_euler()
        link_obj(co, col_cams)
        still_meta.append({"camera": cname, "frame": int(fr), "filename": fname})

    with open(PROJECT_ROOT / "sim_data" / "still_frames.json", "w", encoding="utf-8") as f:
        json.dump(still_meta, f, indent=2)


def main() -> None:
    cfg = load_sim_config()
    clear_scene()
    mats = create_materials()

    col_struct = get_or_create_collection("01_Structures_Towers_Buildings")
    col_wire_main = get_or_create_collection("02_Main_Conductor")
    col_wires_par = get_or_create_collection("03_Parallel_Conductors")
    col_terrain_rc = get_or_create_collection("04_Terrain_Raycast")
    col_foliage_vis = get_or_create_collection("04b_Forest_And_Shrubs_Visual")
    col_visual_bg = get_or_create_collection("05_Visual_Backdrop_Far")
    col_robot = get_or_create_collection("06_Hybrid_Robot")
    col_cams = get_or_create_collection("07_Cameras_And_Lights")

    c_cfg = cfg["catenary"]
    tw_cfg = cfg["towers"]
    t_a = np.array(c_cfg["tower_a"], dtype=np.float64)
    t_b = np.array(c_cfg["tower_b"], dtype=np.float64)
    a_val = float(c_cfg["catenary_a"])
    r_wire = float(c_cfg["wire_radius"])
    ty_center = float(tw_cfg["centerline_y"])
    arm_half = abs(t_a[1] - ty_center)

    main_span = CatenarySpan(t_a, t_b, a_val)
    span_prev = CatenarySpan(np.array([float(tw_cfg["tower_prev_x"]), t_a[1], t_a[2] - 1.5]), t_a, a_val)
    span_next = CatenarySpan(t_b, np.array([float(tw_cfg["tower_c_x"]), t_b[1], t_b[2] + 5.5]), a_val)

    # Exact departure slopes dz/dx at each tower so glass tension insulators align flush with conductors!
    def slope_at(sp: CatenarySpan, x: float, sign: float) -> float:
        p0 = sp.point_from_x(x)
        p1 = sp.point_from_x(x + sign * 2.15)
        return float((p1[2] - p0[2]) / 2.15)

    tower_defs = [
        ("Tower_Prev", float(tw_cfg["tower_prev_x"]), float(tw_cfg["tower_prev_base_z"]), float(t_a[2]) - 1.5,
         slope_at(span_prev, span_prev.tower_a[0], +1.0), -0.18),
        ("Tower_A",    float(tw_cfg["tower_a_x"]),    float(tw_cfg["tower_a_base_z"]),    float(t_a[2]),
         slope_at(main_span, t_a[0], +1.0), slope_at(span_prev, t_a[0], -1.0)),
        ("Tower_B",    float(tw_cfg["tower_b_x"]),    float(tw_cfg["tower_b_base_z"]),    float(t_b[2]),
         slope_at(span_next, t_b[0], +1.0), slope_at(main_span, t_b[0], -1.0)),
        ("Tower_C",    float(tw_cfg["tower_c_x"]),    float(tw_cfg["tower_c_base_z"]),    float(t_b[2]) + 5.5,
         -0.18, slope_at(span_next, span_next.tower_b[0], -1.0)),
    ]
    for nm, tx, bz, mz, sl_pos, sl_neg in tower_defs:
        build_lattice_tower(nm, tx, ty_center, bz, mz, arm_half, mats, col_struct, sl_pos, sl_neg, insulator_len=2.05)

    # Main conductor + Stockbridge dampers
    build_catenary_tube("Conductor_Main_SpanAB", main_span, r_wire, mats["conductor"], col_wire_main, n_len=280, n_ring=10, x_clip_margin=2.15)
    for i, dx in enumerate(c_cfg["damper_x_positions"]):
        build_stockbridge_damper(f"Stockbridge_Damper_{i+1}", main_span, float(dx), mats, col_struct)

    build_catenary_tube("Conductor_Main_Prev", span_prev, r_wire, mats["conductor"], col_wires_par, n_len=140, n_ring=8, x_clip_margin=2.15)
    build_catenary_tube("Conductor_Main_Next", span_next, r_wire, mats["conductor"], col_wires_par, n_len=140, n_ring=8, x_clip_margin=2.15)

    # All 7 parallel phase conductors & overhead ground wires
    for w_idx, (dy, dz, rad, is_gw) in enumerate(tw_cfg["parallel_wires"]):
        mat_w = mats["ground_wire"] if is_gw else mats["conductor"]
        a_w = a_val * (1.28 if is_gw else 1.0)
        off = np.array([0.0, float(dy), float(dz)], dtype=np.float64)
        clip_m = 0.25 if is_gw else 2.15
        for s_name, sp_base in [("AB", (t_a, t_b)), ("Prev", (span_prev.tower_a, t_a)), ("Next", (t_b, span_next.tower_b))]:
            sp = CatenarySpan(sp_base[0] + off, sp_base[1] + off, a_w)
            build_catenary_tube(
                f"Wire_Par{w_idx}_{s_name}", sp, float(rad), mat_w, col_wires_par,
                n_len=(180 if s_name == "AB" else 100), n_ring=6, x_clip_margin=clip_m,
            )

    bm_fol_proxy, bm_solid_props = build_terrain_and_environment(
        cfg, mats, col_terrain_rc, col_foliage_vis, col_struct, col_visual_bg
    )

    # Build hybrid robot at origin {I}, export clean self-occlusion PLY BEFORE animating!
    robot_root, wheel_objs, arm_objs = build_hybrid_robot(cfg, mats, col_robot)
    bpy.context.view_layer.update()

    assets_dir = PROJECT_ROOT / "sim_assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    n_rob = export_collection_to_ply(col_robot, assets_dir / "mesh_robot_body.ply", exclude_prefixes=("Livox_Mid360_",))
    n_str = export_collection_to_ply(col_struct, assets_dir / "mesh_structures.ply")
    n_wm = export_collection_to_ply(col_wire_main, assets_dir / "mesh_wire_main.ply")
    n_wp = export_collection_to_ply(col_wires_par, assets_dir / "mesh_wires_parallel.ply")
    n_ter = export_bmesh_to_ply(bm_solid_props, assets_dir / "mesh_terrain.ply", extra_col=col_terrain_rc)
    n_fol = export_bmesh_to_ply(bm_fol_proxy, assets_dir / "mesh_foliage.ply")
    bm_solid_props.free()
    bm_fol_proxy.free()
    # Remove legacy combined proxy PLY if present so sim_assets stays tidy
    legacy_ply = assets_dir / "mesh_terrain_foliage.ply"
    if legacy_ply.exists():
        legacy_ply.unlink()
    print(
        f"[Exported Raycast PLYs] structures={n_str} tris, wire_main={n_wm} tris, "
        f"wires_par={n_wp} tris, terrain_trunks={n_ter} tris, foliage_organic={n_fol} tris, robot_self={n_rob} tris"
    )

    setup_world_and_lighting(col_cams)
    animate_scene_and_cameras(cfg, robot_root, wheel_objs, arm_objs, col_cams)

    # Configure Cycles OPTIX GPU as default render engine for cinematic realism!
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = (d.type == "OPTIX")
    scene.cycles.device = "GPU"
    scene.cycles.samples = 48
    scene.cycles.use_denoising = True
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.025
    # High transparent bounce limit so layered alpha-masked pine/fir twig cards never render black!
    scene.cycles.max_bounces = 8
    scene.cycles.diffuse_bounces = 4
    scene.cycles.glossy_bounces = 4
    scene.cycles.transparent_max_bounces = 24
    scene.render.resolution_x = 1280
    scene.render.resolution_y = 720
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"

    blend_path = assets_dir / "powerline_scene.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
    # Convert CC0 texture references to clean portable relative paths (//foliage_cc0/...) and re-save
    try:
        bpy.ops.file.make_paths_relative()
        bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
    except Exception as e:
        print(f"[Warn] make_paths_relative skipped: {e}")
    print(f"[Saved Upgraded Blender Project] {blend_path}")


if __name__ == "__main__":
    main()
