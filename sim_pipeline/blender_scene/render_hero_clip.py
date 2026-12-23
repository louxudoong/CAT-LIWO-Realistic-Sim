#!/usr/bin/env python3
"""Render the Blender 4.5 animated hero video clip (EEVEE Next -> H.264 MP4) and 1080p Cycles OPTIX stills.

Run inside Blender with DISPLAY=:1:
  DISPLAY=:1 blender --background \
      sim_assets/powerline_scene.blend --python sim_pipeline/blender_scene/render_hero_clip.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import bpy

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def render_hero_animation() -> None:
    scene = bpy.context.scene
    scene.camera = bpy.data.objects["Camera_MainFollow"]

    # EEVEE Next with screen-space raytracing + soft shadows -> fast & rich metallic/foliage shading!
    scene.render.engine = "BLENDER_EEVEE_NEXT"
    scene.eevee.taa_render_samples = 24
    if hasattr(scene.eevee, "use_raytracing"):
        scene.eevee.use_raytracing = True
    if hasattr(scene.eevee, "use_shadows"):
        scene.eevee.use_shadows = True

    scene.render.resolution_x = 1200
    scene.render.resolution_y = 676
    scene.render.resolution_percentage = 100

    out_mp4 = PROJECT_ROOT / "sim_data" / "blender_hero_raw.mp4"
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    scene.render.image_settings.file_format = "FFMPEG"
    scene.render.ffmpeg.format = "MPEG4"
    scene.render.ffmpeg.codec = "H264"
    scene.render.ffmpeg.constant_rate_factor = "HIGH"
    scene.render.ffmpeg.ffmpeg_preset = "GOOD"
    scene.render.filepath = str(out_mp4)

    n_frames = scene.frame_end - scene.frame_start + 1
    print(f"[BlenderRender] Rendering {n_frames} frames @ 1200x675 (EEVEE Next) -> {out_mp4}")
    t0 = time.time()
    bpy.ops.render.render(animation=True)
    dt = time.time() - t0
    print(f"[BlenderRender] Hero clip finished in {dt:.1f} s ({dt / max(1, n_frames):.3f} s/frame)")


def render_cycles_stills() -> None:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = (d.type == "OPTIX")
    scene.cycles.device = "GPU"
    scene.cycles.samples = 64
    scene.cycles.use_denoising = True
    scene.cycles.use_adaptive_sampling = True
    scene.render.use_persistent_data = True
    scene.render.resolution_x = 1920
    scene.render.resolution_y = 1080
    scene.render.image_settings.file_format = "PNG"

    stills_dir = PROJECT_ROOT / "outputs" / "stills"
    stills_dir.mkdir(parents=True, exist_ok=True)
    with open(PROJECT_ROOT / "sim_data" / "still_frames.json", "r", encoding="utf-8") as f:
        stills = json.load(f)

    for item in stills:
        scene.frame_set(int(item["frame"]))
        scene.camera = bpy.data.objects[item["camera"]]
        out_png = stills_dir / item["filename"]
        scene.render.filepath = str(out_png)
        t0 = time.time()
        bpy.ops.render.render(write_still=True)
        print(f"[CyclesStill] Rendered {out_png.name} in {time.time() - t0:.1f} s")


def main() -> None:
    only_stills = "--stills-only" in sys.argv
    only_video = "--video-only" in sys.argv
    if not only_stills:
        render_hero_animation()
    if not only_video:
        render_cycles_stills()


if __name__ == "__main__":
    main()
