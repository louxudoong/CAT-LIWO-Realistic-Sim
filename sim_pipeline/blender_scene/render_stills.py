#!/usr/bin/env python3
"""Render the 4 preset 1920x1080 Cycles OPTIX hero stills from powerline_scene.blend."""
from __future__ import annotations

import json
import time
from pathlib import Path

import bpy

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    blend_path = PROJECT_ROOT / "sim_assets" / "powerline_scene.blend"
    meta_path = PROJECT_ROOT / "sim_data" / "still_frames.json"
    out_dir = PROJECT_ROOT / "outputs" / "stills"
    out_dir.mkdir(parents=True, exist_ok=True)

    bpy.ops.wm.open_mainfile(filepath=str(blend_path))
    with open(meta_path, "r", encoding="utf-8") as f:
        specs = json.load(f)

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
    scene.cycles.adaptive_threshold = 0.02
    scene.cycles.max_bounces = 8
    scene.cycles.diffuse_bounces = 4
    scene.cycles.glossy_bounces = 4
    scene.cycles.transparent_max_bounces = 24
    scene.render.resolution_x = 1920
    scene.render.resolution_y = 1080
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"

    for sp in specs:
        cam = bpy.data.objects.get(sp["camera"])
        if not cam:
            print(f"[Warn] Camera not found: {sp['camera']}")
            continue
        scene.camera = cam
        scene.frame_set(int(sp["frame"]))
        out_path = out_dir / sp["filename"]
        scene.render.filepath = str(out_path)
        t0 = time.time()
        bpy.ops.render.render(write_still=True)
        print(f"[Still] Rendered {out_path.name} (frame {sp['frame']}) in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
