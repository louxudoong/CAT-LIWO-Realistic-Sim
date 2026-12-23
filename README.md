# CAT-LIWO Realistic Overhead Power-Line Simulator (Source & Configs)

> **For Coding Agents / LLMs**: Read [`AGENT_CONTEXT.md`](./AGENT_CONTEXT.md) first for the complete ROS1 topic contract, coordinate frames, extrinsics, physical sensor models, and pipeline regeneration commands.

## 1. Overview

This repository contains the clean source code, scripts, and hardware-grade sensor configurations for an offline **overhead power-line crawling-robot simulator** (Blender procedural geometry + C++17 OpenMP BVH ray-tracing ROS1 `.bag` synthesizer):

- **3D Transmission Corridor Geometry**: 150 m unequal-height double-circuit span (steel lattice towers, 28 mm ACSR main conductor, 7 parallel phase/ground wires, Stockbridge dampers, hillside + deep mid-span canyon + conifer forest).
- **Livox Mid-360 LiDAR (10 Hz, 200k pts/s)**: Driven by official `mid360.csv` non-repetitive scan table, microsecond intra-scan motion distortion, 3D chassis/battery self-occlusion, porous foliage ray-marching, grazing thin-wire attenuation, mixed-edge veil pixels, and realistic `tag` bits.
- **6-Axis MEMS IMU (200 Hz, ICM-40609-D model)**: REP-103 `m/s²`, true 6-axis (no leaked ground-truth orientation), scale/cross-axis error, thermal drift + random walk, 16-bit ADC quantization, speed-coupled vibration, and 42 Hz damper-impact ringing.
- **Dual-Wheel Quadrature Encoder (50 Hz, `cat_liwo/WheelEnc`)**: 2048-CPR zero-drift integer tick accumulator, asymmetric front/rear scale error, eccentricity & strand ripple, and wheelbase-staggered slip events.

---

## 2. Repository Structure

```text
.
├── README.md                                  # Project overview and usage
├── AGENT_CONTEXT.md                           # Structured technical spec for LLMs / Coding Agents
├── outputs/eval/replay_realistic_sim.rviz     # RViz preset for replaying generated bags
└── sim_pipeline/
    ├── config/
    │   ├── sim_config.yaml                    # Single source of truth for geometry, dynamics & sensor noise
    │   ├── mid360.csv                         # Official Livox Mid-360 4-channel scan angle table
    │   ├── cat_liwo_realistic_mid360.yaml     # Example CAT-LIWO config (extrinsics, REP-103, topics)
    │   └── fast_lio_realistic_mid360.yaml     # Example FAST-LIO baseline config
    ├── blender_scene/
    │   └── build_powerline_scene.py           # Procedural scene builder + semantic raycast mesh_*.ply exporter
    ├── sensor_sim/
    │   ├── catenary_and_trajectory.py         # Exact unequal-height catenary & C^2 trajectory generator
    │   ├── export_gt_binary.py                # Export GT trajectory & params for C++ raytracer
    │   ├── generate_bag_cpp.cpp               # C++17 OpenMP BVH raytracer + ROS1 .bag synthesizer
    │   └── build_sensor_sim.sh                # Compile generate_bag_cpp
    └── eval_and_video/
        ├── livox_v2_to_v1_relay.py            # Lossless Livox CustomMsg v2 -> v1 relay
        └── replay_in_rviz.sh                  # One-command roscore + CAT-LIWO + RViz + rosbag replay
```

---

## 3. Quick Regeneration Pipeline

1. **Generate ground-truth trajectory** (`sim_data/gt_trajectory.npz`):
   ```bash
   python3 sim_pipeline/sensor_sim/catenary_and_trajectory.py
   ```
2. **Generate semantic raycast meshes** (`sim_assets/mesh_*.ply`, requires Blender 4.5+):
   ```bash
   blender --background --python sim_pipeline/blender_scene/build_powerline_scene.py
   ```
3. **Compile & run C++17 BVH sensor simulator** (~1.3 s for a 101 s `.bag`):
   ```bash
   CATKIN_WS=/path/to/your/catkin_ws bash sim_pipeline/sensor_sim/build_sensor_sim.sh
   python3 sim_pipeline/sensor_sim/export_gt_binary.py
   ./sim_pipeline/sensor_sim/generate_bag_cpp
   ```
4. **Verify generated bag in RViz**:
   ```bash
   CATKIN_WS=/path/to/your/catkin_ws bash sim_pipeline/eval_and_video/replay_in_rviz.sh 1.0
   ```
