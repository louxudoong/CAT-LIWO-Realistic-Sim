# AGENT_CONTEXT.md — Structured Technical Reference for LLMs / Coding Agents

> This file is intended for AI assistants and coding agents inspecting this bundle on behalf of a CAT-LIWO collaborator. Every path, topic, frame, parameter, and command below has been verified against the bundled files.

---

## 1. High-Level Purpose & Scope

- **What this bundle is**: A standalone, portable, photorealistic **Blender 4.5 + C++17 OpenMP BVH** simulation and visual showcase pipeline for **CAT-LIWO** (overhead powerline inspection crawling-flying robot). It provides:
  1. Ready-to-view 1080p visual showcase videos (`outputs/demo_01_scene_and_sensors.mp4`, `outputs/demo_02_catliwo_vs_fastlio.mp4`), 4 Cycles OPTIX 1080p stills (`outputs/stills/`), and evaluation plots/metrics (`outputs/eval/`).
  2. A ready-to-play 101.3 s hardware-grade ROS1 bag (`sim_data/realistic_span150m_mid360.bag`) + 200 Hz ground-truth kinematics (`sim_data/gt_trajectory.npz`).
  3. An editable Blender 4.5 scene (`sim_assets/powerline_scene.blend` + CC0 Poly Haven photogrammetry conifers/shrubs/rocks in `sim_assets/foliage_cc0/`, relative texture paths verified `0 missing`) and semantic raycast meshes (`sim_assets/mesh_*.ply`).
  4. Portable, path-independent Python/C++/YAML/Bash source code (`sim_pipeline/`) with zero hardcoded user paths.
- **Relationship to existing `CAT-LIWO` Gazebo simulator**:
  - Complementary, non-overlapping. The main `CAT-LIWO` Git repository already includes a Gazebo-based simulator (`worlds/`, `models/`, `plugins/CatenarySliderPlugin.cc`, `scripts/run_catenary.py`) suited for closed-loop multi-seed paper ablations.
  - This bundle adds a visually realistic mountain powerline corridor + hardware-grade offline sensor synthesizer (official `mid360.csv` scan table, porous foliage ray-marching, edge veil noise, 6-axis 16-bit IMU, 2048-CPR wheelbase-staggered wheel encoders) that generates a full 101 s `.bag` in ~1.3 s.
- **Git status**: Intentionally delivered as a standalone archive (not committed to the `CAT-LIWO` Git repository) to avoid polluting Git history with ~400 MB of videos, `.blend`, PBR textures, and `.bag` binaries. If the team later wishes to integrate only the code into Git, `sim_pipeline/` (excluding `config/mid360.csv` which is 17 MB and downloadable from `Livox-SDK/livox_laser_simulation`) is only ~220 KB of pure source code.

---

## 2. Exact ROS1 Bag Contract (`sim_data/realistic_span150m_mid360.bag`)

- **ROS distribution**: ROS1 Noetic
- **Duration**: `101.305 s` (`t ∈ [0.0, 101.305]`, ROS epoch `1700000000.0 + t`)
- **Motion phases**:
  - `t ∈ [0.0, 5.0] s`: Stationary initialization hold near Tower A (`x = 5.20 m`) for IMU gravity/bias alignment.
  - `t ∈ [5.0, 98.3] s`: Smooth `C²` crawl along 150 m catenary (`x = 5.20 -> 144.79 m`, cruise `1.65 m/s`, slowdowns to `0.70 m/s` over Stockbridge dampers at `x = 10.5 m` and `x = 139.5 m`).
  - `t ∈ [98.3, 101.3] s`: Stationary hold near Tower B.
- **LiDAR degeneracy profile**:
  - Near Tower A (`x < 25 m`): ~2,531 pts/scan (`1,097` structures, `138` wire, `1,294` terrain/pine).
  - Open Canyon Mid-Span (`55 < x < 95 m`): ~158 pts/scan (`132` thin 28 mm wire, `6` struct, `17` fol). Strict blind zone (`struct + foliage < 20 pts/scan`) lasts **24.3 s** (`x = 48.8..89.4 m`).
  - Near Tower B (`x > 125 m`): ~2,998 pts/scan (`704` structures, `136` wire, `2,157` dense pine forest/terrain).

| Topic | ROS1 Message Type | Rate | Count | Key Semantics |
| :--- | :--- | :---: | :---: | :--- |
| `/livox/lidar` | `livox_ros_driver2/CustomMsg` | 10 Hz | 1,011 | `frame_id: "livox_frame"`, `lidar_id: 1`, `timebase` in ns, `offset_time` in ns, `line ∈ {0,1,2,3}` (exact 4-ch ribbon cadence from `mid360.csv`), `reflectivity ∈ [1..205]` (`0-100` diffuse, `101+` specular), `tag`: `0x00` valid clean, `0x01` grazing/deep canopy, `0x04` moderate mixed-edge veil (passes `(tag & 0x30) == 0x00`), `0x28`/`0x2C` severe edge/atmospheric stray (rejected by `(tag & 0x30) == 0x00 \|\| 0x10`). |
| `/livox/imu` | `sensor_msgs/Imu` | 200 Hz | 20,262 | `frame_id: "imu_link"`, **REP-103 `m/s²`** (`imu_rep103: true`, `g = 9.81`), true 6-axis (`orientation = [0,0,0,1]`, `orientation_covariance[0] = -1.0`), realistic diagonal accel/gyro covariances, 16-bit ADC quantized (`0.00479 m/s²`, `0.001065 rad/s`), factory scale/cross-axis error, thermal warm-up + RW bias, RPM-coupled multi-harmonic + AR(1) accel/gyro vibration, 42 Hz damped shock at front/rear damper impacts. |
| `/encoder/data` | `cat_liwo/WheelEnc` | 50 Hz | 5,065 | `frame_id: "body"`, incremental travel `delta_s_front` / `delta_s_rear` [m] over 20 ms window. Zero-drift 2048-CPR integer tick accumulator (`0.147 mm/tick`), front scale `1.037` / rear scale `1.033` (mean `1.035`), tire eccentricity & ACSR strand ripple, wheelbase-staggered (`x ± 0.18 m`) slip at `x = 10.5, 76.0, 139.5 m`. |
| `/gt/odom` | `nav_msgs/Odometry` | 50 Hz | 5,066 | `frame_id: "camera_init"`, `child_frame_id: "body"`, exact IMU pose `{I}` in world `{G}`. |

> **Note for `FAST_LIO` (`livox_ros_driver` v1)**: Official `hku-mars/FAST_LIO` subscribes to `livox_ros_driver/CustomMsg` (v1), whereas `CAT-LIWO` uses `livox_ros_driver2/CustomMsg` (v2). Use `sim_pipeline/eval_and_video/livox_v2_to_v1_relay.py` to relay `/livox/lidar` → `/livox/lidar_v1` losslessly at runtime.

---

## 3. Coordinate Frames, Geometry & Extrinsics (Single Source of Truth: `sim_pipeline/config/sim_config.yaml`)

- **World frame `{G}`**: `+X` along main span (Tower A → Tower B), `+Y` left, `+Z` up (`g_G = [0, 0, -9.81]`).
- **Unequal-height catenary**:
  - `tower_a = [0.0, 0.0, 24.5] m`, `tower_b = [150.0, 0.0, 26.0] m`, `catenary_a = 300.0 m`, `wire_radius = 0.014 m` (28 mm ACSR).
  - Double-circuit tower centerline at `y = -3.6 m`; 7 parallel phase/ground conductors; Stockbridge dampers at `x = 10.5 m` and `x = 139.5 m`.
- **Body / IMU frame `{I}`**: Centered at avionics box (`+X` forward along wire, `+Y` left, `+Z` up).
  - `wheel_base = 0.36 m` (front wheel at `x + 0.18 m`, rear wheel at `x - 0.18 m`).
  - `contact_lever_imu = [0.0, 0.0, -0.18] m` (wheel-wire contact point expressed in `{I}`).
  - Initial pose (`t = 0`): `init_pos = [5.239448, 0.0, 23.461365]`, `init_rot_xyzw = [0.0, 0.110251, 0.0, 0.993904]`.
- **LiDAR `{L}` → IMU `{I}` extrinsics** (inverted front-nose mount: `p_I = R_IL * p_L + T_IL`):
  - `T_IL = [0.26, 0.0, 0.02] m`
  - `R_IL = Ry(-12°) * Rx(180°)` (row-major):
    ```yaml
    extrinsic_R: [0.978148,  0.0,       0.207912,
                  0.0,      -1.0,       0.0,
                  0.207912,  0.0,      -0.978148]
    ```
  - Native Mid-360 vertical FoV `[-7°, +52°]` inverted & pitched `-12°` yields forward vertical coverage `[-40°, +19°]`, side `[-52°, +7°]`, rear `[-64°, -5°]`, with realistic ~38% rear chassis/battery self-occlusion raytraced via `sim_assets/mesh_robot_body.ply`.

---

## 4. Pipeline Architecture & Regeneration Commands

All scripts resolve `PROJECT_ROOT` dynamically relative to their own file location (`Path(__file__).resolve().parents[2]`), and C++ `generate_bag_cpp` resolves root via `argv[1]` or `/proc/self/exe`.

```text
sim_pipeline/config/sim_config.yaml
  ├──► sim_pipeline/sensor_sim/catenary_and_trajectory.py ──► sim_data/gt_trajectory.npz
  │       │
  │       ├──► sim_pipeline/blender_scene/build_powerline_scene.py (Blender 4.5+)
  │       │       ├──► sim_assets/powerline_scene.blend (uses sim_assets/foliage_cc0/)
  │       │       ├──► sim_assets/mesh_{structures,wire_main,wires_parallel,terrain,foliage,robot_body}.ply
  │       │       └──► sim_data/{still_frames.json, video_timeline.npz}
  │       │
  │       └──► sim_pipeline/sensor_sim/export_gt_binary.py ──► sim_data/{gt_traj_for_cpp.bin, sim_params_for_cpp.txt}
  │               └──► sim_pipeline/sensor_sim/generate_bag_cpp (+ mid360.csv + mesh_*.ply)
  │                       ├──► sim_data/realistic_span150m_mid360.bag
  │                       ├──► sim_data/telemetry_{imu,wheel,lidar_stats}.csv
  │                       └──► sim_data/lidar_scans_preview.bin (needed only if re-rendering demo_01)
  │
  └──► Evaluation & Visualization:
          ├── CATKIN_WS=<ws> /usr/bin/python3 sim_pipeline/eval_and_video/run_algorithms.py
          │      └──► outputs/eval/{metrics.json, eval_trajectories.npz, *_out.bag}
          ├── python3 sim_pipeline/eval_and_video/export_eval_plots_and_rviz.py
          │      └──► outputs/eval/{comparison_summary.png, replay_realistic_sim.rviz}
          ├── DISPLAY=:1 blender --background sim_assets/powerline_scene.blend \
          │      --python sim_pipeline/blender_scene/render_hero_clip.py -- --video-only
          │      └──► sim_data/blender_hero_raw.mp4 (needed only if re-rendering demo_01)
          ├── python3 sim_pipeline/eval_and_video/render_demo_01_sensors.py ──► outputs/demo_01_scene_and_sensors.mp4
          └── python3 sim_pipeline/eval_and_video/render_demo_02_comparison.py ──► outputs/demo_02_catliwo_vs_fastlio.mp4
```

### Dependencies by Use Case
- **Play `.bag` with `CAT-LIWO`**: ROS1 Noetic + existing `CAT-LIWO` catkin workspace (`cat_liwo`, `livox_ros_driver2`). Zero extra packages required.
- **Recompile `generate_bag_cpp.cpp`**: `g++` (C++17 + OpenMP), `Eigen3`, ROS1 Noetic (`rosbag`, `roscpp`, `console_bridge`) + `CAT-LIWO` & `livox_ros_driver2` generated headers (`CATKIN_WS=<ws> bash sim_pipeline/sensor_sim/build_sensor_sim.sh`).
- **Python scripts (trajectory, plotting, video compositing)**: `numpy`, `scipy`, `pyyaml`, `matplotlib`, `opencv-python`, `ffmpeg` (for MP4 encoding). `run_algorithms.py` uses system `/usr/bin/python3` with ROS `rosbag`.
- **Edit/render Blender scene**: Blender 4.5+ LTS (Cycles OPTIX/CUDA GPU recommended; EEVEE Next requires an X11/Wayland `DISPLAY`).

---

## 5. Reference Verification Metrics (`outputs/eval/metrics.json`)

- **CAT-LIWO** (config: `sim_pipeline/config/cat_liwo_realistic_mid360.yaml`):
  - `rmse_3d_m`: `0.244 m`, `max_3d_m`: `0.358 m`, `rmse_z_m`: `0.137 m`, `rmse_y_m`: `0.071 m`, `end_drift_m`: `0.322 m`, `att_rmse_deg`: `0.325°`
  - Online parameter estimation: `alpha_w` converged to `1.0356 ± 0.0019` (true mean `1.0350`), `a_hat` converged to `297.5–301.5 m` (true `300.0 m`).
- **Official `hku-mars/FAST_LIO`** (config: `sim_pipeline/config/fast_lio_realistic_mid360.yaml`, via `livox_v2_to_v1_relay.py`):
  - `rmse_3d_m`: `1.036 m`, `max_3d_m`: `1.991 m`, `rmse_z_m`: `0.074 m`, `rmse_y_m`: `0.857 m`, `end_drift_m`: `1.979 m`, `att_rmse_deg`: `1.212°`

---

## 6. Known Boundaries & Honest Engineering Notes

1. **Open-loop kinematics, not closed-loop physics**: The robot pose trajectory is analytically prescribed along the exact catenary with realistic dynamics perturbations (pendulum roll sway, elastic wire vertical/pitch bounce, damper bump, `C²` smooth acceleration) rather than solved by a rigid-body physics engine.
2. **Decoupled visual vs. raycast foliage**: Visual rendering in `powerline_scene.blend` uses CC0 Poly Haven photogrammetry conifers/shrubs/rocks (`sim_assets/foliage_cc0/`), while C++ LiDAR raytracing uses lightweight semantically separated meshes (`mesh_terrain.ply` solid ground/trunks/rocks + `mesh_foliage.ply` multi-lobe porous crowns with 32% needle-gap pass-through and exponential canopy scatter) placed at identical `(tx, ty, tz, h)` coordinates.
3. **Not a substitute for real field hardware data**: While the sensor models closely replicate Mid-360 / ICM-40609-D / quadrature wheel characteristics for algorithm stress-testing and visualization, real-world wind gusts, electromagnetic interference, and live-line testing remain necessary for final hardware validation.
4. **Omitted regenerable caches**: To keep the archive compact, `sim_data/blender_hero_raw.mp4`, `sim_data/lidar_scans_preview.bin`, `sim_data/gt_traj_for_cpp.bin`, and `outputs/eval/*_out.bag` are not bundled. Re-running `export_gt_binary.py` + `generate_bag_cpp` recreates the `.bin` caches in ~2 s; re-running `render_hero_clip.py --video-only` recreates `blender_hero_raw.mp4` (~19 min on RTX 4060).
