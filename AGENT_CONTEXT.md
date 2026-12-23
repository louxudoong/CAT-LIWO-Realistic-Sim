# AGENT_CONTEXT.md — Technical Reference for Rebuilding / Extending the Simulator

> This file provides a clean, verified technical specification for AI coding agents working on or rebuilding the overhead power-line realistic simulator. Heavy generated artifacts (`sim_assets/`, `sim_data/`, showcase videos/stills, and old benchmark scripts) have been stripped from this repository.

---

## 1. Scope & Core Architecture

- **Purpose**: Fast, hardware-grade offline simulation pipeline for overhead power-line inspection robots, combining procedural 3D corridor/robot mesh generation with a C++17 OpenMP BVH ray-tracing ROS1 `.bag` synthesizer (~1.3 s to generate a 101 s multi-sensor bag).
- **Single Source of Truth**: [`sim_pipeline/config/sim_config.yaml`](sim_pipeline/config/sim_config.yaml) defines corridor geometry, robot kinematics, LiDAR/IMU/wheel physical parameters, and extrinsics.
- **Path Resolution**: All Python scripts resolve `PROJECT_ROOT` dynamically relative to `__file__` (`Path(__file__).resolve().parents[2]`), and `generate_bag_cpp` resolves root via `argv[1]` or `/proc/self/exe`.

```text
sim_pipeline/config/sim_config.yaml
  ├──► sim_pipeline/sensor_sim/catenary_and_trajectory.py ──► sim_data/gt_trajectory.npz
  │       │
  │       ├──► sim_pipeline/blender_scene/build_powerline_scene.py (Blender 4.5+)
  │       │       └──► sim_assets/mesh_{structures,wire_main,wires_parallel,terrain,foliage,robot_body}.ply
  │       │
  │       └──► sim_pipeline/sensor_sim/export_gt_binary.py ──► sim_data/{gt_traj_for_cpp.bin, sim_params_for_cpp.txt}
  │               └──► sim_pipeline/sensor_sim/generate_bag_cpp (+ mid360.csv + mesh_*.ply)
  │                       ├──► sim_data/realistic_span150m_mid360.bag
  │                       └──► sim_data/telemetry_{imu,wheel,lidar_stats}.csv
  │
  └──► Verification & Algorithm Interface:
          ├── sim_pipeline/config/{cat_liwo,fast_lio}_realistic_mid360.yaml
          ├── sim_pipeline/eval_and_video/livox_v2_to_v1_relay.py
          └── sim_pipeline/eval_and_video/replay_in_rviz.sh (+ outputs/eval/replay_realistic_sim.rviz)
```

---

## 2. ROS1 Bag Contract (`sim_data/realistic_span150m_mid360.bag`)

- **ROS distribution**: ROS1 Noetic
- **Motion phases**:
  - `t ∈ [0.0, 5.0] s`: Stationary initialization hold near Tower A (`x = 5.20 m`) for IMU gravity/bias alignment.
  - `t ∈ [5.0, 98.3] s`: Smooth `C²` crawl along 150 m catenary (`x = 5.20 -> 144.79 m`, cruise `1.65 m/s`, slowdowns to `0.70 m/s` over Stockbridge dampers at `x = 10.5 m` and `x = 139.5 m`).
  - `t ∈ [98.3, 101.3] s`: Stationary hold near Tower B.

| Topic | ROS1 Message Type | Rate | Key Semantics |
| :--- | :--- | :---: | :--- |
| `/livox/lidar` | `livox_ros_driver2/CustomMsg` | 10 Hz | `frame_id: "livox_frame"`, `lidar_id: 1`, `timebase` & `offset_time` in ns, `line ∈ {0,1,2,3}` (from `mid360.csv`), `reflectivity ∈ [1..205]` (`0-100` diffuse, `101+` specular), `tag`: `0x00` clean, `0x01` grazing/canopy, `0x04` moderate mixed-edge veil, `0x28`/`0x2C` severe stray/edge veil. |
| `/livox/imu` | `sensor_msgs/Imu` | 200 Hz | `frame_id: "imu_link"`, **REP-103 `m/s²`** (`imu_rep103: true`, `g = 9.81`), true 6-axis (`orientation = [0,0,0,1]`, `orientation_covariance[0] = -1.0`), 16-bit ADC quantized, scale/cross-axis error, thermal warm-up + RW bias, RPM-coupled vibration, 42 Hz damper shock ringing. |
| `/encoder/data` | `cat_liwo/WheelEnc` | 50 Hz | `frame_id: "body"`, incremental travel `delta_s_front` / `delta_s_rear` [m] over 20 ms window. Zero-drift 2048-CPR integer tick accumulator (`0.147 mm/tick`), asymmetric front/rear scale (`1.037`/`1.033`), tire eccentricity & ACSR strand ripple, wheelbase-staggered (`x ± 0.18 m`) slip. |
| `/gt/odom` | `nav_msgs/Odometry` | 50 Hz | `frame_id: "camera_init"`, `child_frame_id: "body"`, exact IMU pose `{I}` in world `{G}`. |

> For `livox_ros_driver` v1 consumers (e.g., official `FAST_LIO`), use `sim_pipeline/eval_and_video/livox_v2_to_v1_relay.py` to relay `/livox/lidar` → `/livox/lidar_v1`.

---

## 3. Coordinate Frames, Geometry & Extrinsics

- **World frame `{G}`**: `+X` along main span (Tower A → Tower B), `+Y` left, `+Z` up (`g_G = [0, 0, -9.81]`).
- **Default Catenary Geometry**:
  - `tower_a = [0.0, 0.0, 24.5] m`, `tower_b = [150.0, 0.0, 26.0] m`, `catenary_a = 300.0 m`, `wire_radius = 0.014 m` (28 mm ACSR).
  - Double-circuit tower centerline at `y = -3.6 m`; 7 parallel phase/ground conductors; Stockbridge dampers at `x = 10.5 m` and `x = 139.5 m`.
- **Body / IMU frame `{I}`**: Centered at avionics box (`+X` forward along wire, `+Y` left, `+Z` up).
  - `wheel_base = 0.36 m`, `contact_lever_imu = [0.0, 0.0, -0.18] m`.
- **LiDAR `{L}` → IMU `{I}` Extrinsics** (`p_I = R_IL * p_L + T_IL`, inverted front-nose mount):
  - `T_IL = [0.26, 0.0, 0.02] m`
  - `R_IL = Ry(-12°) * Rx(180°)` (row-major):
    ```yaml
    extrinsic_R: [0.978148,  0.0,       0.207912,
                  0.0,      -1.0,       0.0,
                  0.207912,  0.0,      -0.978148]
    ```
  - Native Mid-360 vertical FoV `[-7°, +52°]` inverted & pitched `-12°` gives forward vertical coverage `[-40°, +19°]`, with 3D chassis/battery self-occlusion raytraced via `sim_assets/mesh_robot_body.ply`.

---

## 4. Build & Runtime Dependencies

- **C++ BVH Sensor Simulator (`generate_bag_cpp.cpp`)**: `g++` (C++17 + OpenMP), `Eigen3`, ROS1 Noetic (`rosbag`, `roscpp`, `console_bridge`), plus generated message headers from `cat_liwo` and `livox_ros_driver2` (`CATKIN_WS=<ws> bash sim_pipeline/sensor_sim/build_sensor_sim.sh`).
- **Python Scripts**: `numpy`, `scipy`, `pyyaml`.
- **Procedural Mesh Export (`build_powerline_scene.py`)**: Blender 4.5+ (note: if rebuilding without Blender, any script producing the 6 semantic ASCII/binary `.ply` meshes `mesh_{structures,wire_main,wires_parallel,terrain,foliage,robot_body}.ply` plugs directly into `generate_bag_cpp.cpp`).

---

## 5. Known Design Boundaries (Useful Context for Redesign)

1. **Open-loop kinematics**: Current `catenary_and_trajectory.py` prescribes an analytical `C²` trajectory with superimposed dynamics (pendulum roll sway, elastic wire bounce, damper jolt) rather than closed-loop rigid-body physics.
2. **Semantic mesh separation**: `generate_bag_cpp.cpp` relies on 6 semantic `.ply` meshes so it can apply distinct max range, reflectivity, porous foliage pass-through (32% needle gap + exponential scatter), and self-occlusion per surface class.
3. **Zero external 3D asset requirement for raytracing**: The C++ LiDAR raytracer only needs the procedural `.ply` meshes (it does not depend on external `.blend` PBR foliage textures).
