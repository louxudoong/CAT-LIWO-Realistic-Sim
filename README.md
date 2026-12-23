# CAT-LIWO 贴近真实场景的架空输电线高保真仿真与展示包

> **给 AI / 大模型阅读提示**：如果你是通过大模型/编程助手来快速了解本目录，请一并读取同级目录下的 [`AGENT_CONTEXT.md`](./AGENT_CONTEXT.md)，其中包含完整的 ROS1 话题协议、坐标系/外参矩阵、传感器物理参数、数据管线依赖与一键复现命令。

---

## 1. 开发背景与定位

本压缩包是一套面向 **CAT-LIWO** 的**贴近真实架空输电巡检场景的高保真 3D 仿真与可视化展示方案**，参考实地手动试飞场景还原了 150 m 跨距的山地输电走廊与飞爬一体巡检样机，并构建了从 **3D 写实场景建模 → 硬件级多传感器离线仿真 → ROS1 `.bag` 生成 → 算法同源对比 → 同步展示视频渲染** 的完整管线。

### 与仓库现有 Gazebo 仿真器的关系（互补而非替代）
* **仓库原有 Gazebo 仿真体系**（`worlds/`、`plugins/CatenarySliderPlugin`、`scripts/run_catenary.py`）：擅长多随机种子、多塔/变形导线的算法基准消融评测；
* **本高保真仿真与展示包**（Blender 4.5 + C++17 OpenMP BVH 光追）：侧重**接近真实野外环境的视觉还原与硬件级传感器保真度**（官方 `mid360.csv` 非重复扫描表、写实针叶松林孔隙穿透、混合边缘飞点、16-bit 6 轴 MEMS IMU 振动/热漂/撞击振铃、2048-CPR 轴距错峰双轮打滑），且离线生成 101 秒完整 `.bag` 仅需 **约 1.3 秒**，适合做更贴近真实硬件特性的压力验证以及高观感的效果展示。

---

## 2. 目录结构总览

```text
cat_liwo_realistic_sim_bundle/
├── README.md                                  # 本说明文档（面向协作者与大模型）
├── AGENT_CONTEXT.md                           # 面向大模型/Coding Agent 的结构化技术规格卡
├── outputs/                                   # ★ 开箱即看：最终展示视频、写实静帧与量化对比
│   ├── demo_01_scene_and_sensors.mp4          # 1080p 展示视频 1：Blender 写实场景动画 + Mid-360/IMU/双轮同步输出
│   ├── demo_02_catliwo_vs_fastlio.mp4         # 1080p 展示视频 2：CAT-LIWO vs 官方原版 FAST-LIO 实时建图与漂移对比
│   ├── stills/                                # 4 张 1920x1080 Cycles OPTIX 写实静帧渲染图
│   │   ├── still_01_tower_a_hero.png          #   A 塔近景（双回路铁塔、玻璃绝缘子串、公路民房与侧坡针叶林）
│   │   ├── still_02_damper_closeup.png        #   飞爬一体样机过防振锤特写（下挂双蓝电池包、倒装 Mid-360）
│   │   ├── still_03_midspan_valley.png        #   深谷跨中全景（8 根平行相线/避雷线与谷底松林）
│   │   └── still_04_tower_b_forest.png        #   B 塔针叶林山脊到达视角
│   └── eval/                                  # 量化评测产物与 RViz 预设
│       ├── comparison_summary.png             #   轨迹/横向漂移/3D 误差 vs 点云坍缩/双轮速度 4 合 1 对比图
│       ├── metrics.json                       #   CAT-LIWO 与 FAST-LIO 定量误差指标
│       ├── eval_trajectories.npz              #   对齐后的真值与双算法轨迹/稀疏地图缓存
│       └── replay_realistic_sim.rviz          #   RViz 交互回放配置文件
├── sim_data/                                  # ★ 开箱即跑：高保真 ROS1 数据包与真值遥测
│   ├── realistic_span150m_mid360.bag          #   39 MB ROS1 数据包（101.3 s，可直接喂给 CAT-LIWO）
│   ├── gt_trajectory.npz                      #   200 Hz 完整真值轨迹（位姿/速度/加速度/角速度/悬链线顶点）
│   ├── telemetry_{imu,wheel,lidar_stats}.csv  #   传感器遥测与逐帧点云统计 CSV
│   ├── still_frames.json                      #   静帧预设相机索引
│   └── video_timeline.npz                     #   浓缩节奏展示时间轴映射
├── sim_assets/                                # ★ 可编辑 Blender 4.5 场景与语义光追网格
│   ├── powerline_scene.blend                  #   44 MB 可编辑 3D 场景工程（相对路径引用贴图，零丢贴图）
│   ├── foliage_cc0/                           #   7 套开源 CC0 Poly Haven 写实松树/灌木/青苔山石及 36 张 PBR 贴图
│   └── mesh_{structures,wire_main,wires_parallel,terrain,foliage,robot_body}.ply  # 语义光追网格
└── sim_pipeline/                              # ★ 全部已去硬编码路径的源码与配置（可直接二次开发）
    ├── config/                                #   sim_config.yaml、官方 mid360.csv、CAT-LIWO/FAST-LIO 配置文件
    ├── blender_scene/                         #   场景程序化生成、静帧/动画渲染脚本与启动脚本
    ├── sensor_sim/                            #   悬链线轨迹生成、C++17 BVH 光追与 .bag 合成器源码及编译脚本
    └── eval_and_video/                        #   双算法评测、Livox v2->v1 中继、RViz 回放与双视频合成脚本
```

---

## 3. 快速上手（3 种使用方式）

### 方式一：直接查看展示效果（零环境依赖）
直接播放或查看 `outputs/` 下的成品即可：
* `outputs/demo_01_scene_and_sensors.mp4`：左上为写实 150 m 爬行与过防振锤动画，右上为 RViz Intensity（Turbo 色表）实时 Mid-360 点云，底部同步展示 IMU 与双轮编码器波形。
* `outputs/demo_02_catliwo_vs_fastlio.mp4`：同一份 `.bag` 下 `CAT-LIWO` 与官方原版 `FAST-LIO` 的实时建图与跨中失锚漂移对比。
* `outputs/stills/*.png` 与 `outputs/eval/comparison_summary.png`：高清静帧与定量曲线汇总图。

### 方式二：直接用现有 `CAT-LIWO` 工作空间运行仿真 `.bag`
无需安装 Blender，只要你本机已有编译好的 `CAT-LIWO`（ROS Noetic + `livox_ros_driver2`）：

```bash
# 1. 进入解压后的本目录
cd cat_liwo_realistic_sim_bundle

# 2. 一键启动 roscore + CAT-LIWO + RViz + rosbag 回放（指定你本机的 catkin_ws 路径）
CATKIN_WS=/path/to/your/catkin_ws bash sim_pipeline/eval_and_video/replay_in_rviz.sh 1.0
```

或者手动分终端运行：
```bash
rosparam set /use_sim_time true
rosparam load sim_pipeline/config/cat_liwo_realistic_mid360.yaml
rosrun cat_liwo cat_liwo_mapping
# 另开终端回放数据包：
rosbag play --clock sim_data/realistic_span150m_mid360.bag
```

> 关键说明：数据包前 `5.0 s` 为静止初始化段（供 IMU 零偏/重力对齐）；雷达采用机头倒装外参（`T_IL = [0.26, 0, 0.02]`，`R_IL = Ry(-12°) * Rx(180°)`）；IMU 输出标准 REP-103 `m/s²`（对应 `imu_rep103: true`）。这些参数已全部写在 `sim_pipeline/config/cat_liwo_realistic_mid360.yaml` 中。

### 方式三：打开 Blender 场景查看/编辑，或修改参数重新生成 `.bag`
* **打开 3D 场景**（建议 Blender 4.5+）：
  ```bash
  blender sim_assets/powerline_scene.blend
  # 或 bash sim_pipeline/blender_scene/launch_blender_scene.sh
  ```
  打开后按 `Z` 切到 `Material Preview` 或 `Rendered`（支持 GPU Cycles OPTIX），按小键盘 `0` 切到跟随镜头、按 `Space` 播放 150 m 爬行与过防振锤动画。
* **修改传感器/轨迹参数并离线重生成 `.bag`（仅需 ~1.3 秒，无需 Blender）**：
  1. 编辑 `sim_pipeline/config/sim_config.yaml`；
  2. 编译一次 C++ 光追器：
     ```bash
     CATKIN_WS=/path/to/your/catkin_ws bash sim_pipeline/sensor_sim/build_sensor_sim.sh
     ```
  3. 依次生成轨迹并合成新 `.bag`：
     ```bash
     python3 sim_pipeline/sensor_sim/catenary_and_trajectory.py
     python3 sim_pipeline/sensor_sim/export_gt_binary.py
     ./sim_pipeline/sensor_sim/generate_bag_cpp
     ```

---

## 4. 场景与硬件级多传感器仿真特性

1. **150 m 山地输电走廊与样机建模**
   * 不等高精确悬链线：`tower_a = [0, 0, 24.5] m`、`tower_b = [150, 0, 26.0] m`、`a = 300.0 m`（28 mm ACSR 导线 + 7 根平行相线与避雷线 + 两处防振锤 `x = 10.5, 139.5 m`）；
   * 分区地形：A 塔侧公路/民房/坡地灌木 → 跨中深谷（形成 `~24.3 s` 的真实三维环境点云盲区，仅剩稀疏 28 mm 导线点）→ B 塔侧密集 CC0 实拍级针叶松林山脊；
   * 飞爬一体样机：按实机布局建模下挂双蓝色镂空电池包、双轮越障摇臂与机头倒装 Mid-360，包含低重心摆动、导线弹性起伏、防振锤爬升冲击与 `C²` 平滑启停。
2. **Livox Mid-360 激光雷达（10 Hz, 200k pts/s）**
   * 直接驱动自官方 `Livox-SDK/livox_laser_simulation` 的 `mid360.csv`（80 万点实测 4 通道非重复扫描角表）；
   * 逐点微秒级帧内运动畸变、真实 3D 机身/电池包自遮挡、28 mm 细导线有限光束发散回波与掠射丢点；
   * 有机多簇树冠孔隙二次穿透（`32%` 穿叶率 + 指数体积散射，区分实体树干/地形与蓬松树冠）；
   * 符合 Datasheet 的 `0.09°/轴` 测角噪声、`~2.05 cm @ 10 m` 测距噪声、0–100 漫反射 / 101–205 镜面高光反射率，以及导线/铁塔掠射边缘的拖尾飞点与真实 `tag` 置信位（`0x00` / `0x01` / `0x04` / `0x28` / `0x2C`）。
3. **6 轴 MEMS IMU（200 Hz, 模拟 Mid-360 内置 ICM-40609-D）**
   * 严格 6 轴 ROS `sensor_msgs/Imu` 规范（`orientation_covariance[0] = -1`，不泄露真值姿态）；
   * 包含出厂残余尺度与交叉轴误差、温升指数漂移 + 随机游走、16-bit ADC 量化、车速耦合多谐波 + AR(1) 宽带振动（同时作用于加计与陀螺仪）、前后轮压过防振锤线夹的 42 Hz 阻尼撞击振铃、亚毫秒级时间戳抖动。
4. **双驱动轮编码器（50 Hz, `cat_liwo/WheelEnc`）**
   * 2048 CPR 零累积漂移整数脉冲累加器（`0.147 mm/tick`）、前轮 `+3.7%` / 后轮 `+3.3%`（均值 `+3.5%`）非对称有效轮径误差、车轮偏心与铝绞线股纹微脉动；
   * 前后轮按 `0.36 m` 真实轴距错峰压过防振锤与跨中滑腻区，真实触发单轮打滑尖峰（`|v_front - v_rear| ≈ 0.21 m/s`）。

---

## 5. 同源数据评测参考结果（`outputs/eval/metrics.json`）

在 `sim_data/realistic_span150m_mid360.bag` 上同源运行 **CAT-LIWO** 与官方原版 **hku-mars/FAST_LIO**（未修改算法源码，仅通过 `livox_v2_to_v1_relay.py` 转发消息格式）的对比结果：

| 指标（世界系零对齐 / FAST-LIO 仅初始位姿对齐） | **CAT-LIWO（Ours）** | **FAST-LIO（官方原版）** | 提升倍数 |
| :--- | :---: | :---: | :---: |
| **3D 位置 RMSE** | **0.244 m** | 1.036 m | **4.25×** |
| **最大 3D 误差** | **0.358 m** | 1.991 m | **5.56×** |
| **横向 Y 轴 RMSE** | **0.071 m** | 0.857 m | **12.1×** |
| **150 m 末端漂移** | **0.322 m** | 1.979 m | **6.14×** |
| **姿态 RMSE** | **0.325°** | 1.212° | **3.73×** |
| **在线轮速尺度估计（均值真值 `1.0350`）** | **1.0356**（`±0.0019`） | — | 误差 **0.06%** |
| **在线悬链线垂度估计（真值 `300.0 m`）** | **297.5–301.5 m** | — | 误差 **< 0.8%** |

---

## 6. 打包裁剪说明（为何不含中间缓存）

为控制压缩包体积并保持便携，本包**已排除**以下无需传输的编译产物和中间缓存（均可通过 `sim_pipeline/` 一键重新生成）：
* 本地 `catkin_ws/`（编译产物与第三方依赖）
* 算法评测录出的中间大 bag（`cat_liwo_out.bag`、`fast_lio_out.bag`）
* 中间视频/点云渲染缓存（`blender_hero_raw.mp4`、`lidar_scans_preview.bin`、`gt_traj_for_cpp.bin`）与本机编译的 C++ 二进制文件。
