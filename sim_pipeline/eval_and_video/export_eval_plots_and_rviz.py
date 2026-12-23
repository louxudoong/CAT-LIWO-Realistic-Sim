#!/usr/bin/env python3
"""Generate publication-grade summary figures (PNG) and interactive RViz config for outputs/eval/."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def generate_summary_figure() -> None:
    ev = np.load(PROJECT_ROOT / "outputs" / "eval" / "eval_trajectories.npz")
    with open(PROJECT_ROOT / "outputs" / "eval" / "metrics.json") as f:
        metrics = json.load(f)
    lid = np.loadtxt(PROJECT_ROOT / "sim_data" / "telemetry_lidar_stats.csv", delimiter=",", skiprows=1)
    whl = np.loadtxt(PROJECT_ROOT / "sim_data" / "telemetry_wheel.csv", delimiter=",", skiprows=1)

    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 2, figsize=(15, 9), dpi=160)
    fig.patch.set_facecolor("#10131a")
    for ax in axes.flat:
        ax.set_facecolor("#171b24")
        ax.grid(True, color="#2a3140", alpha=0.7, linewidth=0.7)

    # 1. X-Z Side Profile
    ax = axes[0, 0]
    ax.axvspan(35, 115, color="#f5a623", alpha=0.10, label="Open Canyon Degeneracy Zone")
    ax.plot(ev["gt_pos"][:, 0], ev["gt_pos"][:, 2], "--", color="#72eb78", lw=2.0, label="Ground Truth")
    ax.plot(ev["flio_pos"][:, 0], ev["flio_pos"][:, 2], "-", color="#f55858", lw=2.0,
            label=f"FAST-LIO Official (3D RMSE={metrics['fast_lio']['rmse_3d_m']:.2f} m)")
    ax.plot(ev["cat_pos"][:, 0], ev["cat_pos"][:, 2], "-", color="#37d7fa", lw=2.2,
            label=f"CAT-LIWO Ours (3D RMSE={metrics['cat_liwo']['rmse_3d_m']:.2f} m)")
    ax.set_title("150 m Span Side Profile (X-Z Catenary)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Span X [m]")
    ax.set_ylabel("Altitude Z [m]")
    ax.legend(loc="best", fontsize=9)

    # 2. X-Y Top-Down View
    ax = axes[0, 1]
    ax.axvspan(35, 115, color="#f5a623", alpha=0.10)
    ax.plot(ev["gt_pos"][:, 0], ev["gt_pos"][:, 1], "--", color="#72eb78", lw=2.0, label="Ground Truth")
    ax.plot(ev["flio_pos"][:, 0], ev["flio_pos"][:, 1], "-", color="#f55858", lw=2.0, label="FAST-LIO Official")
    ax.plot(ev["cat_pos"][:, 0], ev["cat_pos"][:, 1], "-", color="#37d7fa", lw=2.2, label="CAT-LIWO Ours")
    ax.set_title("Top-Down Lateral Drift Comparison (X-Y)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Span X [m]")
    ax.set_ylabel("Lateral Y [m]")
    ax.legend(loc="best", fontsize=9)

    # 3. 3D Position Error vs Time + Environment LiDAR Point Count
    ax = axes[1, 0]
    ax.plot(ev["flio_t"], ev["flio_err3d"], "-", color="#f55858", lw=2.0, label="FAST-LIO 3D Error [m]")
    ax.plot(ev["cat_t"], ev["cat_err3d"], "-", color="#37d7fa", lw=2.2, label="CAT-LIWO 3D Error [m]")
    ax.set_title("3D Position Error vs Mid-Span LiDAR Collapse", fontsize=12, fontweight="bold")
    ax.set_xlabel("Simulation Time [s]")
    ax.set_ylabel("3D Error [m]")
    ax2 = ax.twinx()
    ax2.fill_between(lid[:, 1], 0, lid[:, 4] + lid[:, 6], color="#8fa3bf", alpha=0.22, label="3D Env LiDAR Pts")
    ax2.set_ylabel("3D Env LiDAR Pts / Scan", color="#8fa3bf")
    ax2.tick_params(axis="y", colors="#8fa3bf")
    ax.legend(loc="upper left", fontsize=9)

    # 4. Dual-Wheel Encoders (+3.5% scale + Stockbridge Damper Slip Events)
    ax = axes[1, 1]
    ax.plot(whl[:, 0], whl[:, 2], "--", color="#b0bccc", lw=1.4, label="True Contact Speed")
    ax.plot(whl[:, 0], whl[:, 3], "-", color="#37d7fa", lw=1.2, alpha=0.9, label="Front Wheel (+3.5% scale + slip)")
    ax.plot(whl[:, 0], whl[:, 4], "-", color="#ffae38", lw=1.2, alpha=0.85, label="Rear Wheel (+3.5% scale + slip)")
    ax.set_title("Simulated Dual-Wheel Encoder Speed & Damper Slip Events", fontsize=12, fontweight="bold")
    ax.set_xlabel("Simulation Time [s]")
    ax.set_ylabel("Linear Speed [m/s]")
    ax.legend(loc="lower center", fontsize=9)

    fig.suptitle(
        "CAT-LIWO vs Official FAST-LIO — Video-Matched 150 m Realistic Livox Mid-360 Simulation",
        fontsize=14, fontweight="bold", y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_png = PROJECT_ROOT / "outputs" / "eval" / "comparison_summary.png"
    fig.savefig(out_png, dpi=160)
    plt.close(fig)
    print(f"[Plot] Saved {out_png}")


def write_rviz_preset() -> None:
    rviz_txt = """Panels:
  - Class: rviz/Displays
    Name: Displays
  - Class: rviz/Views
    Name: Views
Visualization Manager:
  Class: ""
  Displays:
    - Alpha: 0.35
      Cell Size: 10
      Class: rviz/Grid
      Color: 120; 130; 150
      Enabled: true
      Name: Grid
      Plane Cell Count: 40
    - Alpha: 1
      Buffer Length: 1
      Class: rviz/Path
      Color: 55; 215; 250
      Enabled: true
      Line Style: Lines
      Line Width: 0.15
      Name: EstimatedPath
      Topic: /path
    - Alpha: 1
      AxisColor: false
      Channel Name: intensity
      Class: rviz/PointCloud2
      Color Transformer: AxisColor
      Decay Time: 300
      Enabled: true
      Name: RegisteredMap
      Size (Pixels): 2
      Style: Points
      Topic: /cloud_registered
    - Class: rviz/Odometry
      Enabled: true
      Keep: 200
      Name: GroundTruthOdom
      Shape:
        Alpha: 0.9
        Color: 90; 235; 105
        Shaft Length: 0.8
        Value: Arrow
      Topic: /gt/odom
  Enabled: true
  Global Options:
    Background Color: 18; 22; 30
    Fixed Frame: camera_init
    Frame Rate: 30
  Views:
    Current:
      Class: rviz/Orbit
      Distance: 120
      Focal Point:
        X: 75
        Y: 0
        Z: 15
      Pitch: 0.45
      Yaw: -1.35
"""
    out_rviz = PROJECT_ROOT / "outputs" / "eval" / "replay_realistic_sim.rviz"
    out_rviz.write_text(rviz_txt, encoding="utf-8")
    print(f"[RViz] Saved {out_rviz}")


if __name__ == "__main__":
    generate_summary_figure()
    write_rviz_preset()
