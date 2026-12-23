#!/usr/bin/env python3
"""Compose Demo Video 1 (1920x1080 @ 30fps): Video-Matched Blender Scene + Live Multi-Sensor Dashboard.

Streams directly to ffmpeg (zero temporary PNG bloat) using vectorized NumPy + OpenCV:
  - Top-Left  (1200x675): Blender 4.5 realistic scene & hybrid crawler footage + clean telemetry HUD
  - Top-Right ( 700x675): Live Livox Mid-360 3D non-repetitive point cloud (3-frame 0.3s rolling persistence)
                          with robot wireframe, coordinate axes, & real-time struct/wire/foliage breakdown
  - Bottom    (3 panels): Synchronized scrolling waveforms for:
                          1) MEMS IMU Accelerometer (ax, ay, az) [m/s^2]
                          2) MEMS IMU Gyroscope (gx, gy, gz) [rad/s]
                          3) Dual-Wheel Encoders (v_true vs v_front vs v_rear showing +3.5% scale & damper slip!)

Run with: python3
"""
from __future__ import annotations

import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Sleek dark aerospace/robotics UI palette (BGR)
BG_DARK = (18, 20, 26)
PANEL_BG = (25, 29, 38)
PANEL_BORDER = (58, 66, 82)
GRID_COL = (42, 48, 60)
TEXT_MAIN = (238, 242, 248)
TEXT_MUTED = (160, 170, 188)
COL_CYAN = (245, 210, 65)     # bright cyan-aqua
COL_AMBER = (60, 185, 250)    # warm amber/orange
COL_GREEN = (115, 230, 110)   # crisp emerald
COL_RED = (90, 95, 245)       # vivid coral red
COL_BLUE = (245, 165, 70)     # sky blue
COL_PURPLE = (235, 130, 195)  # violet

# Precomputed RViz / Livox Viewer 2 Intensity Turbo BGR LUT (256 x 3)
_TURBO_BGR = cv2.applyColorMap(np.arange(256, dtype=np.uint8).reshape(-1, 1), cv2.COLORMAP_TURBO).reshape(256, 3)


def load_lidar_scans_bin(path: Path) -> Tuple[np.ndarray, List[np.ndarray]]:
    """Load binary body-frame Mid-360 preview scans [x, y, z, refl]."""
    with open(path, "rb") as f:
        n_scans = struct.unpack("<i", f.read(4))[0]
        times = np.empty(n_scans, dtype=np.float64)
        clouds: List[np.ndarray] = []
        for i in range(n_scans):
            t = struct.unpack("<d", f.read(8))[0]
            np_i = struct.unpack("<i", f.read(4))[0]
            times[i] = t
            if np_i > 0:
                arr = np.frombuffer(f.read(np_i * 16), dtype=np.float32).reshape(np_i, 4)
            else:
                arr = np.zeros((0, 4), dtype=np.float32)
            clouds.append(arr)
    return times, clouds


def draw_panel_frame(img: np.ndarray, x: int, y: int, w: int, h: int, title: str, subtitle: str = "") -> None:
    cv2.rectangle(img, (x, y), (x + w, y + h), PANEL_BG, -1)
    cv2.rectangle(img, (x, y), (x + w, y + h), PANEL_BORDER, 1)
    # Header bar
    cv2.rectangle(img, (x + 1, y + 1), (x + w - 1, y + 32), (32, 37, 48), -1)
    cv2.line(img, (x, y + 32), (x + w, y + 32), PANEL_BORDER, 1)
    cv2.putText(img, title, (x + 12, y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.56, TEXT_MAIN, 1, cv2.LINE_AA)
    if subtitle:
        (tw, _), _ = cv2.getTextSize(subtitle, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
        cv2.putText(img, subtitle, (x + w - tw - 12, y + 21), cv2.FONT_HERSHEY_SIMPLEX, 0.46, COL_CYAN, 1, cv2.LINE_AA)


def render_lidar_panel(
    canvas: np.ndarray,
    px: int, py: int, pw: int, ph: int,
    pts_list: List[np.ndarray],
    n_struct: int, n_wire: int, n_fol: int,
    t_sim: float, x_span: float,
) -> None:
    """Fast 3D perspective projection of live Livox Mid-360 non-repetitive scan in body frame {I}."""
    tot = n_struct + n_wire + n_fol
    deg_flag = (n_struct + n_fol) < 60
    sub = f"Pts: {tot:4d} | {'DEGENERACY' if deg_flag else '3D RICH'}"
    draw_panel_frame(canvas, px, py, pw, ph, "Livox Mid-360 (mid360.csv, RViz Intensity)", sub)

    vx, vy, vw, vh = px + 4, py + 36, pw - 8, ph - 40
    roi = canvas[vy:vy + vh, vx:vx + vw]
    roi[:] = (14, 16, 22)

    # Virtual 3/4 rear-left elevated camera looking forward along wire (+X)
    az = np.radians(-148.0 + 6.0 * np.sin(0.18 * t_sim))
    el = np.radians(24.0)
    cam_dist = 24.0
    cam_target = np.array([5.5, 0.0, -1.5], dtype=np.float32)
    cam_pos = cam_target + cam_dist * np.array([
        np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)
    ], dtype=np.float32)

    fwd = (cam_target - cam_pos)
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0], dtype=np.float32))
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)

    f_len = vw * 0.95
    cx, cy = vw * 0.50, vh * 0.52

    def project(P: np.ndarray):
        rel = P - cam_pos[None, :]
        zc = rel @ fwd
        xc = rel @ right
        yc = rel @ up
        ok = zc > 0.5
        u = (cx + f_len * (xc / np.maximum(zc, 0.5))).astype(np.int32)
        v = (cy - f_len * (yc / np.maximum(zc, 0.5))).astype(np.int32)
        ok &= (u >= 0) & (u < vw) & (v >= 0) & (v < vh)
        return u, v, zc, ok

    # Draw subtle reference range rings & ground grid at z = -15 m? Better: body-level range rings at z = -0.18 m
    for r_ring in (5.0, 10.0, 20.0, 35.0):
        angs = np.linspace(0, 2 * np.pi, 72, dtype=np.float32)
        ring_p = np.stack([r_ring * np.cos(angs), r_ring * np.sin(angs), np.full_like(angs, -0.18)], axis=1)
        u, v, _, ok = project(ring_p)
        for k in range(len(angs) - 1):
            if ok[k] and ok[k + 1]:
                cv2.line(roi, (int(u[k]), int(v[k])), (int(u[k + 1]), int(v[k + 1])), (30, 36, 48), 1, cv2.LINE_AA)

    # Concatenate rolling 3-frame Mid-360 scans (0.3 s)
    pts = np.vstack([p for p in pts_list if len(p) > 0]) if any(len(p) > 0 for p in pts_list) else np.zeros((0, 4), dtype=np.float32)
    if len(pts) > 0:
        xyz = pts[:, :3]
        refl = pts[:, 3]
        u, v, zc, ok = project(xyz)
        u, v, xyz_ok, refl_ok, zc_ok = u[ok], v[ok], xyz[ok], refl[ok], zc[ok]
        # Painter's order (far -> near)
        order = np.argsort(-zc_ok)
        u, v, xyz_ok, refl_ok = u[order], v[order], xyz_ok[order], refl_ok[order]

        # Authentic RViz / Livox Viewer 2 Intensity (Reflectivity) Turbo colormap!
        #   0-35:  deep blue/indigo (pine canopy, veil noise)
        #   35-75: cyan/teal/green  (terrain, soil, weathered 28 mm ACSR wire)
        #   75-160+: yellow/orange/red (galvanized steel tower & specular glints)
        idx_c = np.clip((refl_ok * (255.0 / 165.0)).astype(np.int32), 0, 255)
        bgr = _TURBO_BGR[idx_c]
        b_ch = bgr[:, 0]
        g_ch = bgr[:, 1]
        r_ch = bgr[:, 2]

        # Plot crisp 2x2 pixels matching real RViz PointCloud2 style
        roi[v, u, 0] = b_ch
        roi[v, u, 1] = g_ch
        roi[v, u, 2] = r_ch
        v1 = np.minimum(v + 1, vh - 1)
        u1 = np.minimum(u + 1, vw - 1)
        roi[v1, u, 0] = b_ch
        roi[v1, u, 1] = g_ch
        roi[v1, u, 2] = r_ch
        roi[v, u1, 0] = b_ch
        roi[v, u1, 1] = g_ch
        roi[v, u1, 2] = r_ch

    # Draw robot coordinate triad at origin {I}
    axes_pts = np.array([[0, 0, 0], [1.6, 0, 0], [0, 1.6, 0], [0, 0, 1.6]], dtype=np.float32)
    ua, va, _, oka = project(axes_pts)
    if oka[0]:
        o_pt = (int(ua[0]), int(va[0]))
        for idx_a, col_a in [(1, (70, 70, 255)), (2, (80, 240, 80)), (3, (255, 160, 60))]:
            if oka[idx_a]:
                cv2.line(roi, o_pt, (int(ua[idx_a]), int(va[idx_a])), col_a, 2, cv2.LINE_AA)
        cv2.circle(roi, o_pt, 4, (255, 255, 255), -1, cv2.LINE_AA)

    # Compact RViz Reflectivity colorbar in top-right of LiDAR viewport
    cb_w, cb_h = 128, 10
    cb_x, cb_y = vw - cb_w - 16, 22
    cv2.putText(roi, "Reflectivity (0..165+)", (cb_x - 2, cb_y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.36, TEXT_MUTED, 1, cv2.LINE_AA)
    grad = np.linspace(0, 255, cb_w).astype(np.int32)
    roi[cb_y:cb_y + cb_h, cb_x:cb_x + cb_w] = _TURBO_BGR[grad][None, :, :]
    cv2.rectangle(roi, (cb_x, cb_y), (cb_x + cb_w, cb_y + cb_h), (80, 90, 108), 1)

    # Bottom-left live telemetry legend inside LiDAR viewport
    bar_y = vh - 68
    cv2.rectangle(roi, (10, bar_y), (vw - 10, vh - 10), (22, 26, 34), -1)
    cv2.rectangle(roi, (10, bar_y), (vw - 10, vh - 10), (55, 65, 82), 1)
    cv2.putText(roi, f"Structures (Tower/Ins): {n_struct:4d}", (22, bar_y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (130, 225, 250), 1, cv2.LINE_AA)
    cv2.putText(roi, f"28mm Conductor: {n_wire:4d}", (262, bar_y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (150, 245, 195), 1, cv2.LINE_AA)
    cv2.putText(roi, f"Terrain/Pine: {n_fol:4d}", (462, bar_y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (245, 155, 95), 1, cv2.LINE_AA)

    # Mini observability / point-density bar
    frac = min(1.0, (n_struct + n_fol) / 2500.0)
    bx0, by0, bw_bar = 22, bar_y + 38, vw - 44
    cv2.rectangle(roi, (bx0, by0), (bx0 + bw_bar, by0 + 11), (38, 44, 56), -1)
    bar_col = COL_RED if deg_flag else (COL_AMBER if frac < 0.35 else COL_GREEN)
    cv2.rectangle(roi, (bx0, by0), (bx0 + int(bw_bar * max(0.03, frac)), by0 + 11), bar_col, -1)
    status_txt = "WARNING: 3D Structure Lost -> 1D Wire Only!" if deg_flag else f"Span Progress: x = {x_span:5.1f} / 150.0 m"
    cv2.putText(roi, status_txt, (bx0 + 6, by0 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.39, bar_col if deg_flag else TEXT_MUTED, 1, cv2.LINE_AA)


def render_waveform_panel(
    canvas: np.ndarray,
    px: int, py: int, pw: int, ph: int,
    title: str, unit: str,
    t_arr: np.ndarray,
    series: List[Tuple[str, np.ndarray, Tuple[int, int, int], bool]],  # (label, y_arr, bgr, is_dashed)
    t_now: float,
    win_sec: float,
    ymin: float, ymax: float,
    alert_text: str = "",
) -> None:
    draw_panel_frame(canvas, px, py, pw, ph, title, unit)
    gx, gy, gw, gh = px + 54, py + 44, pw - 68, ph - 74
    cv2.rectangle(canvas, (gx, gy), (gx + gw, gy + gh), (16, 19, 25), -1)
    cv2.rectangle(canvas, (gx, gy), (gx + gw, gy + gh), (48, 55, 70), 1)

    # Horizontal grid & Y ticks
    n_yt = 4
    for k in range(n_yt + 1):
        frac = k / n_yt
        yv = ymax - frac * (ymax - ymin)
        yp = int(gy + frac * gh)
        cv2.line(canvas, (gx, yp), (gx + gw, yp), GRID_COL, 1)
        cv2.putText(canvas, f"{yv:5.1f}", (px + 6, yp + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, TEXT_MUTED, 1, cv2.LINE_AA)

    t0 = t_now - win_sec
    i0 = max(0, int(np.searchsorted(t_arr, t0)))
    i1 = min(len(t_arr), int(np.searchsorted(t_arr, t_now)) + 1)

    if i1 - i0 >= 2:
        ts = t_arr[i0:i1]
        xs = (gx + ((ts - t0) / win_sec) * gw).astype(np.int32)
        for _, y_arr, col, is_dashed in series:
            ys_v = np.clip(y_arr[i0:i1], ymin, ymax)
            ys = (gy + ((ymax - ys_v) / (ymax - ymin)) * gh).astype(np.int32)
            pts = np.stack([xs, ys], axis=1).reshape(-1, 1, 2)
            if is_dashed:
                for j in range(0, len(xs) - 2, 4):
                    cv2.line(canvas, (int(xs[j]), int(ys[j])), (int(xs[j + 2]), int(ys[j + 2])), col, 1, cv2.LINE_AA)
            else:
                cv2.polylines(canvas, [pts], False, col, 1, cv2.LINE_AA)
            # Current value dot on right edge
            cv2.circle(canvas, (int(xs[-1]), int(ys[-1])), 3, col, -1, cv2.LINE_AA)

    # Legend row at bottom
    lx = gx + 4
    ly = gy + gh + 19
    for label, _, col, _ in series:
        cv2.line(canvas, (lx, ly - 4), (lx + 16, ly - 4), col, 2, cv2.LINE_AA)
        cv2.putText(canvas, label, (lx + 21, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.42, TEXT_MAIN, 1, cv2.LINE_AA)
        lx += 28 + len(label) * 8

    if alert_text:
        (tw, _), _ = cv2.getTextSize(alert_text, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
        cv2.rectangle(canvas, (gx + gw - tw - 16, gy + 8), (gx + gw - 6, gy + 30), (35, 35, 110), -1)
        cv2.putText(canvas, alert_text, (gx + gw - tw - 11, gy + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (120, 210, 255), 1, cv2.LINE_AA)


def main() -> None:
    tl = np.load(PROJECT_ROOT / "sim_data" / "video_timeline.npz", allow_pickle=True)
    sim_times = tl["sim_time"]
    speeds = tl["speed"]
    labels = tl["label"]
    fps = int(tl["fps"][0])
    n_frames = len(sim_times)

    hero_video = PROJECT_ROOT / "sim_data" / "blender_hero_raw.mp4"
    cap = cv2.VideoCapture(str(hero_video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open Blender rendered clip: {hero_video}")

    lidar_t, lidar_clouds = load_lidar_scans_bin(PROJECT_ROOT / "sim_data" / "lidar_scans_preview.bin")
    imu_d = np.loadtxt(PROJECT_ROOT / "sim_data" / "telemetry_imu.csv", delimiter=",", skiprows=1)
    whl_d = np.loadtxt(PROJECT_ROOT / "sim_data" / "telemetry_wheel.csv", delimiter=",", skiprows=1)
    lid_s = np.loadtxt(PROJECT_ROOT / "sim_data" / "telemetry_lidar_stats.csv", delimiter=",", skiprows=1)

    t_imu, ax, ay, az, gx_v, gy_v, gz_v = imu_d[:, 0], imu_d[:, 1], imu_d[:, 2], imu_d[:, 3], imu_d[:, 4], imu_d[:, 5], imu_d[:, 6]
    t_whl, x_whl, v_true, v_front, v_rear = whl_d[:, 0], whl_d[:, 1], whl_d[:, 2], whl_d[:, 3], whl_d[:, 4]

    out_mp4 = PROJECT_ROOT / "outputs" / "demo_01_scene_and_sensors.mp4"
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    W, H = 1920, 1080
    ff_cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    t_wall0 = time.time()
    canvas = np.zeros((H, W, 3), dtype=np.uint8)

    for f_idx in range(n_frames):
        ok_read, hero_frame = cap.read()
        if not ok_read:
            break
        if hero_frame.shape[1] != 1200 or hero_frame.shape[0] != 676:
            hero_frame = cv2.resize(hero_frame, (1200, 676), interpolation=cv2.INTER_AREA)

        ts = float(sim_times[f_idx])
        spd = float(speeds[f_idx])
        phase_label = str(labels[f_idx])

        canvas[:] = BG_DARK

        # 1. Top-Left: Blender 4.5 Hero Viewport (1200x676, 1:1 pixel exact!)
        canvas[8:684, 8:1208] = hero_frame
        cv2.rectangle(canvas, (8, 8), (1208, 684), PANEL_BORDER, 1)

        # Clean translucent HUD bar over top of Blender viewport (ample separation, zero overlap!)
        overlay = canvas[14:60, 16:1200].copy()
        cv2.rectangle(overlay, (0, 0), (1184, 46), (16, 20, 28), -1)
        canvas[14:60, 16:1200] = cv2.addWeighted(overlay, 0.75, canvas[14:60, 16:1200], 0.25, 0)
        clean_phase = phase_label.split(" (")[0]
        cv2.putText(canvas, f"POWERLINE SIM  |  {clean_phase}", (28, 43), cv2.FONT_HERSHEY_SIMPLEX, 0.54, TEXT_MAIN, 1, cv2.LINE_AA)
        w_idx = min(len(t_whl) - 1, int(np.searchsorted(t_whl, ts)))
        x_now = float(x_whl[w_idx])
        hud_r = f"t = {ts:5.1f} s  |  x = {x_now:5.1f} / 150 m  |  {spd:.1f}x"
        (tw, _), _ = cv2.getTextSize(hud_r, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)
        cv2.putText(canvas, hud_r, (1188 - tw, 43), cv2.FONT_HERSHEY_SIMPLEX, 0.50, COL_CYAN, 1, cv2.LINE_AA)

        # 2. Top-Right: Live Livox Mid-360 3D Point Cloud (700x675)
        sc_idx = min(len(lidar_t) - 1, max(0, int(np.searchsorted(lidar_t, ts)) - 1))
        pts_win = [lidar_clouds[k] for k in range(max(0, sc_idx - 2), sc_idx + 1)]
        st_row = lid_s[min(len(lid_s) - 1, sc_idx)]
        render_lidar_panel(
            canvas, 1214, 8, 698, 675,
            pts_win, int(st_row[4]), int(st_row[5]), int(st_row[6]), ts, x_now,
        )

        # 3. Bottom Strip: 3 Synchronized Real-Time Sensor Oscilloscopes (384 px tall)
        by, bh = 690, 382
        render_waveform_panel(
            canvas, 8, by, 630, bh,
            "Mid-360 6-Axis IMU Accel (200Hz, 16b, Vib & Shock)", "m/s^2",
            t_imu,
            [("ax", ax, COL_RED, False), ("ay", ay, COL_GREEN, False), ("az", az, COL_CYAN, False)],
            ts, win_sec=12.0, ymin=-4.5, ymax=13.5,
        )
        render_waveform_panel(
            canvas, 645, by, 630, bh,
            "Mid-360 6-Axis IMU Gyro (200Hz, 16b, RW & Chatter)", "rad/s",
            t_imu,
            [("gx (roll)", gx_v, COL_RED, False), ("gy (pitch)", gy_v, COL_GREEN, False), ("gz (yaw)", gz_v, COL_CYAN, False)],
            ts, win_sec=12.0, ymin=-0.45, ymax=0.45,
        )
        slip_diff = abs(float(v_front[w_idx]) - float(v_rear[w_idx]))
        slip_alert = "SINGLE-WHEEL SLIP DETECTED!" if slip_diff > 0.12 else ""
        render_waveform_panel(
            canvas, 1282, by, 630, bh,
            "Dual-Wheel Encoders (50Hz, 2048 CPR, +3.5% & Slip)", "m/s",
            t_whl,
            [
                ("v_true", v_true, (165, 175, 190), True),
                ("v_front", v_front, COL_CYAN, False),
                ("v_rear", v_rear, COL_AMBER, False),
            ],
            ts, win_sec=12.0, ymin=-0.1, ymax=2.2,
            alert_text=slip_alert,
        )

        proc.stdin.write(canvas.tobytes())

    cap.release()
    proc.stdin.close()
    proc.wait()
    print(f"[Video1] Rendered {out_mp4} ({n_frames} frames) in {time.time() - t_wall0:.1f} s")


if __name__ == "__main__":
    main()
