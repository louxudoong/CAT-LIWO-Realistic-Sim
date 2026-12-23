#!/usr/bin/env python3
"""Compose Demo Video 2 (1920x1080 @ 30fps): CAT-LIWO vs Official FAST-LIO Live Mapping & Comparison.

Uses real ROS1 /Odometry and /cloud_registered outputs from outputs/eval/eval_trajectories.npz.
Streams directly to ffmpeg (zero temporary PNGs on disk!).

Run with: python3
"""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]

BG_DARK = (16, 19, 25)
PANEL_BG = (24, 28, 37)
PANEL_BORDER = (58, 66, 82)
GRID_COL = (42, 48, 60)
TEXT_MAIN = (240, 244, 250)
TEXT_MUTED = (160, 170, 188)
COL_CAT = (250, 215, 55)      # vivid cyan-blue (CAT-LIWO Ours)
COL_FLIO = (80, 85, 250)      # vivid red (FAST-LIO Baseline)
COL_GT = (115, 235, 120)      # crisp emerald green (Ground Truth)
COL_AMBER = (60, 190, 255)


def draw_panel(img: np.ndarray, x: int, y: int, w: int, h: int, title: str, badge: str = "", badge_col=COL_CAT) -> None:
    cv2.rectangle(img, (x, y), (x + w, y + h), PANEL_BG, -1)
    cv2.rectangle(img, (x, y), (x + w, y + h), PANEL_BORDER, 1)
    cv2.rectangle(img, (x + 1, y + 1), (x + w - 1, y + 34), (32, 37, 48), -1)
    cv2.line(img, (x, y + 34), (x + w, y + 34), PANEL_BORDER, 1)
    cv2.putText(img, title, (x + 14, y + 23), cv2.FONT_HERSHEY_SIMPLEX, 0.60, TEXT_MAIN, 1, cv2.LINE_AA)
    if badge:
        (tw, _), _ = cv2.getTextSize(badge, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        cv2.rectangle(img, (x + w - tw - 22, y + 6), (x + w - 8, y + 28), (38, 44, 58), -1)
        cv2.putText(img, badge, (x + w - tw - 15, y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, badge_col, 1, cv2.LINE_AA)


def render_3d_map_panel(
    canvas: np.ndarray,
    px: int, py: int, pw: int, ph: int,
    title: str,
    map_xyz: np.ndarray,
    map_t: np.ndarray,
    est_t: np.ndarray,
    est_pos: np.ndarray,
    gt_t: np.ndarray,
    gt_pos: np.ndarray,
    t_now: float,
    est_col: Tuple[int, int, int],
    err3d_now: float,
    errz_now: float,
    att_now: float,
    is_deg: bool,
    is_ours: bool,
) -> None:
    if is_ours:
        badge = "MID-SPAN: CATENARY+WHEEL ACTIVE" if is_deg else "6-DoF HEALTHY"
        bcol = COL_AMBER if is_deg else COL_GT
    else:
        badge = "DRIFTING / UNANCHORED!" if err3d_now > 0.85 else ("DEGENERACY ZONE" if is_deg else "TRACKING")
        bcol = COL_FLIO if err3d_now > 0.85 else (COL_AMBER if is_deg else COL_GT)

    draw_panel(canvas, px, py, pw, ph, title, badge, bcol)
    vx, vy, vw, vh = px + 4, py + 38, pw - 8, ph - 42
    roi = canvas[vy:vy + vh, vx:vx + vw]
    roi[:] = (12, 15, 21)

    # Current GT & Est position
    gi = min(len(gt_t) - 1, int(np.searchsorted(gt_t, t_now)))
    p_gt_now = gt_pos[gi]
    ei = min(len(est_t) - 1, max(0, int(np.searchsorted(est_t, t_now)) - 1)) if len(est_t) > 0 else 0
    p_est_now = est_pos[ei] if len(est_pos) > 0 else p_gt_now

    # Smooth overview + tracking camera: frames span cleanly and zooms out if FAST-LIO diverges!
    cam_target = np.array([
        0.55 * p_gt_now[0] + 0.45 * 75.0,
        0.0,
        14.0,
    ], dtype=np.float32)
    # If FAST-LIO drifts far, smoothly pull back camera so red trajectory stays visible in frame!
    extra_dist = 0.0
    if not is_ours and len(est_pos) > 0:
        d_now = float(np.linalg.norm(p_est_now - p_gt_now))
        extra_dist = min(95.0, max(0.0, (d_now - 12.0) * 1.15))

    az = np.radians(-78.0 + 14.0 * np.sin(0.045 * t_now))
    el = np.radians(24.0)
    cam_dist = 92.0 + extra_dist
    cam_pos = cam_target + cam_dist * np.array([
        np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)
    ], dtype=np.float32)

    fwd = cam_target - cam_pos
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0], dtype=np.float32))
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)

    f_len = vw * 0.92
    cx, cy = vw * 0.50, vh * 0.54

    def project(P: np.ndarray):
        rel = P - cam_pos[None, :]
        zc = rel @ fwd
        xc = rel @ right
        yc = rel @ up
        ok = zc > 1.0
        u = (cx + f_len * (xc / np.maximum(zc, 1.0))).astype(np.int32)
        v = (cy - f_len * (yc / np.maximum(zc, 1.0))).astype(np.int32)
        ok &= (u >= 0) & (u < vw) & (v >= 0) & (v < vh)
        return u, v, zc, ok

    # Draw subtle reference world grid at z = 0 (x in [0..150], y in [-30..30])
    for xg in range(0, 151, 25):
        seg = np.array([[xg, -30, 0], [xg, 30, 0]], dtype=np.float32)
        u, v, _, ok = project(seg)
        if ok[0] and ok[1]:
            cv2.line(roi, (int(u[0]), int(v[0])), (int(u[1]), int(v[1])), (28, 33, 44), 1, cv2.LINE_AA)
    for yg in (-30, -15, 0, 15, 30):
        seg = np.array([[0, yg, 0], [150, yg, 0]], dtype=np.float32)
        u, v, _, ok = project(seg)
        if ok[0] and ok[1]:
            cv2.line(roi, (int(u[0]), int(v[0])), (int(u[1]), int(v[1])), (28, 33, 44), 1, cv2.LINE_AA)

    # Mark Tower A (x=0) & Tower B (x=150) vertical reference posts
    for tx, tlbl in ((0.0, "Tower A (0m)"), (150.0, "Tower B (150m)")):
        post = np.array([[tx, -3.6, 0.0], [tx, -3.6, 32.0]], dtype=np.float32)
        u, v, _, ok = project(post)
        if ok[0] and ok[1]:
            cv2.line(roi, (int(u[0]), int(v[0])), (int(u[1]), int(v[1])), (80, 92, 115), 1, cv2.LINE_AA)
            cv2.putText(roi, tlbl, (int(u[1]) - 36, max(16, int(v[1]) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, TEXT_MUTED, 1, cv2.LINE_AA)

    # 1) Progressive registered 3D point cloud map up to t_now
    if len(map_t) > 0:
        m_end = int(np.searchsorted(map_t, t_now))
        if m_end > 0:
            pts = map_xyz[:m_end]
            # Keep rendering ultra-crisp & fast (stride if > 45k points)
            stride = max(1, len(pts) // 45000)
            pts_s = pts[::stride]
            u, v, zc, ok = project(pts_s)
            u, v, pts_ok = u[ok], v[ok], pts_s[ok]
            zn = np.clip((pts_ok[:, 2] + 10.0) / 42.0, 0.0, 1.0)
            b_c = np.clip(225 - 155 * zn, 0, 255).astype(np.uint8)
            g_c = np.clip(95 + 150 * np.sin(np.pi * zn), 0, 255).astype(np.uint8)
            r_c = np.clip(45 + 210 * (zn ** 1.3), 0, 255).astype(np.uint8)
            roi[v, u, 0] = b_c
            roi[v, u, 1] = g_c
            roi[v, u, 2] = r_c

    # 2) Full ground-truth catenary reference curve (dashed emerald)
    gt_sub = gt_pos[::30].astype(np.float32)
    ug, vg, _, okg = project(gt_sub)
    for k in range(0, len(ug) - 2, 2):
        if okg[k] and okg[k + 1]:
            cv2.line(roi, (int(ug[k]), int(vg[k])), (int(ug[k + 1]), int(vg[k + 1])), (75, 165, 85), 1, cv2.LINE_AA)

    # 3) GT trajectory traversed so far (solid emerald)
    gt_sofar = gt_pos[:gi + 1:12].astype(np.float32)
    if len(gt_sofar) >= 2:
        ugs, vgs, _, okgs = project(gt_sofar)
        for k in range(len(ugs) - 1):
            if okgs[k] and okgs[k + 1]:
                cv2.line(roi, (int(ugs[k]), int(vgs[k])), (int(ugs[k + 1]), int(vgs[k + 1])), COL_GT, 2, cv2.LINE_AA)

    # 4) Estimated trajectory up to t_now (thick cyan for CAT-LIWO, vivid red for FAST-LIO)
    if len(est_t) > 0 and ei >= 1:
        est_sofar = est_pos[:ei + 1:2].astype(np.float32)
        ue, ve, _, oke = project(est_sofar)
        for k in range(len(ue) - 1):
            if oke[k] and oke[k + 1]:
                cv2.line(roi, (int(ue[k]), int(ve[k])), (int(ue[k + 1]), int(ve[k + 1])), est_col, 3, cv2.LINE_AA)
        # Current pose marker + error tether to GT
        up_pair, vp_pair, _, ok_pair = project(np.stack([p_gt_now, p_est_now]).astype(np.float32))
        if ok_pair[0] and ok_pair[1]:
            cv2.line(roi, (int(up_pair[0]), int(vp_pair[0])), (int(up_pair[1]), int(vp_pair[1])), (120, 120, 255), 1, cv2.LINE_AA)
        if ok_pair[0]:
            cv2.circle(roi, (int(up_pair[0]), int(vp_pair[0])), 5, COL_GT, -1, cv2.LINE_AA)
        if ok_pair[1]:
            cv2.circle(roi, (int(up_pair[1]), int(vp_pair[1])), 6, est_col, -1, cv2.LINE_AA)
            cv2.circle(roi, (int(up_pair[1]), int(vp_pair[1])), 8, (255, 255, 255), 1, cv2.LINE_AA)

    # Live metrics card (bottom-left of 3D viewport)
    cx0, cy0 = 12, vh - 82
    cv2.rectangle(roi, (cx0, cy0), (cx0 + 360, vh - 10), (20, 24, 33), -1)
    cv2.rectangle(roi, (cx0, cy0), (cx0 + 360, vh - 10), est_col, 1)
    cv2.putText(roi, f"3D Pos Err : {err3d_now:6.2f} m", (cx0 + 12, cy0 + 23), cv2.FONT_HERSHEY_SIMPLEX, 0.54, est_col if err3d_now > 2.0 else TEXT_MAIN, 1, cv2.LINE_AA)
    cv2.putText(roi, f"Z Alt Err  : {errz_now:6.2f} m   |   Att: {att_now:4.1f} deg", (cx0 + 12, cy0 + 48), cv2.FONT_HERSHEY_SIMPLEX, 0.45, TEXT_MUTED, 1, cv2.LINE_AA)
    cv2.putText(roi, f"Legend: Green=GT   {'Cyan=CAT-LIWO' if is_ours else 'Red=FAST-LIO'}", (cx0 + 12, cy0 + 66), cv2.FONT_HERSHEY_SIMPLEX, 0.39, TEXT_MUTED, 1, cv2.LINE_AA)


def render_topdown_xy_panel(
    canvas: np.ndarray, px: int, py: int, pw: int, ph: int,
    gt_t, gt_pos, cat_t, cat_pos, flio_t, flio_pos, t_now: float,
) -> None:
    draw_panel(canvas, px, py, pw, ph, "Top-Down Corridor Trajectory (X-Y Lateral & Yaw Drift)", "0 -> 150 m")
    gx, gy, gw, gh = px + 54, py + 44, pw - 70, ph - 74
    cv2.rectangle(canvas, (gx, gy), (gx + gw, gy + gh), (15, 18, 24), -1)

    xmin, xmax = -5.0, 155.0
    ymin, ymax = -1.2, 2.2
    if len(flio_pos) > 0:
        all_y = np.concatenate([flio_pos[:, 1], cat_pos[:, 1]]) if len(cat_pos) > 0 else flio_pos[:, 1]
        ymin = min(-0.6, float(np.min(all_y)) - 0.45)
        ymax = max(0.6, float(np.max(all_y)) + 0.55)

    def to_px(x_arr, y_arr):
        u = np.clip(gx + ((x_arr - xmin) / (xmax - xmin)) * gw, gx, gx + gw).astype(np.int32)
        v = np.clip(gy + ((ymax - y_arr) / (ymax - ymin)) * gh, gy, gy + gh).astype(np.int32)
        return np.stack([u, v], axis=1).reshape(-1, 1, 2)

    # Shaded Open Canyon Degeneracy Zone [35..115 m]
    dx0 = int(gx + ((35.0 - xmin) / (xmax - xmin)) * gw)
    dx1 = int(gx + ((115.0 - xmin) / (xmax - xmin)) * gw)
    cv2.rectangle(canvas, (dx0, gy), (dx1, gy + gh), (34, 32, 26), -1)
    cv2.putText(canvas, "Open Canyon Degeneracy Zone (35-115 m)", (dx0 + 10, gy + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.41, COL_AMBER, 1, cv2.LINE_AA)

    for k in range(5):
        yv = ymax - (k / 4.0) * (ymax - ymin)
        yp = int(gy + (k / 4.0) * gh)
        cv2.line(canvas, (gx, yp), (gx + gw, yp), GRID_COL, 1)
        cv2.putText(canvas, f"{yv:+4.1f}m", (px + 4, yp + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.37, TEXT_MUTED, 1, cv2.LINE_AA)

    gt_p = to_px(gt_pos[::25, 0], gt_pos[::25, 1])
    cv2.polylines(canvas, [gt_p], False, (70, 150, 75), 1, cv2.LINE_AA)

    gi = min(len(gt_t) - 1, int(np.searchsorted(gt_t, t_now)))
    ci = min(len(cat_t), int(np.searchsorted(cat_t, t_now)))
    fi = min(len(flio_t), int(np.searchsorted(flio_t, t_now)))
    if gi >= 2:
        cv2.polylines(canvas, [to_px(gt_pos[:gi:8, 0], gt_pos[:gi:8, 1])], False, COL_GT, 2, cv2.LINE_AA)
    if fi >= 2:
        pts_f = to_px(flio_pos[:fi, 0], flio_pos[:fi, 1])
        cv2.polylines(canvas, [pts_f], False, COL_FLIO, 2, cv2.LINE_AA)
        cv2.circle(canvas, (int(pts_f[-1, 0, 0]), int(pts_f[-1, 0, 1])), 4, COL_FLIO, -1, cv2.LINE_AA)
    if ci >= 2:
        pts_c = to_px(cat_pos[:ci, 0], cat_pos[:ci, 1])
        cv2.polylines(canvas, [pts_c], False, COL_CAT, 2, cv2.LINE_AA)
        cv2.circle(canvas, (int(pts_c[-1, 0, 0]), int(pts_c[-1, 0, 1])), 4, COL_CAT, -1, cv2.LINE_AA)

    cv2.rectangle(canvas, (gx, gy), (gx + gw, gy + gh), (52, 60, 74), 1)
    ly = gy + gh + 20
    cat_y_rmse = float(np.sqrt(np.mean(cat_pos[:, 1] ** 2))) if len(cat_pos) > 0 else 0.0
    flio_y_end = float(flio_pos[-1, 1]) if len(flio_pos) > 0 else 0.0
    cv2.putText(
        canvas,
        f"Green: GT  |  Cyan: CAT-LIWO (Y RMSE {cat_y_rmse:.2f}m)  |  Red: FAST-LIO (Y drift {flio_y_end:+.2f}m)",
        (gx + 4, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.39, TEXT_MAIN, 1, cv2.LINE_AA,
    )


def render_error_curve_panel(
    canvas: np.ndarray, px: int, py: int, pw: int, ph: int,
    title: str, unit: str,
    cat_t, cat_y, flio_t, flio_y, t_now: float, t_total: float,
    lidar_t=None, lidar_pts=None,
) -> None:
    draw_panel(canvas, px, py, pw, ph, title, unit)
    gx, gy, gw, gh = px + 54, py + 44, pw - 68, ph - 74
    cv2.rectangle(canvas, (gx, gy), (gx + gw, gy + gh), (15, 18, 24), -1)

    ymax = max(2.0, float(np.percentile(flio_y, 98)) * 1.15 if len(flio_y) > 0 else 10.0)
    ymax = min(ymax, 120.0)

    for k in range(5):
        yv = ymax * (1.0 - k / 4.0)
        yp = int(gy + (k / 4.0) * gh)
        cv2.line(canvas, (gx, yp), (gx + gw, yp), GRID_COL, 1)
        cv2.putText(canvas, f"{yv:5.1f}", (px + 4, yp + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.37, TEXT_MUTED, 1, cv2.LINE_AA)

    # Optional faint background LiDAR structure+foliage point density silhouette!
    if lidar_t is not None and lidar_pts is not None:
        li = min(len(lidar_t), int(np.searchsorted(lidar_t, t_now)))
        if li >= 2:
            lp_max = max(1.0, float(np.max(lidar_pts)))
            xs = (gx + (lidar_t[:li] / t_total) * gw).astype(np.int32)
            ys = (gy + gh - (lidar_pts[:li] / lp_max) * (gh * 0.85)).astype(np.int32)
            poly = np.vstack([
                np.array([[gx, gy + gh]], dtype=np.int32),
                np.stack([xs, ys], axis=1),
                np.array([[int(xs[-1]), gy + gh]], dtype=np.int32),
            ])
            overlay = canvas.copy()
            cv2.fillPoly(overlay, [poly], (48, 56, 72))
            canvas[gy:gy + gh, gx:gx + gw] = cv2.addWeighted(
                overlay[gy:gy + gh, gx:gx + gw], 0.45, canvas[gy:gy + gh, gx:gx + gw], 0.55, 0
            )

    def draw_line(ts, ys, col):
        idx = min(len(ts), int(np.searchsorted(ts, t_now)))
        if idx < 2:
            return
        u = np.clip(gx + (ts[:idx] / t_total) * gw, gx, gx + gw).astype(np.int32)
        v = np.clip(gy + ((ymax - np.clip(ys[:idx], 0, ymax)) / ymax) * gh, gy, gy + gh).astype(np.int32)
        pts = np.stack([u, v], axis=1).reshape(-1, 1, 2)
        cv2.polylines(canvas, [pts], False, col, 2, cv2.LINE_AA)
        cv2.circle(canvas, (int(u[-1]), int(v[-1])), 4, col, -1, cv2.LINE_AA)

    draw_line(flio_t, flio_y, COL_FLIO)
    draw_line(cat_t, cat_y, COL_CAT)

    cv2.rectangle(canvas, (gx, gy), (gx + gw, gy + gh), (52, 60, 74), 1)
    ly = gy + gh + 20
    extra = "   |   Shaded: 3D LiDAR Pts" if lidar_t is not None else ""
    cv2.putText(canvas, f"Cyan: CAT-LIWO   |   Red: FAST-LIO{extra}", (gx + 4, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.40, TEXT_MAIN, 1, cv2.LINE_AA)


def main() -> None:
    tl = np.load(PROJECT_ROOT / "sim_data" / "video_timeline.npz", allow_pickle=True)
    sim_times = tl["sim_time"]
    speeds = tl["speed"]
    labels = tl["label"]
    fps = int(tl["fps"][0])
    n_frames = len(sim_times)

    ev = np.load(PROJECT_ROOT / "outputs" / "eval" / "eval_trajectories.npz")
    with open(PROJECT_ROOT / "outputs" / "eval" / "metrics.json") as f:
        metrics = json.load(f)
    lid_s = np.loadtxt(PROJECT_ROOT / "sim_data" / "telemetry_lidar_stats.csv", delimiter=",", skiprows=1)
    lid_t = lid_s[:, 1]
    lid_env_pts = lid_s[:, 4] + lid_s[:, 6]  # structure + foliage (drops to ~0 in valley!)

    gt_t, gt_pos = ev["gt_t"], ev["gt_pos"]
    cat_t, cat_pos, cat_err3d, cat_errz, cat_att = ev["cat_t"], ev["cat_pos"], ev["cat_err3d"], ev["cat_errz"], ev["cat_att"]
    cat_map_xyz, cat_map_t = ev["cat_map_xyz"], ev["cat_map_t"]
    flio_t, flio_pos, flio_err3d, flio_errz, flio_att = ev["flio_t"], ev["flio_pos"], ev["flio_err3d"], ev["flio_errz"], ev["flio_att"]
    flio_map_xyz, flio_map_t = ev["flio_map_xyz"], ev["flio_map_t"]
    t_total = float(gt_t[-1])

    out_mp4 = PROJECT_ROOT / "outputs" / "demo_02_catliwo_vs_fastlio.mp4"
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

    t0_w = time.time()
    canvas = np.zeros((H, W, 3), dtype=np.uint8)

    for f_idx in range(n_frames):
        ts = float(sim_times[f_idx])
        spd = float(speeds[f_idx])
        phase = str(labels[f_idx])
        canvas[:] = BG_DARK

        # Top global title bar (44 px)
        cv2.rectangle(canvas, (0, 0), (W, 44), (22, 26, 35), -1)
        cv2.line(canvas, (0, 44), (W, 44), PANEL_BORDER, 1)
        cv2.putText(canvas, f"CAT-LIWO vs Official FAST-LIO  |  150m Video-Matched Mid-360 Powerline Sim  |  {phase}",
                    (16, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.60, TEXT_MAIN, 1, cv2.LINE_AA)
        hdr_r = f"t = {ts:5.1f}s / {t_total:.0f}s  |  {spd:.1f}x"
        (tw, _), _ = cv2.getTextSize(hdr_r, cv2.FONT_HERSHEY_SIMPLEX, 0.54, 1)
        cv2.putText(canvas, hdr_r, (W - tw - 16, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.54, COL_CAT, 1, cv2.LINE_AA)

        # Current metrics lookup
        li = min(len(lid_t) - 1, max(0, int(np.searchsorted(lid_t, ts)) - 1))
        is_deg = float(lid_env_pts[li]) < 60.0

        ci = min(len(cat_t) - 1, max(0, int(np.searchsorted(cat_t, ts)) - 1)) if len(cat_t) > 0 else 0
        fi = min(len(flio_t) - 1, max(0, int(np.searchsorted(flio_t, ts)) - 1)) if len(flio_t) > 0 else 0
        c_e3 = float(cat_err3d[ci]) if len(cat_err3d) > 0 else 0.0
        c_ez = float(cat_errz[ci]) if len(cat_errz) > 0 else 0.0
        c_at = float(cat_att[ci]) if len(cat_att) > 0 else 0.0
        f_e3 = float(flio_err3d[fi]) if len(flio_err3d) > 0 else 0.0
        f_ez = float(flio_errz[fi]) if len(flio_errz) > 0 else 0.0
        f_at = float(flio_att[fi]) if len(flio_att) > 0 else 0.0

        # Side-by-side 3D Mapping panels (top row: y=50..698 -> h=648)
        render_3d_map_panel(
            canvas, 8, 50, 948, 648,
            f"CAT-LIWO (Ours)  |  3D RMSE: {metrics['cat_liwo']['rmse_3d_m']:.2f} m",
            cat_map_xyz, cat_map_t, cat_t, cat_pos, gt_t, gt_pos, ts,
            COL_CAT, c_e3, c_ez, c_at, is_deg, is_ours=True,
        )
        render_3d_map_panel(
            canvas, 964, 50, 948, 648,
            f"FAST-LIO (Official)  |  3D RMSE: {metrics['fast_lio']['rmse_3d_m']:.2f} m",
            flio_map_xyz, flio_map_t, flio_t, flio_pos, gt_t, gt_pos, ts,
            COL_FLIO, f_e3, f_ez, f_at, is_deg, is_ours=False,
        )

        # Bottom quantitative plots (y=704..1074 -> h=370)
        render_topdown_xy_panel(canvas, 8, 704, 740, 370, gt_t, gt_pos, cat_t, cat_pos, flio_t, flio_pos, ts)
        render_error_curve_panel(
            canvas, 756, 704, 574, 370,
            "3D Position Error vs 3D LiDAR Collapse", "meters",
            cat_t, cat_err3d, flio_t, flio_err3d, ts, t_total,
            lidar_t=lid_t, lidar_pts=lid_env_pts,
        )
        render_error_curve_panel(
            canvas, 1338, 704, 574, 370,
            "Attitude / Heading Error vs Time", "deg",
            cat_t, cat_att, flio_t, flio_att, ts, t_total,
        )

        proc.stdin.write(canvas.tobytes())

    proc.stdin.close()
    proc.wait()
    print(f"[Video2] Rendered {out_mp4} ({n_frames} frames) in {time.time() - t0_w:.1f} s")


if __name__ == "__main__":
    main()
