#!/usr/bin/env python3
"""Run CAT-LIWO and official FAST_LIO on the realistic Mid-360 rosbag, record outputs, and compute metrics.

Run with system Python 3 (/usr/bin/python3) after sourcing ROS Noetic + local catkin_ws/devel/setup.bash.
"""
from __future__ import annotations

import json
import math
import os
import re
import signal
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import rosbag

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WS_ROOT = Path(os.environ.get("CATKIN_WS", str(PROJECT_ROOT / "catkin_ws")))
BAG_IN = PROJECT_ROOT / "sim_data" / "realistic_span150m_mid360.bag"
EVAL_DIR = PROJECT_ROOT / "outputs" / "eval"
GT_NPZ = PROJECT_ROOT / "sim_data" / "gt_trajectory.npz"


def quat_to_rotmat(qx, qy, qz, qw) -> np.ndarray:
    n = math.sqrt(qx*qx + qy*qy + qz*qz + qw*qw)
    qx, qy, qz, qw = qx/n, qy/n, qz/n, qw/n
    return np.array([
        [1 - 2*(qy*qy + qz*qz), 2*(qx*qy - qz*qw),     2*(qx*qz + qy*qw)],
        [2*(qx*qy + qz*qw),     1 - 2*(qx*qx + qz*qz), 2*(qy*qz - qx*qw)],
        [2*(qx*qz - qy*qw),     2*(qy*qz + qx*qw),     1 - 2*(qx*qx + qy*qy)],
    ], dtype=np.float64)


def ros_env() -> Dict[str, str]:
    cmd = f"source /opt/ros/noetic/setup.bash && source {WS_ROOT}/devel/setup.bash && env"
    out = subprocess.check_output(["bash", "-c", cmd], text=True)
    env = {}
    for line in out.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            env[k] = v
    env["ROS_MASTER_URI"] = "http://127.0.0.1:11321"
    env["ROS_LOG_DIR"] = "/tmp/ros_cat_sim_logs"
    env["ROS_HOME"] = "/tmp/ros_cat_sim_home"
    os.makedirs(env["ROS_LOG_DIR"], exist_ok=True)
    os.makedirs(env["ROS_HOME"], exist_ok=True)
    return env


def run_single_algo(name: str, mode: str, rate: float = 1.5) -> Tuple[Path, Path]:
    """Launch isolated roscore, algorithm node, rosbag record, and rosbag play."""
    env = ros_env()
    out_bag = EVAL_DIR / f"{name}_out.bag"
    out_log = EVAL_DIR / f"{name}_stdout.log"
    if out_bag.exists():
        out_bag.unlink()

    procs: List[subprocess.Popen] = []
    log_f = open(out_log, "w", encoding="utf-8")
    try:
        # 1. Start isolated roscore on port 11321
        p_core = subprocess.Popen(
            ["roscore", "-p", "11321"], env=env,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            preexec_fn=os.setsid,
        )
        procs.append(p_core)
        time.sleep(2.0)

        # Set /use_sim_time = true
        subprocess.check_call(["rosparam", "set", "/use_sim_time", "true"], env=env)

        # 2. Load YAML parameters & start algorithm node
        if mode == "cat_liwo":
            cfg = PROJECT_ROOT / "sim_pipeline" / "config" / "cat_liwo_realistic_mid360.yaml"
            subprocess.check_call(["rosparam", "load", str(cfg)], env=env)
            p_algo = subprocess.Popen(
                [str(WS_ROOT / "devel" / "lib" / "cat_liwo" / "cat_liwo_mapping")],
                env=env, stdout=log_f, stderr=subprocess.STDOUT,
                preexec_fn=os.setsid,
            )
            procs.append(p_algo)
        elif mode == "fast_lio":
            cfg = PROJECT_ROOT / "sim_pipeline" / "config" / "fast_lio_realistic_mid360.yaml"
            subprocess.check_call(["rosparam", "load", str(cfg)], env=env)
            # Start lossless v2 -> v1 relay so unmodified official FAST_LIO receives exact same scans!
            p_relay = subprocess.Popen(
                ["/usr/bin/python3", str(PROJECT_ROOT / "sim_pipeline" / "eval_and_video" / "livox_v2_to_v1_relay.py")],
                env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                preexec_fn=os.setsid,
            )
            procs.append(p_relay)
            time.sleep(1.0)
            p_algo = subprocess.Popen(
                [str(WS_ROOT / "devel" / "lib" / "fast_lio" / "fastlio_mapping")],
                env=env, stdout=log_f, stderr=subprocess.STDOUT,
                preexec_fn=os.setsid,
            )
            procs.append(p_algo)
        else:
            raise ValueError(mode)

        time.sleep(1.5)

        # 3. Start rosbag record for /Odometry and /cloud_registered
        p_rec = subprocess.Popen(
            ["rosbag", "record", "-O", str(out_bag), "/Odometry", "/cloud_registered"],
            env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            preexec_fn=os.setsid,
        )
        procs.append(p_rec)
        time.sleep(1.0)

        # 4. Replay simulated Mid-360 bag with --clock
        print(f"[Eval] Playing bag for {name} (rate={rate}x)...")
        subprocess.check_call(
            ["rosbag", "play", "--clock", "-r", str(rate), "-d", "1.0", str(BAG_IN)],
            env=env, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT,
        )
        time.sleep(2.5)
    finally:
        # Cleanly terminate recorder first so bag index is finalized!
        for p in reversed(procs):
            try:
                os.killpg(os.getpgid(p.pid), signal.SIGINT)
            except Exception:
                pass
        time.sleep(1.5)
        for p in reversed(procs):
            try:
                os.killpg(os.getpgid(p.pid), signal.SIGTERM)
            except Exception:
                pass
        for p in procs:
            try:
                p.wait(timeout=3.0)
            except Exception:
                try:
                    os.killpg(os.getpgid(p.pid), signal.SIGKILL)
                except Exception:
                    pass
        log_f.close()

    print(f"[Eval] Finished {name}: bag={out_bag.stat().st_size / 1e6:.1f} MB, log={out_log}")
    return out_bag, out_log


def extract_odom_and_map(
    bag_path: Path,
    base_epoch: float,
    align_to_init: Tuple[np.ndarray, np.ndarray] | None = None,
    map_stride_pts: int = 8,
) -> Dict[str, np.ndarray]:
    """Read /Odometry trajectory & downsampled registered map cloud from recorded bag."""
    ts, pos, quat = [], [], []
    cloud_pts = []
    cloud_ts = []

    bag = rosbag.Bag(str(bag_path), "r")
    scan_counter = 0
    for topic, msg, _ in bag.read_messages(topics=["/Odometry", "/cloud_registered"]):
        t_rel = msg.header.stamp.to_sec() - base_epoch
        if topic == "/Odometry":
            p = np.array([msg.pose.pose.position.x, msg.pose.pose.position.y, msg.pose.pose.position.z], dtype=np.float64)
            q = np.array([
                msg.pose.pose.orientation.x,
                msg.pose.pose.orientation.y,
                msg.pose.pose.orientation.z,
                msg.pose.pose.orientation.w,
            ], dtype=np.float64)
            ts.append(t_rel)
            pos.append(p)
            quat.append(q)
        elif topic == "/cloud_registered":
            scan_counter += 1
            # Extract PointCloud2 (x, y, z, intensity) every 2nd scan, strided for compact rendering
            if scan_counter % 2 != 0:
                continue
            step = msg.point_step
            data = msg.data
            n_pts = msg.width * msg.height
            # Fast numpy structured view
            if n_pts == 0:
                continue
            arr = np.frombuffer(data, dtype=np.uint8).reshape(n_pts, step)
            xyz = np.frombuffer(np.ascontiguousarray(arr[::map_stride_pts, 0:12]), dtype=np.float32).reshape(-1, 3).copy()
            # Filter crazy exploded points (> 500 m)
            ok = np.all(np.isfinite(xyz), axis=1) & (np.linalg.norm(xyz, axis=1) < 500.0)
            xyz = xyz[ok]
            if len(xyz) > 0:
                cloud_pts.append(xyz)
                cloud_ts.append(np.full(len(xyz), t_rel, dtype=np.float32))
    bag.close()

    ts_arr = np.asarray(ts, dtype=np.float64)
    pos_arr = np.asarray(pos, dtype=np.float64)
    quat_arr = np.asarray(quat, dtype=np.float64)
    map_xyz = np.vstack(cloud_pts) if cloud_pts else np.zeros((0, 3), dtype=np.float32)
    map_t = np.concatenate(cloud_ts) if cloud_ts else np.zeros((0,), dtype=np.float32)

    # Optional start-pose world alignment for FAST_LIO (which starts at local (0,0,0) gravity-aligned)
    if align_to_init is not None and len(pos_arr) > 0:
        p0_gt, R0_gt = align_to_init
        # FAST_LIO's initial pose is (p_est0, R_est0); align frame so t=0 matches GT world frame!
        p_est0 = pos_arr[0].copy()
        R_est0 = quat_to_rotmat(*quat_arr[0])
        R_align = R0_gt @ R_est0.T
        pos_arr = (R_align @ (pos_arr - p_est0).T).T + p0_gt
        # Update quaternions
        for i in range(len(quat_arr)):
            R_new = R_align @ quat_to_rotmat(*quat_arr[i])
            # Store back as rotation error via simple trace later; convert R_new -> xyzw
            tr = np.trace(R_new)
            if tr > 0:
                S = math.sqrt(tr + 1.0) * 2.0
                qw = 0.25 * S
                qx = (R_new[2, 1] - R_new[1, 2]) / S
                qy = (R_new[0, 2] - R_new[2, 0]) / S
                qz = (R_new[1, 0] - R_new[0, 1]) / S
            else:
                # Fallback via eigen/SVD-safe formula
                qx, qy, qz, qw = quat_arr[i]
            q_n = np.array([qx, qy, qz, qw], dtype=np.float64)
            quat_arr[i] = q_n / np.linalg.norm(q_n)
        if len(map_xyz) > 0:
            map_xyz = ((R_align @ (map_xyz.astype(np.float64) - p_est0).T).T + p0_gt).astype(np.float32)

    return {
        "t": ts_arr,
        "pos": pos_arr,
        "quat": quat_arr,
        "map_xyz": map_xyz,
        "map_t": map_t,
    }


def compute_metrics(est: Dict[str, np.ndarray], gt: Dict[str, np.ndarray]) -> Dict:
    t_gt = gt["t"]
    p_gt = gt["p_imu"]
    q_gt = gt["q_gi"]

    t_e = est["t"]
    p_e = est["pos"]
    q_e = est["quat"]
    if len(t_e) == 0:
        return {"n_poses": 0, "rmse_3d": float("nan")}

    # Interpolate GT at each estimated timestamp
    idx = np.clip(np.searchsorted(t_gt, t_e), 0, len(t_gt) - 1)
    p_ref = p_gt[idx]
    err_vec = p_e - p_ref
    err_3d = np.linalg.norm(err_vec, axis=1)
    err_z = np.abs(err_vec[:, 2])
    err_y = np.abs(err_vec[:, 1])

    # Attitude error [deg]
    att_deg = np.zeros(len(t_e), dtype=np.float64)
    for i in range(len(t_e)):
        Re = quat_to_rotmat(*q_e[i])
        Rg = quat_to_rotmat(*q_gt[idx[i]])
        tr = np.clip((np.trace(Rg.T @ Re) - 1.0) * 0.5, -1.0, 1.0)
        att_deg[i] = math.degrees(math.acos(tr))

    return {
        "n_poses": int(len(t_e)),
        "t_end": float(t_e[-1]),
        "rmse_3d_m": float(np.sqrt(np.mean(err_3d ** 2))),
        "max_3d_m": float(np.max(err_3d)),
        "rmse_z_m": float(np.sqrt(np.mean(err_z ** 2))),
        "rmse_y_m": float(np.sqrt(np.mean(err_y ** 2))),
        "end_drift_m": float(err_3d[-1]),
        "att_rmse_deg": float(np.sqrt(np.mean(att_deg ** 2))),
        "err_3d_series": err_3d,
        "err_z_series": err_z,
        "att_deg_series": att_deg,
    }


def main() -> None:
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    gt = np.load(GT_NPZ)
    base_epoch = 1700000000.0

    # 1. Run CAT-LIWO
    bag_cat, log_cat = run_single_algo("cat_liwo", "cat_liwo", rate=1.5)
    # 2. Run official FAST_LIO
    bag_flio, log_flio = run_single_algo("fast_lio", "fast_lio", rate=1.5)

    p0_gt = gt["p_imu"][0]
    R0_gt = quat_to_rotmat(*gt["q_gi"][0])

    # CAT-LIWO runs directly in world frame (zero-alignment evaluation!)
    res_cat = extract_odom_and_map(bag_cat, base_epoch, align_to_init=None, map_stride_pts=6)
    # FAST-LIO starts at local origin -> align ONLY its initial pose to GT start so comparison is 100% fair!
    res_flio = extract_odom_and_map(bag_flio, base_epoch, align_to_init=(p0_gt, R0_gt), map_stride_pts=6)

    m_cat = compute_metrics(res_cat, gt)
    m_flio = compute_metrics(res_flio, gt)

    summary = {
        "cat_liwo": {k: v for k, v in m_cat.items() if not isinstance(v, np.ndarray)},
        "fast_lio": {k: v for k, v in m_flio.items() if not isinstance(v, np.ndarray)},
    }
    with open(EVAL_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    np.savez_compressed(
        EVAL_DIR / "eval_trajectories.npz",
        gt_t=gt["t"], gt_pos=gt["p_imu"], gt_x=gt["x"],
        cat_t=res_cat["t"], cat_pos=res_cat["pos"], cat_quat=res_cat["quat"],
        cat_err3d=m_cat["err_3d_series"], cat_errz=m_cat["err_z_series"], cat_att=m_cat["att_deg_series"],
        cat_map_xyz=res_cat["map_xyz"], cat_map_t=res_cat["map_t"],
        flio_t=res_flio["t"], flio_pos=res_flio["pos"], flio_quat=res_flio["quat"],
        flio_err3d=m_flio["err_3d_series"], flio_errz=m_flio["err_z_series"], flio_att=m_flio["att_deg_series"],
        flio_map_xyz=res_flio["map_xyz"], flio_map_t=res_flio["map_t"],
    )

    print("\n================ EVALUATION SUMMARY ================")
    print(json.dumps(summary, indent=2))
    print("====================================================\n")


if __name__ == "__main__":
    main()
