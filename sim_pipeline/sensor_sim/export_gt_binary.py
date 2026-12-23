#!/usr/bin/env python3
"""Export GT trajectory (200 Hz) + sensor config to compact binary/txt for C++ Mid-360 raytracer."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    cfg_path = PROJECT_ROOT / "sim_pipeline" / "config" / "sim_config.yaml"
    gt_path = PROJECT_ROOT / "sim_data" / "gt_trajectory.npz"
    out_bin = PROJECT_ROOT / "sim_data" / "gt_traj_for_cpp.bin"
    out_meta = PROJECT_ROOT / "sim_data" / "sim_params_for_cpp.txt"

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    gt = np.load(gt_path)

    # Pack each 200 Hz sample as 17 float64 values:
    # [t, x, s, p_imu(3), q_gi_xyzw(4), acc_true(3), omega_true(3), v_fwd_true]
    N = len(gt["t"])
    mat = np.empty((N, 17), dtype=np.float64)
    mat[:, 0] = gt["t"]
    mat[:, 1] = gt["x"]
    mat[:, 2] = gt["s"]
    mat[:, 3:6] = gt["p_imu"]
    mat[:, 6:10] = gt["q_gi"]
    mat[:, 10:13] = gt["acc_true_body"]
    mat[:, 13:16] = gt["omega_true_body"]
    mat[:, 16] = gt["v_fwd_true"]

    with open(out_bin, "wb") as f:
        np.array([N], dtype=np.int64).tofile(f)
        mat.tofile(f)

    # Compute catenary vertex & write simple key-value params text file for C++
    l_cfg = cfg["lidar"]
    i_cfg = cfg["imu"]
    w_cfg = cfg["wheel"]
    c_cfg = cfg["catenary"]
    r_cfg = cfg["robot"]
    vx, vy, vz = gt["catenary_vertex"]

    lines = [
        f"seed {int(cfg['project']['seed'])}",
        f"wheel_base {float(r_cfg['wheel_base'])}",
        f"catenary_a {float(c_cfg['catenary_a'])}",
        f"catenary_x0 {float(vx)}",
        f"catenary_y0 {float(vy)}",
        f"catenary_z0 {float(vz)}",
        f"wire_radius {float(c_cfg['wire_radius'])}",
        f"span_x_min {float(c_cfg['tower_a'][0]) + 2.15}",
        f"span_x_max {float(c_cfg['tower_b'][0]) - 2.15}",
        f"lidar_rate_hz {float(l_cfg['rate_hz'])}",
        f"points_per_scan {int(l_cfg['points_per_scan'])}",
        f"fov_min_deg {float(l_cfg['fov_vert_min_deg'])}",
        f"fov_max_deg {float(l_cfg['fov_vert_max_deg'])}",
        f"min_range {float(l_cfg['min_range'])}",
        f"max_range_structure {float(l_cfg['max_range_structure'])}",
        f"max_range_foliage {float(l_cfg['max_range_foliage'])}",
        f"max_range_wire {float(l_cfg['max_range_wire'])}",
        f"range_noise_std {float(l_cfg['range_noise_std'])}",
        f"range_noise_dist_coeff {float(l_cfg['range_noise_dist_coeff'])}",
        f"angle_noise_deg {float(l_cfg['angle_noise_deg'])}",
        f"foliage_pass_through_prob {float(l_cfg['foliage_pass_through_prob'])}",
        f"foliage_penetration_mean_m {float(l_cfg['foliage_penetration_mean_m'])}",
        f"veil_edge_prob {float(l_cfg['veil_edge_prob'])}",
        f"stray_noise_prob {float(l_cfg['stray_noise_prob'])}",
        f"ext_tx {float(l_cfg['extrinsic_T'][0])}",
        f"ext_ty {float(l_cfg['extrinsic_T'][1])}",
        f"ext_tz {float(l_cfg['extrinsic_T'][2])}",
        f"ext_roll_deg {float(l_cfg.get('extrinsic_roll_deg', 0.0))}",
        f"ext_pitch_deg {float(l_cfg['extrinsic_pitch_deg'])}",
        f"acc_noise_std {float(i_cfg['acc_noise_std'])}",
        f"gyr_noise_std {float(i_cfg['gyr_noise_std'])}",
        f"acc_bias_x {float(i_cfg['acc_bias_init'][0])}",
        f"acc_bias_y {float(i_cfg['acc_bias_init'][1])}",
        f"acc_bias_z {float(i_cfg['acc_bias_init'][2])}",
        f"gyr_bias_x {float(i_cfg['gyr_bias_init'][0])}",
        f"gyr_bias_y {float(i_cfg['gyr_bias_init'][1])}",
        f"gyr_bias_z {float(i_cfg['gyr_bias_init'][2])}",
        f"acc_bias_rw {float(i_cfg['acc_bias_rw'])}",
        f"gyr_bias_rw {float(i_cfg['gyr_bias_rw'])}",
        f"acc_scale_x {float(i_cfg['acc_scale_err'][0])}",
        f"acc_scale_y {float(i_cfg['acc_scale_err'][1])}",
        f"acc_scale_z {float(i_cfg['acc_scale_err'][2])}",
        f"gyr_scale_x {float(i_cfg['gyr_scale_err'][0])}",
        f"gyr_scale_y {float(i_cfg['gyr_scale_err'][1])}",
        f"gyr_scale_z {float(i_cfg['gyr_scale_err'][2])}",
        f"cross_axis_deg {float(i_cfg['cross_axis_deg'])}",
        f"thermal_acc_x {float(i_cfg['thermal_acc_drift'][0])}",
        f"thermal_acc_y {float(i_cfg['thermal_acc_drift'][1])}",
        f"thermal_acc_z {float(i_cfg['thermal_acc_drift'][2])}",
        f"thermal_gyr_x {float(i_cfg['thermal_gyr_drift'][0])}",
        f"thermal_gyr_y {float(i_cfg['thermal_gyr_drift'][1])}",
        f"thermal_gyr_z {float(i_cfg['thermal_gyr_drift'][2])}",
        f"thermal_tau_sec {float(i_cfg['thermal_tau_sec'])}",
        f"acc_adc_lsb {float(i_cfg['acc_adc_lsb'])}",
        f"gyr_adc_lsb {float(i_cfg['gyr_adc_lsb'])}",
        f"vib_freq_hz {float(i_cfg['vib_freq_hz'])}",
        f"vib_acc_amp {float(i_cfg['vib_acc_amp'])}",
        f"vib_gyr_amp {float(i_cfg['vib_gyr_amp'])}",
        f"damper_shock_acc {float(i_cfg['damper_shock_acc'])}",
        f"damper_shock_gyr {float(i_cfg['damper_shock_gyr'])}",
        f"imu_stamp_jitter_ms {float(i_cfg['stamp_jitter_ms'])}",
        f"wheel_cpr {int(w_cfg['encoder_cpr'])}",
        f"pulley_radius {float(w_cfg['pulley_radius'])}",
        f"wheel_scale {float(w_cfg['true_scale_factor'])}",
        f"wheel_scale_front {float(w_cfg['front_scale_factor'])}",
        f"wheel_scale_rear {float(w_cfg['rear_scale_factor'])}",
        f"wheel_eccentricity_amp {float(w_cfg['eccentricity_amp'])}",
        f"wheel_strand_ripple_amp {float(w_cfg['strand_ripple_amp'])}",
        f"wheel_noise_min {float(w_cfg['speed_noise_min'])}",
        f"wheel_noise_rel {float(w_cfg['speed_noise_rel'])}",
        f"wheel_stamp_jitter_ms {float(w_cfg['stamp_jitter_ms'])}",
    ]
    out_meta.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Exported {N} GT samples -> {out_bin} and params -> {out_meta}")


if __name__ == "__main__":
    main()
