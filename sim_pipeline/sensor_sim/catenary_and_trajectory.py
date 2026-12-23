#!/usr/bin/env python3
"""Exact catenary geometry, terrain heightfield, and hybrid robot trajectory model.

Shared single-source-of-truth geometry & kinematics used by:
  - Blender 4.5 procedural 3D scene & animation generator
  - High-fidelity Livox Mid-360 + IMU + WheelEnc ROS1 bag synthesizer
  - CAT-LIWO / FAST-LIO ground-truth evaluation
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np


@dataclass
class CatenarySpan:
    """Exact unequal-height 3D catenary in vertical plane y = y_anchor."""

    tower_a: np.ndarray  # [xA, yA, zA]
    tower_b: np.ndarray  # [xB, yB, zB]
    a: float             # catenary constant a = H/w [m]

    def __post_init__(self) -> None:
        self.tower_a = np.asarray(self.tower_a, dtype=np.float64)
        self.tower_b = np.asarray(self.tower_b, dtype=np.float64)
        self.L = float(self.tower_b[0] - self.tower_a[0])
        self.dh = float(self.tower_b[2] - self.tower_a[2])
        self.y0 = float(self.tower_a[1])
        self.kappa0 = 1.0 / self.a
        # Closed-form vertex offset xi = x0 - xA
        denom = 2.0 * self.a * math.sinh(self.L / (2.0 * self.a))
        xi = 0.5 * self.L - self.a * math.asinh(self.dh / denom)
        self.x0 = float(self.tower_a[0] + xi)
        self.z0 = float(self.tower_a[2] - self.a * (math.cosh((self.tower_a[0] - self.x0) / self.a) - 1.0))
        self.s_a = self.arc_from_x(self.tower_a[0])
        self.s_b = self.arc_from_x(self.tower_b[0])

    def arc_from_x(self, x: float | np.ndarray) -> float | np.ndarray:
        return self.a * np.sinh((x - self.x0) / self.a)

    def x_from_arc(self, s: float | np.ndarray) -> float | np.ndarray:
        return self.x0 + self.a * np.arcsinh(s / self.a)

    def point_from_arc(self, s: float | np.ndarray) -> np.ndarray:
        u = s / self.a
        rho = np.sqrt(1.0 + u * u)
        x = self.x0 + self.a * np.arcsinh(u)
        z = self.z0 + (s * s) / (self.a * (rho + 1.0))
        if np.ndim(s) == 0:
            return np.array([float(x), self.y0, float(z)], dtype=np.float64)
        y = np.full_like(x, self.y0, dtype=np.float64)
        return np.stack([x, y, z], axis=-1)

    def point_from_x(self, x: float | np.ndarray) -> np.ndarray:
        return self.point_from_arc(self.arc_from_x(x))

    def frenet_from_arc(self, s: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return right-handed (t, b, n) so R = [t, b, n] has det = +1, +X=t, +Y=b, +Z=n."""
        u = s / self.a
        rho = math.sqrt(1.0 + u * u)
        t = np.array([1.0 / rho, 0.0, u / rho], dtype=np.float64)
        b = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        n = np.array([-u / rho, 0.0, 1.0 / rho], dtype=np.float64)
        return t, b, n


def terrain_height(x: np.ndarray | float, y: np.ndarray | float, cfg: Dict) -> np.ndarray | float:
    """Realistic multi-zone terrain matching the field test videos:
    - Near Tower A (x ~ 0): suburban road shelf (y in [-16, -24]) + shrubby hillside (video 17e0)
    - Mid-span (x ~ 50..108): deep open mountain valley (~ -42 m -> genuine LiDAR degeneracy)
    - Near Tower B & C (x >= 130): rising pine-forested mountain ridge (video 741c)
    """
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    scalar = (xa.ndim == 0 and ya.ndim == 0)
    xa = np.atleast_1d(xa)
    ya = np.atleast_1d(ya)

    # Smooth ridge-valley-ridge longitudinal profile
    # Tower A (x=0, y=-3.6) -> z ~ 1.5 m; Tower B (x=150, y=-3.6) -> z ~ 3.5 m
    # Valley center around x=76 -> z ~ -42 m (so >55 m below mid-span wire at z~15.8 m)
    z_base = 1.5 + 2.0 * (1.0 / (1.0 + np.exp(-(xa - 75.0) / 30.0)))

    # Deep open mountain canyon/gorge across mid-span [32..118 m] -> authentic ~50 s aerial LiDAR collapse!
    valley_w = 46.0
    valley_dip = -62.0 * np.exp(-(np.abs(xa - 75.0) / valley_w) ** 4.0)

    # Rising ridge beyond Tower B toward Tower C (x=270 -> z ~ 9.0 m)
    ridge_rise = 5.8 * (1.0 / (1.0 + np.exp(-(xa - 210.0) / 32.0)))

    # Lateral hillside slope on +Y side near Tower A (shrubby mound seen behind drone in 17e0!)
    mound_a = 12.5 * np.exp(-((xa - 12.0) / 26.0) ** 2) * (1.0 / (1.0 + np.exp(-(ya - 18.0) / 7.5)))

    # Lateral ridge undulations on Tower B side (mountain pine ridge in 741c)
    ridge_b = 7.5 * np.exp(-((xa - 165.0) / 45.0) ** 2) * np.sin(0.035 * ya + 0.4) * (1.0 - np.exp(-(ya / 25.0) ** 2))

    # Multi-scale natural organic terrain roughness (damped at tower pads & road)
    rough = (
        1.6 * np.sin(0.045 * xa + 0.03 * ya) * np.cos(0.038 * ya - 0.02 * xa)
        + 0.7 * np.sin(0.11 * xa - 0.09 * ya)
        + 0.3 * np.cos(0.23 * xa + 0.19 * ya)
    )

    # Distant perimeter mountain ranges (far outside LiDAR corridor) so sky horizon never clips!
    dist_y = np.maximum(0.0, np.abs(ya) - 95.0)
    dist_x_hi = np.maximum(0.0, xa - 290.0)
    dist_x_lo = np.maximum(0.0, -145.0 - xa)
    far_mountains = (
        0.18 * dist_y * (1.0 + 0.45 * np.sin(0.022 * xa + 0.018 * ya))
        + 0.14 * dist_x_hi * (1.0 + 0.35 * np.cos(0.025 * ya))
        + 0.10 * dist_x_lo * (1.0 + 0.30 * np.sin(0.028 * ya))
    )

    z = z_base + valley_dip + ridge_rise + mound_a + ridge_b + rough + far_mountains

    # Flatten tower foundation pads cleanly so steel legs sit flush on terrain
    t_cfg = cfg["towers"]
    ty = float(t_cfg["centerline_y"])
    pads = [
        (float(t_cfg["tower_a_x"]), ty, float(t_cfg["tower_a_base_z"]), 9.0),
        (float(t_cfg["tower_b_x"]), ty, float(t_cfg["tower_b_base_z"]), 9.0),
        (float(t_cfg["tower_c_x"]), ty, float(t_cfg["tower_c_base_z"]), 9.0),
        (float(t_cfg["tower_prev_x"]), ty, float(t_cfg["tower_prev_base_z"]), 9.0),
    ]
    for px, py, pz, r in pads:
        d2 = (xa - px) ** 2 + (ya - py) ** 2
        w = np.exp(-((d2 / (r * r)) ** 2))
        z = (1.0 - w) * z + w * pz

    # Flatten suburban highway corridor running obliquely near Tower A (y ~ -22 m, x < 42 m, like 17e0)
    road_y = -22.0 + 0.12 * xa
    road_mask_x = 1.0 / (1.0 + np.exp((xa - 36.0) / 5.0))
    road_mask_y = np.exp(-(((ya - road_y) / 7.0) ** 4))
    w_road = road_mask_x * road_mask_y
    z = (1.0 - w_road) * z + w_road * (-2.5)

    if scalar:
        return float(z[0])
    return z


def rot_x(ang: float) -> np.ndarray:
    c, s = math.cos(ang), math.sin(ang)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def rot_y(ang: float) -> np.ndarray:
    c, s = math.cos(ang), math.sin(ang)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def rot_z(ang: float) -> np.ndarray:
    c, s = math.cos(ang), math.sin(ang)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def rotmat_to_quat_xyzw(R: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to unit quaternion [qx, qy, qz, qw]."""
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0.0:
        S = math.sqrt(tr + 1.0) * 2.0
        qw = 0.25 * S
        qx = (R[2, 1] - R[1, 2]) / S
        qy = (R[0, 2] - R[2, 0]) / S
        qz = (R[1, 0] - R[0, 1]) / S
    elif (R[0, 0] > R[1, 1]) and (R[0, 0] > R[2, 2]):
        S = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        qw = (R[2, 1] - R[1, 2]) / S
        qx = 0.25 * S
        qy = (R[0, 1] + R[1, 0]) / S
        qz = (R[0, 2] + R[2, 0]) / S
    elif R[1, 1] > R[2, 2]:
        S = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        qw = (R[0, 2] - R[2, 0]) / S
        qx = (R[0, 1] + R[1, 0]) / S
        qy = 0.25 * S
        qz = (R[1, 2] + R[2, 1]) / S
    else:
        S = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        qw = (R[1, 0] - R[0, 1]) / S
        qx = (R[0, 2] + R[2, 0]) / S
        qy = (R[1, 2] + R[2, 1]) / S
        qz = 0.25 * S
    q = np.array([qx, qy, qz, qw], dtype=np.float64)
    return q / np.linalg.norm(q)


def generate_trajectory(cfg: Dict, dt: float = 0.005) -> Dict[str, np.ndarray]:
    """Generate physically consistent 200 Hz (dt=0.005 s) ground-truth trajectory.

    Includes:
      - 5 s static initialization hold near Tower A
      - Smooth speed profile slowing over Stockbridge vibration dampers
      - Low-CG pendulum roll sway + elastic wire vertical bounce & pitch oscillation
      - Damper-crossing bump (pitch jolt + vertical lift)
      - Exact contact kinematics so IMU velocity + lever-arm cross product matches wire speed
    """
    c_cfg = cfg["catenary"]
    t_cfg = cfg["trajectory"]
    r_cfg = cfg["robot"]

    span = CatenarySpan(
        tower_a=np.array(c_cfg["tower_a"], dtype=np.float64),
        tower_b=np.array(c_cfg["tower_b"], dtype=np.float64),
        a=float(c_cfg["catenary_a"]),
    )

    s_start = float(span.arc_from_x(float(t_cfg["x_start"])))
    s_end = float(span.arc_from_x(float(t_cfg["x_end"])))
    t_init = float(t_cfg["static_init_sec"])
    t_end_hold = float(t_cfg["static_end_sec"])
    v_cruise = float(t_cfg["cruise_speed"])
    v_damper = float(t_cfg["damper_speed"])
    dampers = [float(dx) for dx in c_cfg["damper_x_positions"]]

    # Integrate smooth arc-length profile s(t) with gentle ramp up/down and damper slowdowns
    times = [0.0]
    s_vals = [s_start]
    v_vals = [0.0]

    t = 0.0
    s = s_start
    # Phase 1: static init
    n_init = int(round(t_init / dt))
    for _ in range(n_init):
        t += dt
        times.append(t)
        s_vals.append(s_start)
        v_vals.append(0.0)

    # Phase 2: smooth crawl from s_start to s_end
    v_curr = 0.0
    max_accel = 0.65  # m/s^2 smooth acceleration
    while s < s_end - 1e-4:
        x_now = float(span.x_from_arc(s))
        rem = s_end - s
        # Desired speed: cruise, reduced near dampers, smooth braking near s_end
        v_des = v_cruise
        for dx in dampers:
            dip = math.exp(-((x_now - dx) / 2.2) ** 2)
            v_des -= (v_cruise - v_damper) * dip
        # Smooth approach braking
        v_brake = math.sqrt(max(0.0, 2.0 * 0.45 * rem))
        v_des = min(v_des, v_brake)
        if rem < 0.05:
            v_des = max(v_des, 0.08)

        # Smooth first-order rate limit
        dv = np.clip(v_des - v_curr, -max_accel * dt, max_accel * dt)
        v_curr = max(0.0, v_curr + dv)
        s_next = min(s_end, s + v_curr * dt)
        v_eff = (s_next - s) / dt
        s = s_next
        t += dt
        times.append(t)
        s_vals.append(s)
        v_vals.append(v_eff)
        if t > 300.0:
            break

    # Phase 3: final static hold near Tower B
    n_end = int(round(t_end_hold / dt))
    for _ in range(n_end):
        t += dt
        times.append(t)
        s_vals.append(s_end)
        v_vals.append(0.0)

    times_arr = np.asarray(times, dtype=np.float64)
    s_arr = np.asarray(s_vals, dtype=np.float64)
    v_arc_arr = np.asarray(v_vals, dtype=np.float64)
    N = len(times_arr)

    # Smooth s_arr with C2 quintic start/end ramps so a(t) and jerk have ZERO boundary spikes!
    from scipy.ndimage import gaussian_filter1d
    s_smooth = s_arr.copy()
    s_smooth[n_init - 20:] = gaussian_filter1d(s_arr[n_init - 20:], sigma=30.0, mode="nearest")
    s_smooth[:n_init] = s_start
    # Quintic C2 blend across [n_init .. n_init + 120] (0.6 s)
    n_b0 = 120
    u0 = np.linspace(0.0, 1.0, n_b0)
    b0 = 10 * u0**3 - 15 * u0**4 + 6 * u0**5
    s_smooth[n_init:n_init + n_b0] = (1.0 - b0) * s_start + b0 * s_smooth[n_init:n_init + n_b0]
    # Quintic C2 smooth settle into final static hold [N - n_end - 120 .. N - n_end]
    s_final_val = float(s_smooth[-n_end - 1])
    n_b1 = 120
    u1 = np.linspace(0.0, 1.0, n_b1)
    b1 = 10 * u1**3 - 15 * u1**4 + 6 * u1**5
    idx_e0 = N - n_end - n_b1
    s_smooth[idx_e0:N - n_end] = (1.0 - b1) * s_smooth[idx_e0:N - n_end] + b1 * s_final_val
    s_smooth[-n_end:] = s_final_val
    s_arr = s_smooth
    v_arc_arr = np.gradient(s_arr, dt)
    v_arc_arr[:n_init] = 0.0
    v_arc_arr[-n_end:] = 0.0

    x_arr = span.x_from_arc(s_arr)
    lever_imu = np.asarray(r_cfg["contact_lever_imu"], dtype=np.float64)

    roll_amp = math.radians(float(t_cfg["roll_amp_deg"]))
    roll_f = float(t_cfg["roll_freq_hz"])
    pitch_amp = math.radians(float(t_cfg["pitch_osc_amp_deg"]))
    pitch_f = float(t_cfg["pitch_osc_freq_hz"])
    bounce_amp = float(t_cfg["wire_bounce_amp_m"])
    bounce_f = float(t_cfg["wire_bounce_freq_hz"])
    damper_pitch = math.radians(float(t_cfg["damper_bump_pitch_deg"]))
    damper_z = float(t_cfg["damper_bump_z_m"])

    p_contact = np.zeros((N, 3), dtype=np.float64)
    p_imu = np.zeros((N, 3), dtype=np.float64)
    R_gi = np.zeros((N, 3, 3), dtype=np.float64)
    q_gi = np.zeros((N, 4), dtype=np.float64)
    roll_arr = np.zeros(N, dtype=np.float64)
    pitch_off_arr = np.zeros(N, dtype=np.float64)
    damper_phase = np.zeros(N, dtype=np.float64)  # >0 when crossing damper (animates swing arms!)

    for i in range(N):
        ti = times_arr[i]
        si = s_arr[i]
        xi = x_arr[i]

        # Span envelope: near towers wire is stiff (~0.15x), mid-span flexible (1.0x)
        u_span = np.clip((xi - span.tower_a[0]) / span.L, 0.0, 1.0)
        span_flex = 0.15 + 0.85 * math.sin(math.pi * u_span) ** 1.2
        # C2 quintic motion envelope: strictly 0 during static init/end, zero derivative discontinuity!
        u_st = np.clip((ti - t_init) / 1.5, 0.0, 1.0)
        env_st = 10.0 * u_st**3 - 15.0 * u_st**4 + 6.0 * u_st**5
        t_stop = times_arr[-n_end]
        u_en = np.clip((t_stop - ti) / 1.5, 0.0, 1.0)
        env_en = 10.0 * u_en**3 - 15.0 * u_en**4 + 6.0 * u_en**5
        active_env = env_st * env_en
        move_env = active_env * np.clip(v_arc_arr[i] / 0.5, 0.0, 1.0)

        # Low-CG pendulum roll sway & elastic wire oscillation (100% C2 smooth!)
        phi = (
            roll_amp * span_flex * active_env * (0.25 + 0.75 * move_env)
            * (0.72 * math.sin(2.0 * math.pi * roll_f * ti) + 0.28 * math.sin(2.0 * math.pi * 1.31 * roll_f * ti + 0.7))
        )

        d_pitch = (
            pitch_amp * span_flex * move_env
            * (0.75 * math.sin(2.0 * math.pi * pitch_f * ti + 0.3) + 0.25 * math.sin(2.0 * math.pi * 1.9 * ti))
        )
        d_yaw = math.radians(0.35) * span_flex * move_env * math.sin(2.0 * math.pi * 0.42 * ti + 1.1)
        dz_wire = bounce_amp * span_flex * move_env * math.sin(2.0 * math.pi * bounce_f * ti)

        # Stockbridge damper crossing bump (short smooth pulse)
        dz_damp = 0.0
        dp_damp = 0.0
        d_act = 0.0
        for dx in dampers:
            rel = xi - dx
            g = math.exp(-((rel / 0.28) ** 2))
            dz_damp += damper_z * g
            # Front wheel climbs up (pitch nose up = -Y rotation), then rear climbs (pitch nose down)
            dp_damp += damper_pitch * (-rel / 0.28) * math.exp(-((rel / 0.32) ** 2))
            d_act = max(d_act, math.exp(-((rel / 0.45) ** 2)))

        cw = span.point_from_arc(si)
        pc = cw + np.array([0.0, 0.0, dz_wire + dz_damp], dtype=np.float64)
        t_vec, b_vec, n_vec = span.frenet_from_arc(si)
        R_frenet = np.column_stack([t_vec, b_vec, n_vec])
        R = R_frenet @ rot_z(d_yaw) @ rot_y(d_pitch + dp_damp) @ rot_x(phi)
        pi = pc - R @ lever_imu

        p_contact[i] = pc
        p_imu[i] = pi
        R_gi[i] = R
        q_gi[i] = rotmat_to_quat_xyzw(R)
        roll_arr[i] = phi
        pitch_off_arr[i] = d_pitch + dp_damp
        damper_phase[i] = d_act

    # Exact linear velocity & acceleration in world {G}
    v_imu = np.gradient(p_imu, dt, axis=0)
    a_imu = np.gradient(v_imu, dt, axis=0)
    v_imu[:n_init] = 0.0
    a_imu[:n_init] = 0.0
    v_imu[-n_end:] = 0.0
    a_imu[-n_end:] = 0.0

    # Exact body angular velocity omega_I via SO(3) log map: R_k^T R_{k+1} = exp([omega*dt]_x)
    omega_imu = np.zeros((N, 3), dtype=np.float64)
    for i in range(N - 1):
        dR = R_gi[i].T @ R_gi[i + 1]
        tr = np.clip((np.trace(dR) - 1.0) * 0.5, -1.0, 1.0)
        ang = math.acos(tr)
        if ang < 1e-8:
            w = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]]) * (0.5 / dt)
        else:
            factor = ang / (2.0 * math.sin(ang) * dt)
            w = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]]) * factor
        omega_imu[i] = w
    omega_imu[-1] = omega_imu[-2]
    # Center-smooth slightly to remove 1-sample finite difference noise
    omega_imu[n_init:-n_end] = gaussian_filter1d(omega_imu[n_init:-n_end], sigma=1.5, axis=0)

    # True specific force in IMU body frame {I}: f_I = R_GI^T (a_G - g_G), where g_G = [0, 0, -g]
    g_val = float(cfg["imu"]["gravity"])
    g_vec = np.array([0.0, 0.0, -g_val], dtype=np.float64)
    acc_true_body = np.einsum("nji,nj->ni", R_gi, a_imu - g_vec[None, :])

    # True contact forward speed seen by wheel contact point
    v_contact_body = np.einsum("nji,nj->ni", R_gi, v_imu) + np.cross(omega_imu, lever_imu[None, :])
    v_fwd_true = v_contact_body[:, 0]

    return {
        "t": times_arr,
        "s": s_arr,
        "x": x_arr,
        "v_arc": v_arc_arr,
        "v_fwd_true": v_fwd_true,
        "p_contact": p_contact,
        "p_imu": p_imu,
        "v_imu": v_imu,
        "a_imu": a_imu,
        "R_gi": R_gi,
        "q_gi": q_gi,
        "omega_true_body": omega_imu,
        "acc_true_body": acc_true_body,
        "roll": roll_arr,
        "pitch_off": pitch_off_arr,
        "damper_phase": damper_phase,
        "catenary_vertex": np.array([span.x0, span.y0, span.z0], dtype=np.float64),
    }


def load_config(path: str | Path) -> Dict:
    import yaml
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[2]
    cfg_path = project_root / "sim_pipeline" / "config" / "sim_config.yaml"
    out_path = project_root / "sim_data" / "gt_trajectory.npz"
    cfg = load_config(cfg_path)
    traj = generate_trajectory(cfg, dt=0.005)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **traj)
    t = traj["t"]
    print(
        f"Saved GT trajectory to {out_path}: duration={t[-1]:.2f} s, N={len(t)}, "
        f"x=[{traj['x'][0]:.2f}..{traj['x'][-1]:.2f}] m, "
        f"z_imu=[{traj['p_imu'][:,2].min():.2f}..{traj['p_imu'][:,2].max():.2f}] m, "
        f"v_max={traj['v_fwd_true'].max():.2f} m/s"
    )
    print(f"Init IMU pos: {traj['p_imu'][0]}, Init quat xyzw: {traj['q_gi'][0]}")
