"""Simulation engine: point cloud and range image -> attacked point cloud.

Attack model  M = F_gate o F_err o F_den o F_pat  applied inside the attack
range (azimuth) and on the attack frames; the inverse projection is done here.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

LABEL_UNCHANGED, LABEL_REMOVED, LABEL_NOISE = 0, 1, 2


@dataclass
class SimParams:
    P_m: float                 # line spacing
    a_m_per_ms: float          # line drift
    b0_m: float
    r_hi_m: float              # upper distance of noise points
    r_min_m: float             # lower distance of a rewritten ray
    pulse_range_m: float       # span in which a rewritten ray lands before gating
    success_rate: float        # R
    theta_c_deg: float         # attack direction
    Theta_a_deg: float         # attack width
    frame_start: int | None
    frame_end: int | None
    seed: int
    sigma_m: float


@dataclass
class SimResult:
    xyz: np.ndarray            # (M, 3) output points
    label: np.ndarray          # (M,) 0 unchanged, 2 noise
    src: np.ndarray            # (M,) index of the input point, -1 for noise points
    label_image: np.ndarray    # (H, W) 0 unchanged, 1 removed, 2 noise
    r_out: np.ndarray          # (H, W) range image after the attack


def density(delta_deg, theta_e, theta_p):
    """Rewrite probability p(|theta - theta_c|): 1 up to theta_p, cosine roll-off to 0 at theta_e."""
    p = np.zeros_like(delta_deg, dtype=np.float64)
    p[delta_deg <= theta_p] = 1.0
    mid = (delta_deg > theta_p) & (delta_deg < theta_e)
    if theta_e > theta_p:
        p[mid] = 0.5 * (1.0 + np.cos(np.pi * (delta_deg[mid] - theta_p) / (theta_e - theta_p)))
    return p


def in_attack_frames(index, params: SimParams):
    lo = 0 if params.frame_start is None else params.frame_start
    return index >= lo and (params.frame_end is None or index <= params.frame_end)


def simulate(frame, ri, sensor, params: SimParams, t_rel_s: float) -> SimResult:
    H, W = sensor.H, sensor.W
    res = sensor.azimuth_resolution_deg
    az_fire = (np.arange(W) + 0.5) * res                                   # firing azimuth of a column
    az_dir = (az_fire[None, :] + sensor.row_azoff[:, None]) % 360.0        # direction of a pixel
    label = np.zeros((H, W), np.uint8)
    r_out = ri.r.copy()

    if in_attack_frames(frame.index, params) and params.Theta_a_deg > 0:
        rng = np.random.default_rng([int(params.seed), int(frame.index)])  # same frame -> same result
        theta_e = params.Theta_a_deg / 2.0
        theta_p = max(0.0, (2.0 * params.success_rate - 1.0) * theta_e)
        delta = np.abs((az_dir - params.theta_c_deg + 180.0) % 360.0 - 180.0)
        hit = rng.random((H, W)) < density(delta, theta_e, theta_p)       # F_den

        # F_pat: d = (a t + b0) mod P + n P, with t the firing time of the column
        period_ms = sensor.frame_period_s * 1000.0
        t_ms = t_rel_s * 1000.0 + az_fire / 360.0 * period_ms
        base = np.mod(params.a_m_per_ms * t_ms + params.b0_m, params.P_m)
        n_lines = np.maximum(np.floor((params.pulse_range_m - base) / params.P_m).astype(np.int64) + 1, 1)
        n = np.floor(rng.random((H, W)) * n_lines[None, :])
        d = base[None, :] + n * params.P_m
        d = d + rng.normal(0.0, params.sigma_m, (H, W))                    # F_err
        ok = (d >= params.r_min_m) & (d <= params.r_hi_m)                  # F_gate

        label[hit & ok] = LABEL_NOISE
        label[hit & ~ok & ri.m] = LABEL_REMOVED
        r_out = np.where(label == LABEL_NOISE, d, np.where(hit & ~ok, 0.0, ri.r)).astype(np.float32)

    keep = ri.m & (label == LABEL_UNCHANGED)
    src_keep = ri.src[keep]
    rows, cols = np.nonzero(label == LABEL_NOISE)
    az = np.radians(az_dir[rows, cols])
    el = np.radians(sensor.row_elev[rows])
    rn = r_out[rows, cols].astype(np.float64)
    noise = np.column_stack([rn * np.cos(el) * np.sin(az), rn * np.cos(el) * np.cos(az), rn * np.sin(el)])
    xyz = np.vstack([frame.xyz[src_keep], noise]) if len(noise) else frame.xyz[src_keep]
    lab = np.concatenate([np.zeros(len(src_keep), np.uint8), np.full(len(noise), LABEL_NOISE, np.uint8)])
    src = np.concatenate([src_keep.astype(np.int32), np.full(len(noise), -1, np.int32)])
    return SimResult(xyz, lab, src, label, r_out)
