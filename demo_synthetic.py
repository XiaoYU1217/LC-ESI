#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Self-contained synthetic demonstration of LC-ESI.

Mirrors the three-fleet acquisition geometry and blending-fold regime of the
manuscript (Section 3.1) on a compact 2D land model containing gently dipping
hyperbolic reflections and low-frequency surface waves:
  - Fixed spread with co-located 10 m source/receiver grid (dx = 10 m, dt = 2 ms)
  - Three independently firing fleets advancing in alternating opposite directions
  - Base firing interval = 1.25 * T_rec + uniform random dither in [0, 0.5 * T_rec],
    matching the 5 s / 4 s and 2 s / 4 s ratios of the Marmousi2 benchmark
    (mean overlapping shots ~ 2.6-2.7)

Compares:
  - Blended input
  - Classical ES (3 passes, constant threshold K = 0.7, unrelaxed)
  - LC-ESI (Gated prediction ablation, no decoupling, 4 passes, mu = 0.5)
  - LC-ESI (No relaxation ablation, decoupled, 4 passes, mu = 1.0)
  - LC-ESI (Full, decoupled, 4 passes, mu = 0.5)

Usage:
    python demo_synthetic.py
"""

import time
import numpy as np
from lc_esi import LCESIConfig, blend_shots, deblend_lc_esi, evaluate_deblending


def _ricker(t: np.ndarray, f0: float) -> np.ndarray:
    a = (np.pi * f0 * t) ** 2
    return (1.0 - 2.0 * a) * np.exp(-a)


def generate_synthetic_survey(
    n_shots: int = 90,
    n_rec: int = 90,
    ns: int = 500,
    dt: float = 0.002,
    dx: float = 10.0,
    seed: int = 0,
):
    """Generate a compact 3-fleet 2D land survey matching the paper's fold & dip regime."""
    rng = np.random.default_rng(seed)
    t = np.arange(ns, dtype=np.float64) * dt
    t_rec = (ns - 1) * dt
    rec_x = np.arange(n_rec, dtype=np.float64) * dx
    shot_x = np.arange(n_shots, dtype=np.float64) * dx

    # Four gently dipping hyperbolic reflection events (common-offset dip |p| < 1.2 samples/trace)
    # (t0_at_x0, lateral_dip_s_per_m, vrms, amplitude, dominant_freq_Hz)
    events = [
        (0.18,  4.0e-5, 1750.0,  1.00, 26.0),
        (0.36, -6.0e-5, 2150.0, -0.75, 24.0),
        (0.56,  5.0e-5, 2600.0,  0.65, 22.0),
        (0.76, -3.5e-5, 3100.0, -0.45, 20.0),
    ]

    clean = np.zeros((n_shots, n_rec, ns), dtype=np.float64)
    for i, sx in enumerate(shot_x):
        off = np.abs(rec_x - sx)
        cmp = 0.5 * (rec_x + sx)
        gather = np.zeros((n_rec, ns), dtype=np.float64)

        for t0_base, dip_s_m, vrms, amp, f0 in events:
            t0_loc = t0_base + dip_s_m * cmp
            tt = np.sqrt(t0_loc ** 2 + (off / vrms) ** 2)
            geom = 1.0 / np.sqrt(1.0 + (off / 250.0) ** 2)
            gather += (amp * geom)[:, None] * _ricker(t[None, :] - tt[:, None], f0)

        # Low-frequency surface wave (ground roll) with gentle lateral variation
        v_sw = 680.0 + 40.0 * np.sin(2.0 * np.pi * cmp / (n_rec * dx))
        t_sw = 0.04 + off / v_sw
        att_sw = 2.2 / (1.0 + off / 160.0)
        gather += att_sw[:, None] * _ricker(t[None, :] - t_sw[:, None], 10.0)
        clean[i] = gather

    # Three independently firing fleets with alternating opposite acquisition directions
    # Scaled identically to Section 3.1: base_interval = 1.25 * T_rec, dither in [0, 0.5 * T_rec]
    n_fleets = 3
    fleet_size = n_shots // n_fleets
    firing_times = np.zeros(n_shots, dtype=np.float64)
    base_interval = 1.25 * t_rec
    max_dither = 0.50 * t_rec
    for f in range(n_fleets):
        lo = f * fleet_size
        hi = n_shots if f == n_fleets - 1 else (f + 1) * fleet_size
        n_f = hi - lo
        dithers = rng.uniform(0.0, max_dither, size=n_f)
        t_seq = np.arange(n_f) * base_interval + dithers
        t_seq = np.round(t_seq / dt) * dt
        # Adjacent fleets advance in opposite spatial directions (matching Fig. 3)
        if f % 2 == 1:
            t_seq = t_seq[::-1]
        firing_times[lo:hi] = t_seq

    blended = blend_shots(clean, firing_times, dt)
    return clean, blended, shot_x, rec_x, firing_times, dt


def main() -> None:
    print("Generating 3-fleet synthetic land seismic benchmark...")
    clean, blended, shot_x, rec_x, firing_times, dt = generate_synthetic_survey()
    cfg = LCESIConfig(offset_tol=1.0)

    t_rec = (clean.shape[2] - 1) * dt
    overlaps = [
        int(np.sum((np.abs(firing_times - t_i) < t_rec) & (np.arange(len(firing_times)) != idx)))
        for idx, t_i in enumerate(firing_times)
    ]
    print(
        f"Survey: {clean.shape[0]} shots x {clean.shape[1]} receivers x {clean.shape[2]} samples "
        f"(dt={dt*1e3:.1f} ms, T_rec={t_rec:.2f} s, mean overlapping shots={np.mean(overlaps):.2f})\n"
    )

    rows = []
    m_blend = evaluate_deblending(blended, clean, blended, dt)
    rows.append(("Blended input", m_blend, 0.0))

    for label, mode in [
        ("Classical ES (3 passes)", "classical_es"),
        ("LC-ESI (Gated pred. abl.)", "gated_prediction"),
        ("LC-ESI (No relax., mu=1)", "no_relaxation"),
        ("LC-ESI (Full, mu=0.5)", "full"),
    ]:
        t0 = time.perf_counter()
        est = deblend_lc_esi(blended, shot_x, rec_x, firing_times, dt, cfg=cfg, ablation=mode)
        elapsed = time.perf_counter() - t0
        metrics = evaluate_deblending(est, clean, blended, dt)
        rows.append((label, metrics, elapsed))

    header = f"{'Method':<27s} {'Overall SNR':>11s} {'Strong SNR':>11s} {'Weak Err.':>11s} {'P10 SNR':>9s} {'Time (s)':>9s}"
    print(header)
    print("-" * len(header))
    for label, m, sec in rows:
        print(
            f"{label:<27s} "
            f"{m['overall_snr_db']:11.2f} "
            f"{m['strong_zone_snr_db']:11.2f} "
            f"{m['weak_zone_error_db']:11.2f} "
            f"{m['p10_snr_db']:9.2f} "
            f"{sec:9.2f}"
        )


if __name__ == "__main__":
    main()
