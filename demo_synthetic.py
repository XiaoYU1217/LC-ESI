#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Self-contained synthetic demonstration of LC-ESI.

Synthesizes a 2D land simultaneous-source survey with hyperbolic reflections
and dispersive low-frequency surface waves acquired by three independently
firing vibrator fleets, then compares:
  - Blended input
  - Classical ES (unrelaxed single estimator)
  - LC-ESI (Gated prediction ablation, no decoupling)
  - LC-ESI (No relaxation ablation, mu = 1.0)
  - LC-ESI (Full, mu = 0.5, 4 passes)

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
    n_shots: int = 36,
    n_rec: int = 48,
    ns: int = 400,
    dt: float = 0.004,
    dx: float = 20.0,
    seed: int = 0,
):
    """Generate a compact 2D multi-fleet synthetic survey with reflections + surface waves."""
    rng = np.random.default_rng(seed)
    t = np.arange(ns, dtype=np.float64) * dt
    rec_x = np.arange(n_rec, dtype=np.float64) * dx
    shot_x = np.linspace(dx * 2, dx * (n_rec - 3), n_shots)
    shot_x = np.round(shot_x / dx) * dx

    # Four hyperbolic reflection events + dispersive ground roll
    events = [
        (0.28, 1750.0, 1.00, 22.0),
        (0.55, 2100.0, -0.75, 20.0),
        (0.86, 2550.0, 0.65, 18.0),
        (1.18, 3000.0, -0.45, 16.0),
    ]

    clean = np.zeros((n_shots, n_rec, ns), dtype=np.float64)
    for i, sx in enumerate(shot_x):
        off = np.abs(rec_x - sx)
        gather = np.zeros((n_rec, ns), dtype=np.float64)

        # Reflections with gentle lateral amplitude variation
        lat_mod = 1.0 + 0.12 * np.sin(2.0 * np.pi * i / n_shots)
        for t0, vrms, amp, f0 in events:
            tt = np.sqrt(t0 ** 2 + (off / vrms) ** 2)
            geom = 1.0 / np.sqrt(1.0 + (off / 400.0) ** 2)
            gather += (amp * lat_mod * geom)[:, None] * _ricker(t[None, :] - tt[:, None], f0)

        # Dispersive low-frequency surface wave (ground roll)
        t_sw = 0.06 + off / 620.0
        att_sw = 1.8 / (1.0 + off / 220.0)
        gather += att_sw[:, None] * _ricker(t[None, :] - t_sw[:, None], 9.0)
        clean[i] = gather

    # Three independently firing fleets advancing across the spread
    n_fleets = 3
    fleet_size = n_shots // n_fleets
    firing_times = np.zeros(n_shots, dtype=np.float64)
    base_interval = 1.6  # seconds (record length is ~1.6 s)
    for f in range(n_fleets):
        lo = f * fleet_size
        hi = n_shots if f == n_fleets - 1 else (f + 1) * fleet_size
        dithers = rng.uniform(0.0, 0.9, size=hi - lo)
        # Align firing times to sampling grid
        t_seq = np.arange(hi - lo) * base_interval + dithers + f * 0.25
        firing_times[lo:hi] = np.round(t_seq / dt) * dt

    blended = blend_shots(clean, firing_times, dt)
    return clean, blended, shot_x, rec_x, firing_times, dt


def main() -> None:
    print("Generating compact 3-fleet synthetic land seismic survey...")
    clean, blended, shot_x, rec_x, firing_times, dt = generate_synthetic_survey()
    cfg = LCESIConfig(offset_tol=20.0)

    t_rec = (clean.shape[2] - 1) * dt
    overlaps = [
        int(np.sum((np.abs(firing_times - t_i) < t_rec) & (np.arange(len(firing_times)) != idx)))
        for idx, t_i in enumerate(firing_times)
    ]
    print(
        f"Survey: {clean.shape[0]} shots x {clean.shape[1]} receivers x {clean.shape[2]} samples "
        f"(dt={dt*1e3:.1f} ms, mean overlapping shots={np.mean(overlaps):.2f})\n"
    )

    rows = []
    m_blend = evaluate_deblending(blended, clean, blended, dt)
    rows.append(("Blended input", m_blend, 0.0))

    for label, mode in [
        ("Classical ES (unrelaxed)", "classical_es"),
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
