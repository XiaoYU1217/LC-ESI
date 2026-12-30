#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LC-ESI: Leakage-Controlled Estimate-Subtract Inversion for High-Fidelity
Deblending of Simultaneous-Source Seismic Data.

Reference:
    Y. Yu and Y. Qu, "Leakage-controlled estimate-subtract inversion for
    high-fidelity deblending of simultaneous-source seismic data,"
    Computers & Geosciences (submitted, 2026).

Dependencies:
    Python >= 3.10, NumPy >= 1.22 (pure Python + NumPy, no external packages).
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

TINY = float(np.finfo(np.float64).tiny)


# =====================================================================
# Default Parameters (Table 1 of the manuscript)
# =====================================================================
@dataclass
class LCESIConfig:
    """Default parameters of LC-ESI matching Table 1 of the paper."""

    # Core loop controls
    n_passes: int = 4                    # N_p = 4 passes by default
    relaxation: float = 0.5              # mu = 0.5 (use 0.3 for dense 6-fleet blending)

    # Prediction estimator C (Section 2.6)
    pred_window: int = 7                 # 7-trace dip-guided stencil
    pred_trim: int = 2                   # discard 2 largest deviations (K = 5)
    pred_semb_rt_s: float = 0.02         # temporal smoothing half-window (20 ms)
    pred_semb_low: float = 0.4           # smoothstep lower coherence bound
    pred_semb_high: float = 0.75         # smoothstep upper coherence bound
    pred_rho_clean: float = 1e-4         # pass-through risk threshold (nu = 0)
    pred_rho_dirty: float = 1e-3         # full coherent estimate threshold (nu = 1)

    # Dip estimation (Eq. 12)
    so_rt: int = 8                       # temporal smoothing half-window (samples)
    so_rx: int = 2                       # spatial smoothing half-window (traces)
    so_pmax: float = 3.0                 # dip limit |p| <= 3 samples/trace
    slope_weighted: bool = True          # risk-weighted structure tensor
    slope_from_estimate: bool = True     # estimate dip from previous prediction
    slope_fmax: Optional[float] = None   # optional low-pass before dip estimation

    # Physical risk map rho (Section 2.7, Eq. 13)
    energy_percentile: float = 25.0      # 25% trace-energy quantile
    energy_grid_s: float = 0.02          # 20 ms energy-table time grid
    min_kernel_half_s: float = 0.04      # minimum triangular kernel half-width (40 ms)
    v_onset: float = 6000.0              # apparent onset velocity beyond r_max (m/s)
    residual_risk_ratio: float = 0.1     # residual risk ratio for subtracted pairs
    rho_low: float = 0.1                 # risk mapping lower bound (-10 dB)
    rho_high: float = 3.0                # risk mapping upper bound (+5 dB)

    # Gated output estimator G_rho (Eqs. 14-18)
    theta_low: float = 2.5               # threshold at low risk (theta_L)
    theta_base: float = 1.1              # baseline threshold (theta_B)
    theta_min: float = 0.7               # threshold at high risk (theta_m)
    gain_low: float = 0.25               # correction strength at low risk (b_L)
    gate_width: float = 0.5              # smooth gate width (w_g)
    gate_rt: int = 1                     # 3-point temporal gate smoothing radius
    correction_rt: int = 1               # 3-point temporal correction smoothing radius
    mad_floor: float = 0.05              # eta = 0.05
    update_strength: float = 1.0         # overall output update multiplier

    # Neighbor-gate recomputation & band splitting
    prediction_extra: float = 0.75       # max weight for neighbor-only gate
    pred_coh_low: float = 0.4            # correlation where neighbor weight hits 0.75
    pred_coh_high: float = 0.8           # correlation below which recomputation triggers
    pred_coh_rt: int = 8                 # correlation half-window (+/- 8 samples)
    band_split: bool = True              # split below/above 25 Hz
    band_crossovers: Tuple[float, ...] = (25.0,)
    band_taper: float = 8.0              # 8 Hz cosine transition
    band_windows: Tuple[int, ...] = (7, 5)  # 7 traces below 25 Hz, 5 traces above

    # Optional safeguards
    ortho: bool = True                   # local signal-and-noise orthogonalization
    ortho_rt: int = 20
    ortho_rx: int = 2
    ortho_rho_low: float = 0.2
    ortho_rho_high: float = 0.5
    ortho_wmax: float = 0.5
    amp_guard: bool = True               # unilateral local amplitude safeguard
    amp_guard_rt: int = 40
    amp_guard_rx: int = 0

    # Processing-gather binning
    offset_tol: float = 1.0              # common-offset bin width (m)


# =====================================================================
# Low-Level Numerical Primitives
# =====================================================================
def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def _smoothstep(x: np.ndarray) -> np.ndarray:
    c = np.clip(x, 0.0, 1.0)
    return c * c * (3.0 - 2.0 * c)


def _box_smooth(a: np.ndarray, rt: int, rx: int) -> np.ndarray:
    """Separable 2D moving average with edge padding and float64 accumulation."""
    def _ma_1d(x: np.ndarray, r: int, axis: int) -> np.ndarray:
        if r <= 0:
            return x
        k = 2 * r + 1
        n = x.shape[axis]
        shp = list(x.shape)
        shp[axis] = n + 2 * r
        xp = np.empty(shp, dtype=x.dtype)
        pm = np.moveaxis(xp, axis, 0)
        xm = np.moveaxis(x, axis, 0)
        pm[:r] = xm[:1]
        pm[r:r + n] = xm
        pm[r + n:] = xm[-1:]
        cs = np.cumsum(xp, axis=axis, dtype=np.float64)
        c = np.moveaxis(cs, axis, 0)
        out = np.empty(x.shape, dtype=np.float64)
        o = np.moveaxis(out, axis, 0)
        o[0] = c[k - 1]
        np.subtract(c[k:], c[:-k], out=o[1:])
        out /= k
        return out

    out = _ma_1d(_ma_1d(a, rt, 0), rx, 1)
    return out.astype(a.dtype, copy=False) if a.dtype == np.float32 else out


def _box_max(a: np.ndarray, rt: int, rx: int) -> np.ndarray:
    """Separable 2D morphological maximum (Van Herk / Gil-Werman)."""
    def _dilate1(b: np.ndarray, r: int, axis: int) -> np.ndarray:
        if r <= 0:
            return b
        b = np.moveaxis(b, axis, 0)
        n = b.shape[0]
        k = 2 * r + 1
        L = -(-(n + 2 * r) // k) * k
        p = np.pad(b, [(r, L - r - n)] + [(0, 0)] * (b.ndim - 1), mode="edge")
        q = p.reshape((L // k, k) + p.shape[1:])
        S = np.maximum.accumulate(q, axis=1).reshape(p.shape)
        R = np.maximum.accumulate(q[:, ::-1], axis=1)[:, ::-1].reshape(p.shape)
        return np.moveaxis(np.maximum(R[0:n], S[k - 1:k - 1 + n]), 0, axis)

    return _dilate1(_dilate1(a, rt, 0), rx, 1)


def _lowpass(M: np.ndarray, dt: float, fmax: float, taper: float = 10.0) -> np.ndarray:
    ns = M.shape[0]
    nfft = _next_pow2(2 * ns)
    f = np.fft.rfftfreq(nfft, dt)
    H = np.clip((fmax + taper / 2.0 - f) / taper, 0.0, 1.0)
    H = 0.5 - 0.5 * np.cos(np.pi * H)
    return np.fft.irfft(np.fft.rfft(M, nfft, axis=0) * H[:, None], nfft, axis=0)[:ns]


_NET_CACHE: Dict[int, List[Tuple[int, int]]] = {}
_MED_CACHE: Dict[int, Tuple[List[Tuple[int, int, bool, bool]], List[int]]] = {}


def _sort_net(n: int) -> List[Tuple[int, int]]:
    if n in _NET_CACHE:
        return _NET_CACHE[n]
    m = 1
    while m < n:
        m *= 2
    pairs: List[Tuple[int, int]] = []
    p = 1
    while p < m:
        k = p
        while k >= 1:
            for j in range(k % p, m - k, 2 * k):
                for i in range(0, min(k, m - j - k)):
                    if (i + j) // (p * 2) == (i + j + k) // (p * 2):
                        a, b = i + j, i + j + k
                        if a < n and b < n:
                            pairs.append((a, b))
            k //= 2
        p *= 2
    _NET_CACHE[n] = pairs
    return pairs


def _median_net(n: int) -> Tuple[List[Tuple[int, int, bool, bool]], List[int]]:
    if n in _MED_CACHE:
        return _MED_CACHE[n]
    need = {n // 2} if n % 2 else {n // 2 - 1, n // 2}
    outs = sorted(need)
    ops: List[Tuple[int, int, bool, bool]] = []
    for a, b in reversed(_sort_net(n)):
        nm = a in need
        nx = b in need
        if nm or nx:
            ops.append((a, b, nm, nx))
            need.add(a)
            need.add(b)
    ops.reverse()
    _MED_CACHE[n] = (ops, outs)
    return ops, outs


def _median_first(
    W: np.ndarray,
    sel: Optional[Sequence[int]] = None,
    absdev: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Fast median along axis 0 using pruned sorting networks."""
    sel_list = list(range(W.shape[0])) if sel is None else list(sel)
    n = len(sel_list)
    if n > 32:
        V = (
            np.stack([W[i] for i in sel_list])
            if absdev is None
            else np.stack([np.abs(W[i] - absdev) for i in sel_list])
        )
        return np.median(V, axis=0).astype(W.dtype, copy=False)
    xs = [
        (W[i].copy() if absdev is None else np.abs(W[i] - absdev))
        for i in sel_list
    ]
    if n == 1:
        return xs[0]
    ops, outs = _median_net(n)
    tmp = np.empty_like(xs[0])
    for a, b, nm, nx in ops:
        xa, xb = xs[a], xs[b]
        if nm and nx:
            np.minimum(xa, xb, out=tmp)
            np.maximum(xa, xb, out=xb)
            xs[a] = tmp
            tmp = xa
        elif nm:
            np.minimum(xa, xb, out=xa)
        else:
            np.maximum(xa, xb, out=xb)
    if n % 2:
        return xs[outs[0]]
    res = xs[outs[0]]
    res += xs[outs[1]]
    res *= 0.5
    return res


def _shift_slices(M: np.ndarray, p: np.ndarray, half: int) -> np.ndarray:
    """Extract (2*half+1, ns, ntr) neighbor samples linearly interpolated along local dip p."""
    M = np.asarray(M, dtype=np.float64)
    ns, ntr = M.shape
    Mf = np.ascontiguousarray(M, dtype=np.float64).ravel()
    W = np.empty((2 * half + 1, ns, ntr), dtype=np.float64)
    tg = np.arange(ns, dtype=np.float64)[:, None]
    cols = np.arange(ntr)
    pf = np.asarray(p, dtype=np.float64)
    tt = np.empty((ns, ntr), dtype=np.float64)
    hi = (ns - 1) * ntr + cols
    for k, j in enumerate(range(-half, half + 1)):
        if j == 0:
            W[k] = M
            continue
        c = np.clip(cols + j, 0, ntr - 1)
        np.multiply(pf, (c - cols).astype(np.float64)[None, :], out=tt)
        tt += tg
        np.clip(tt, 0.0, ns - 1, out=tt)
        i0 = tt.astype(np.intp)
        fr = tt - i0
        i0 = i0 * ntr + c
        i1 = np.minimum(i0 + ntr, hi - cols + c)
        a = Mf.take(i0)
        b = Mf.take(i1)
        W[k] = (1.0 - fr) * a + fr * b
    return W


# =====================================================================
# Blending / Time-Shift Operator P (Eqs. 1-2)
# =====================================================================
def shift_traces(A: np.ndarray, shift_samples: float) -> np.ndarray:
    """Apply time shift S(tau): output(t) = A(t - tau), zero-padded outside [0, T_rec)."""
    n, ns = A.shape
    k = int(round(shift_samples))
    out = np.zeros_like(A, dtype=np.float64)
    if abs(shift_samples - k) < 1e-3:
        if abs(k) >= ns:
            return out
        if k >= 0:
            out[:, k:] = A[:, :ns - k]
        else:
            out[:, :ns + k] = A[:, -k:]
        return out
    if abs(shift_samples) >= ns:
        return out
    nt = min(16, ns // 4)
    w = np.ones(ns, dtype=np.float64)
    if nt > 0:
        w[-nt:] = 0.5 + 0.5 * np.cos(np.linspace(0.0, np.pi, nt))
    nfft = _next_pow2(2 * ns)
    F = np.fft.rfft(A * w, nfft) * np.exp(
        -2j * np.pi * np.arange(nfft // 2 + 1) * shift_samples / nfft
    )
    out = np.fft.irfft(F, nfft)[:, :ns]
    if shift_samples > 0:
        out[:, :max(0, int(np.floor(shift_samples)) - 4)] = 0.0
    return out


def blend_shots(
    clean_shots: np.ndarray,
    firing_times: np.ndarray,
    dt: float,
) -> np.ndarray:
    """Forward blending operator d = (I + P) s for a fixed-spread survey.

    Parameters
    ----------
    clean_shots : ndarray, shape (n_shots, n_rec, n_samples)
    firing_times : ndarray, shape (n_shots,) in seconds
    dt : float, sampling interval in seconds
    """
    n_shots, n_rec, ns = clean_shots.shape
    t_rec = (ns - 1) * dt
    blended = clean_shots.astype(np.float64, copy=True)
    for i in range(n_shots):
        for j in range(n_shots):
            if i == j:
                continue
            tau = float(firing_times[j] - firing_times[i])
            if abs(tau) >= t_rec:
                continue
            blended[i] += shift_traces(clean_shots[j], tau / dt)
    return blended


def predict_crosstalk(
    estimates: np.ndarray,
    firing_times: np.ndarray,
    dt: float,
) -> np.ndarray:
    """Apply off-diagonal blending operator P m for a fixed-spread survey."""
    n_shots, n_rec, ns = estimates.shape
    t_rec = (ns - 1) * dt
    pred = np.zeros_like(estimates, dtype=np.float64)
    for i in range(n_shots):
        for j in range(n_shots):
            if i == j:
                continue
            tau = float(firing_times[j] - firing_times[i])
            if abs(tau) >= t_rec:
                continue
            pred[i] += shift_traces(estimates[j], tau / dt)
    return pred


# =====================================================================
# Dip Estimation (Eq. 12) & Prediction Estimator C (Eqs. 10-11)
# =====================================================================
def estimate_slope(
    M: np.ndarray,
    rt: int = 8,
    rx: int = 2,
    pmax: float = 3.0,
    weight: Optional[np.ndarray] = None,
    dt: Optional[float] = None,
    fmax: Optional[float] = None,
) -> np.ndarray:
    """Weighted structure-tensor dip estimate p = dt/dx (samples/trace), Eq. (12)."""
    if fmax is not None and dt is not None:
        M = _lowpass(M, dt, fmax)
    Gt = np.gradient(M, axis=0)
    Gx = np.gradient(M, axis=1)
    a = Gt * Gt
    b = Gt * Gx
    if weight is not None:
        a = a * weight
        b = b * weight
    Jtt = _box_smooth(a, rt, rx)
    Jtx = _box_smooth(b, rt, rx)
    if weight is not None:
        Jtt = Jtt + 0.25 * _box_smooth(a, 2 * rt, 2 * rx + 1)
        Jtx = Jtx + 0.25 * _box_smooth(b, 2 * rt, 2 * rx + 1)
    eps = max(float(np.max(Jtt)) * 1e-8, TINY)
    p = np.clip(-Jtx / (Jtt + eps), -pmax, pmax)
    return _box_smooth(p, rt, rx)


def coherent_estimate(
    X: np.ndarray,
    p: np.ndarray,
    window: int = 7,
    trim: int = 2,
    rt: int = 10,
    s_lo: float = 0.4,
    s_hi: float = 0.75,
) -> Tuple[np.ndarray, np.ndarray]:
    """Coherence-weighted dip-guided median estimator, Eq. (10)."""
    ns, ntr = X.shape
    win = min(window, 2 * ((ntr - 1) // 2) + 1)
    if win < 3:
        return np.zeros_like(X, dtype=np.float64), np.zeros_like(X, dtype=np.float64)
    W = _shift_slices(X, p, win // 2)  # (win, ns, ntr)
    med = _median_first(W)
    keep = max(2, win - int(trim))
    dev = np.abs(W - med[None, :, :])
    sel = np.argpartition(dev, keep - 1, axis=0)[:keep]
    Kp = np.take_along_axis(W, sel, axis=0)
    num = _box_smooth(np.sum(Kp, axis=0) ** 2, rt, 0)
    den = keep * _box_smooth(np.sum(Kp * Kp, axis=0), rt, 0)
    semb = np.clip(num / np.maximum(den, TINY), 0.0, 1.0)
    w = _smoothstep((semb - s_lo) / max(s_hi - s_lo, 1e-6))
    return w * med, semb


def prediction_estimate(
    X: np.ndarray,
    dt: float,
    rho: Optional[np.ndarray],
    guide: Optional[np.ndarray],
    cfg: LCESIConfig,
) -> np.ndarray:
    """Coherence-constrained prediction estimator C(X), Eq. (11)."""
    if X.shape[1] < 3:
        return X.copy()
    wslope = (1.0 / (1.0 + rho) ** 2) if (cfg.slope_weighted and rho is not None) else None
    src = guide if guide is not None else X
    p = estimate_slope(
        src,
        rt=cfg.so_rt,
        rx=cfg.so_rx,
        pmax=cfg.so_pmax,
        weight=wslope,
        dt=dt,
        fmax=cfg.slope_fmax,
    )
    rt_semb = max(1, int(round(cfg.pred_semb_rt_s / dt)))
    est, _ = coherent_estimate(
        X,
        p,
        window=cfg.pred_window,
        trim=cfg.pred_trim,
        rt=rt_semb,
        s_lo=cfg.pred_semb_low,
        s_hi=cfg.pred_semb_high,
    )
    if rho is None:
        return est
    lo = np.log10(cfg.pred_rho_clean)
    hi = np.log10(cfg.pred_rho_dirty)
    nu = _smoothstep((np.log10(np.maximum(rho, 1e-12)) - lo) / (hi - lo))
    return (1.0 - nu) * X + nu * est


def fixed_threshold_es_estimate(
    X: np.ndarray,
    dt: float,
    guide: Optional[np.ndarray],
    cfg: LCESIConfig,
    k_fixed: float = 0.7,
) -> np.ndarray:
    """Classical ES single-estimator baseline (constant threshold factor K=0.7, no risk map)."""
    ns, ntr = X.shape
    if ntr < 3:
        return X.copy()
    src = guide if guide is not None else X
    p = estimate_slope(
        src,
        rt=cfg.so_rt,
        rx=cfg.so_rx,
        pmax=cfg.so_pmax,
        weight=None,
        dt=dt,
        fmax=cfg.slope_fmax,
    )
    theta = np.full((ns, ntr), float(k_fixed), dtype=np.float64)
    win = min(cfg.band_windows[-1], 2 * ((ntr - 1) // 2) + 1)
    return _somed_core(X, p, win, theta, cfg)


# =====================================================================
# Physical Risk Map (Section 2.7, Eq. 13)
# =====================================================================
def compute_physical_risk_map(
    blended_shots: np.ndarray,
    shot_x: np.ndarray,
    rec_x: np.ndarray,
    firing_times: np.ndarray,
    dt: float,
    cfg: LCESIConfig,
    scale_subtracted: float = 1.0,
    timing_half_unc_s: float = 0.0,
) -> np.ndarray:
    """Compute sample-wise physical crosstalk-to-signal risk map rho_i(r, t), Eq. (13).

    Returns
    -------
    rho : ndarray, shape (n_shots, n_rec, n_samples)
    """
    n_shots, n_rec, ns = blended_shots.shape
    G = float(cfg.energy_grid_s)
    t_rec = (ns - 1) * dt
    tg = np.arange(0.0, t_rec + 0.5 * G, G)
    ng = len(tg)
    samp = np.minimum(np.rint(tg / dt).astype(int), ns - 1)
    rt = max(1, int(round(G / (2.0 * dt))))

    # 1. Build 25% quantile offset-time energy decay table E(x, t)
    offsets = np.abs(rec_x[None, :] - shot_x[:, None])  # (n_shots, n_rec)
    rmax = max(float(np.percentile(offsets, 99.5)), 1.0)
    nb = int(np.clip((n_shots * n_rec) // 120, 6, 40))
    dr = rmax / nb
    env = np.empty((n_shots * n_rec, ng), dtype=np.float64)
    flat_d = blended_shots.reshape(n_shots * n_rec, ns)
    flat_r = offsets.ravel()
    for lo in range(0, len(flat_d), 1024):
        blk = flat_d[lo:lo + 1024]
        sm = np.maximum(_box_smooth((blk * blk).T, rt, 0), 0.0).T
        env[lo:lo + 1024] = sm[:, samp]

    bin_idx = np.minimum((flat_r / dr).astype(int), nb - 1)
    tab = np.full((nb, ng), np.nan, dtype=np.float64)
    for k in range(nb):
        m = bin_idx == k
        if m.sum() >= 5:
            tab[k] = np.percentile(env[m], cfg.energy_percentile, axis=0)
    good = np.isfinite(tab[:, 0])
    cen = (np.arange(nb) + 0.5) * dr
    if not good.any():
        tab[:] = np.percentile(env, cfg.energy_percentile, axis=0)
    else:
        for j in range(ng):
            tab[:, j] = np.interp(cen, cen[good], tab[good, j])

    floor = max(float(tab.max()) * 1e-7, TINY)
    half_w = max(2.0 * timing_half_unc_s, float(cfg.min_kernel_half_s))
    nq = int(np.ceil(half_w / G)) + 2
    t0 = -nq * G
    ext = np.concatenate([np.zeros((nb, nq)), tab, np.repeat(tab[:, -1:], nq, axis=1)], axis=1)
    tab0 = np.log10(ext + floor)

    # Triangular timing-uncertainty kernel h_Delta
    m = max(1, int(round(half_w / G)))
    ker = (m - np.abs(np.arange(-m + 1, m))).astype(np.float64)
    ker /= ker.sum()
    pad = np.concatenate([np.zeros((nb, m)), ext, np.repeat(ext[:, -1:], m, axis=1)], axis=1)
    sm_tab = np.stack([np.convolve(row, ker, mode="same") for row in pad])[:, m:-m]
    tab_k = np.log10(np.maximum(sm_tab, 0.0) + floor)

    def _lookup(L: np.ndarray, r: np.ndarray, t: np.ndarray) -> np.ndarray:
        over = np.maximum(r - rmax, 0.0)
        att = (rmax / np.maximum(r, rmax)) ** 2
        t_eff = t - (over / cfg.v_onset)[:, None]
        fb = np.clip(r / dr - 0.5, 0.0, nb - 1)
        b0 = fb.astype(int)
        b1 = np.minimum(b0 + 1, nb - 1)
        wb = (fb - b0)[:, None]
        W = L.shape[1]
        ft = (t_eff - t0) / G
        valid = ft >= 0.0
        ft_c = np.clip(ft, 0.0, W - 1)
        i0 = ft_c.astype(np.intp)
        i1 = np.minimum(i0 + 1, W - 1)
        wt = ft_c - i0
        Lf = L.ravel()
        B0 = (b0 * W)[:, None]
        B1 = (b1 * W)[:, None]
        v = (1.0 - wb) * ((1.0 - wt) * Lf.take(B0 + i0) + wt * Lf.take(B0 + i1)) + wb * (
            (1.0 - wt) * Lf.take(B1 + i0) + wt * Lf.take(B1 + i1)
        )
        return np.where(valid, 10.0 ** v, 0.0) * att[:, None]

    # 2. Evaluate Eq. (13) on grid and interpolate to samples
    rho_grid = np.zeros((n_shots, n_rec, ng), dtype=np.float64)
    for i in range(n_shots):
        den = _lookup(tab0, offsets[i], np.broadcast_to(tg, (n_rec, ng))) + floor
        num = np.zeros((n_rec, ng), dtype=np.float64)
        for j in range(n_shots):
            if i == j:
                continue
            tau = float(firing_times[j] - firing_times[i])
            if abs(tau) >= t_rec + half_w:
                continue
            E_j = _lookup(tab_k, offsets[j], np.broadcast_to(tg - tau, (n_rec, ng)))
            num += scale_subtracted * E_j
        rho_grid[i] = num / den

    pos = np.arange(ns) * dt / G
    i0 = np.minimum(pos.astype(int), ng - 1)
    i1 = np.minimum(i0 + 1, ng - 1)
    fr = pos - i0
    rho = rho_grid[:, :, i0] * (1.0 - fr) + rho_grid[:, :, i1] * fr
    return rho


# =====================================================================
# Risk-Gated Output Estimator G_rho (Eqs. 14-18)
# =====================================================================
def _active_taper(kk: np.ndarray, shape: Tuple[int, int], radius: int) -> np.ndarray:
    active = np.broadcast_to(np.isfinite(kk), shape)
    if active.all():
        return np.ones(shape, dtype=np.float64)
    if not active.any():
        return np.zeros(shape, dtype=np.float64)
    radius = max(1, int(radius))
    dist = active.astype(np.float64)
    rem = active.copy()
    for _ in range(radius - 1):
        padded = np.pad(rem, ((1, 1), (0, 0)), mode="edge")
        rem = rem & padded[:-2] & padded[2:]
        dist += rem
    return _smoothstep(dist / radius)


def _apply_gated_update(
    M: np.ndarray,
    med: np.ndarray,
    mad: np.ndarray,
    kk: np.ndarray,
    floor: np.ndarray,
    taper: np.ndarray,
    gate_width: float,
    gate_rt: int,
    correction_rt: int,
    strength: float,
) -> np.ndarray:
    """Smooth thresholded update toward dip-guided median, Eqs. (14), (17)-(18)."""
    scale = np.maximum(1.4826 * mad, floor)
    z = np.abs(M - med) / scale
    finite = np.isfinite(kk)
    thr = np.where(finite, kk, 1.0)
    u = np.clip((z - thr) / (gate_width * thr), 0.0, 1.0)
    g = _box_smooth(np.where(finite, u * u * (3.0 - 2.0 * u), 0.0), gate_rt, 0)
    corr = g * (med - M)
    for _ in range(2):
        corr = _box_smooth(corr, correction_rt, 0)
    corr *= strength * taper
    return M + corr


def _somed_core(
    M: np.ndarray,
    p: np.ndarray,
    window_size: int,
    kk: np.ndarray,
    cfg: LCESIConfig,
    taper: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Dip-guided risk-gated median filter with neighbor-gate safeguard."""
    M = np.asarray(M, dtype=np.float64)
    ns, ntr = M.shape
    half = window_size // 2
    n = 2 * half + 1
    W = _shift_slices(M, p, half)
    M2 = M * M
    local_rms = np.sqrt(np.maximum(_box_smooth(M2, max(4, cfg.gate_rt), 1), 0.0))
    eps = max(float(np.max(np.abs(M))) * 1e-12, TINY)
    floor = np.maximum(cfg.mad_floor * local_rms, eps)
    if taper is None:
        taper = _active_taper(kk, M.shape, 2 * cfg.gate_rt + 2 * cfg.correction_rt + 1)

    med = _median_first(W)
    mad = _median_first(W, absdev=med)
    base = _apply_gated_update(
        M, med, mad, kk, floor, taper,
        cfg.gate_width, cfg.gate_rt, cfg.correction_rt, cfg.update_strength,
    )
    if cfg.prediction_extra == 0 or window_size < 5 or not np.any(np.isfinite(kk)):
        return base

    # Neighbor-only recomputation where trace correlates poorly with median
    sel = [k for k in range(n) if k != half]
    med_n = _median_first(W, sel)
    mad_n = _median_first(W, sel, absdev=med_n)
    support = None
    ecols = np.r_[np.arange(0, min(half, ntr)), np.arange(max(half, ntr - half), ntr)]
    if len(ecols):
        bad = []
        for x in ecols:
            v = [k for k in sel if 0 <= x + k - half < ntr]
            if len(v) >= 3:
                V = W[v, :, x]
                m_ = np.median(V, axis=0)
                med_n[:, x] = m_
                mad_n[:, x] = np.median(np.abs(V - m_), axis=0)
            else:
                med_n[:, x] = M[:, x]
                mad_n[:, x] = 0.0
                bad.append(x)
        if bad:
            support = np.ones((ns, ntr), dtype=bool)
            support[:, bad] = False

    if support is None:
        kp, tp = kk, taper
    else:
        kp = np.where(support, kk, np.inf)
        tp = _active_taper(kp, M.shape, 2 * cfg.gate_rt + 2 * cfg.correction_rt + 1)

    cand = _apply_gated_update(
        M, med_n, mad_n, kp, floor, tp,
        cfg.gate_width, cfg.gate_rt, cfg.correction_rt, cfg.update_strength,
    )
    cross = _box_smooth(M * med_n, cfg.pred_coh_rt, 0)
    em = np.maximum(_box_smooth(M2, cfg.pred_coh_rt, 0), 0.0)
    ep = np.maximum(_box_smooth(med_n * med_n, cfg.pred_coh_rt, 0), 0.0)
    corr_coef = np.clip(cross / np.maximum(np.sqrt(em) * np.sqrt(ep), TINY), -1.0, 1.0)
    u = np.clip((cfg.pred_coh_high - corr_coef) / (cfg.pred_coh_high - cfg.pred_coh_low), 0.0, 1.0)
    steep = np.clip((np.abs(p) / cfg.so_pmax - 0.65) / 0.25, 0.0, 1.0)
    w_nb = _box_smooth(u * u * (3.0 - 2.0 * u) * (1.0 - steep * steep * (3.0 - 2.0 * steep)), 2, 0)
    w_nb *= (1.0 if support is None else support) * cfg.prediction_extra
    return base + w_nb * (cand - base)


def local_signal_recovery(
    s: np.ndarray,
    n: np.ndarray,
    ref: np.ndarray,
    cfg: LCESIConfig,
) -> np.ndarray:
    """Local signal-and-noise orthogonalization safeguard (Chen & Fomel, 2015)."""
    rr = np.maximum(_box_smooth(ref * ref, cfg.ortho_rt, cfg.ortho_rx), 0.0)
    nn = np.maximum(_box_smooth(n * n, cfg.ortho_rt, cfg.ortho_rx), 0.0)
    rn = _box_smooth(ref * n, cfg.ortho_rt, cfg.ortho_rx)
    w = np.clip(rn / np.maximum(rr, TINY), 0.0, cfg.ortho_wmax)
    rho_c = rn / np.sqrt(np.maximum(rr * nn, TINY))
    w = w * _smoothstep((rho_c - cfg.ortho_rho_low) / max(cfg.ortho_rho_high - cfg.ortho_rho_low, 1e-6))
    return s + w * ref


def amplitude_guard(D: np.ndarray, S: np.ndarray, rt: int = 40, rx: int = 0) -> np.ndarray:
    """Unilateral local amplitude safeguard."""
    editable = S != D
    if not editable.any():
        return D.copy()
    ei = np.maximum(_box_smooth(np.where(editable, D * D, 0.0), rt, rx), 0.0)
    eo = np.maximum(_box_smooth(np.where(editable, S * S, 0.0), rt, rx), 0.0)
    g = np.sqrt(eo) / np.sqrt(np.maximum(ei, TINY))
    g = np.where(ei > 0, g, np.where(eo > 0, np.inf, 1.0))
    sc = 1.0 / np.maximum(_box_max(g, rt, rx), 1.0)
    return np.where(editable, S * sc, D)


def gated_output_estimate(
    X: np.ndarray,
    dt: float,
    rho: np.ndarray,
    guide: Optional[np.ndarray],
    cfg: LCESIConfig,
) -> np.ndarray:
    """Apply risk-gated output estimator G_rho(X), Eqs. (14)-(18)."""
    ns, ntr = X.shape
    if ntr < 3:
        return X.copy()

    # Map risk rho -> threshold theta(rho) and correction strength b(rho)
    lo = np.log10(cfg.rho_low)
    hi = np.log10(cfg.rho_high)
    u_rho = _smoothstep((np.log10(np.maximum(rho, 1e-12)) - lo) / (hi - lo))
    theta = cfg.theta_base + (cfg.theta_low - cfg.theta_base) * (1.0 - u_rho) ** 2 - (
        cfg.theta_base - cfg.theta_min
    ) * u_rho
    b_gain = cfg.gain_low + (1.0 - cfg.gain_low) * u_rho
    wslope = (1.0 / (1.0 + rho) ** 2) if cfg.slope_weighted else None

    src = guide if guide is not None else X
    p = estimate_slope(
        src,
        rt=cfg.so_rt,
        rx=cfg.so_rx,
        pmax=cfg.so_pmax,
        weight=wslope,
        dt=dt,
        fmax=cfg.slope_fmax,
    )

    if not cfg.band_split:
        win = min(cfg.band_windows[-1], 2 * ((ntr - 1) // 2) + 1)
        R = _somed_core(X, p, win, theta, cfg)
    else:
        cross = list(cfg.band_crossovers)
        tapers = [float(cfg.band_taper)] * len(cross)
        pad = min(ns - 1, max(16, int(np.ceil(2.0 / (min(tapers) * dt)))))
        padded = np.pad(X, ((pad, pad), (0, 0)), mode="reflect")
        nfft = padded.shape[0]
        Df = np.fft.rfft(padded, axis=0)
        freqs = np.fft.rfftfreq(nfft, d=dt)

        Hs = []
        for c, tw in zip(cross, tapers):
            fl, fh = c - tw / 2.0, c + tw / 2.0
            H = np.ones_like(freqs)
            H[freqs >= fh] = 0.0
            tz = (freqs > fl) & (freqs < fh)
            H[tz] = 0.5 * (1.0 + np.cos(np.pi * (freqs[tz] - fl) / tw))
            Hs.append(H)
        masks = []
        prev = np.zeros_like(freqs)
        for H in Hs:
            masks.append(np.sqrt(np.clip(H - prev, 0.0, 1.0)))
            prev = H
        masks.append(np.sqrt(np.clip(1.0 - prev, 0.0, 1.0)))

        R = X.astype(np.float64, copy=True)
        taper = _active_taper(theta, X.shape, 2 * cfg.gate_rt + 2 * cfg.correction_rt + 1)
        for mask, win in zip(masks, cfg.band_windows):
            if win <= 0:
                continue
            w_eff = min(win + (win + 1) % 2, 2 * ((ntr - 1) // 2) + 1)
            Mb = np.fft.irfft(Df * mask[:, None], n=nfft, axis=0)[pad:pad + ns, :]
            Sb = _somed_core(Mb, p, w_eff, theta, cfg, taper=taper)
            corr = np.pad(Sb - Mb, ((pad, pad), (0, 0)), mode="reflect")
            corr = np.fft.irfft(np.fft.rfft(corr, axis=0) * mask[:, None], n=nfft, axis=0)[pad:pad + ns, :]
            R += corr * taper

    out = X + b_gain * (R - X)
    if cfg.ortho:
        win = min(5, 2 * ((ntr - 1) // 2) + 1)
        ref = _median_first(_shift_slices(out, p, win // 2))
        out = local_signal_recovery(out, X - out, ref, cfg)
    if cfg.amp_guard:
        out = amplitude_guard(X, out, cfg.amp_guard_rt, cfg.amp_guard_rx)
    return out


# =====================================================================
# Processing-Gather Sorting (Common-Offset Gathers) & Algorithm 1
# =====================================================================
def _build_common_offset_bins(
    shot_x: np.ndarray,
    rec_x: np.ndarray,
    tol: float = 1.0,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Group (shot_idx, rec_idx) pairs into sorted common-offset gathers."""
    n_shots = len(shot_x)
    n_rec = len(rec_x)
    si = np.repeat(np.arange(n_shots, dtype=np.int64), n_rec)
    ri = np.tile(np.arange(n_rec, dtype=np.int64), n_shots)
    off = rec_x[ri] - shot_x[si]
    cmp = 0.5 * (shot_x[si] + rec_x[ri])
    key = np.rint(off / tol).astype(np.int64)
    order = np.lexsort((cmp, key))
    ks = key[order]
    cuts = np.flatnonzero(np.diff(ks)) + 1
    groups = np.split(order, cuts)
    return [(si[g], ri[g]) for g in groups]


def deblend_lc_esi(
    blended_shots: np.ndarray,
    shot_x: np.ndarray,
    rec_x: np.ndarray,
    firing_times: np.ndarray,
    dt: float,
    cfg: Optional[LCESIConfig] = None,
    ablation: str = "full",
) -> np.ndarray:
    """Run LC-ESI (Algorithm 1) on a 2D fixed-spread blended survey.

    Parameters
    ----------
    blended_shots : ndarray, shape (n_shots, n_rec, n_samples)
    shot_x : ndarray, shape (n_shots,) source positions (m)
    rec_x : ndarray, shape (n_rec,) receiver positions (m)
    firing_times : ndarray, shape (n_shots,) firing times (s)
    dt : float, time sampling interval (s)
    cfg : LCESIConfig, optional
    ablation : {'full', 'gated_prediction', 'no_relaxation', 'classical_es'}
        'full'             : full LC-ESI (decoupled C / G_rho, relaxed updates)
        'gated_prediction' : uses G_rho for both prediction and output (no decoupling)
        'no_relaxation'    : full decoupling with mu = 1.0
        'classical_es'     : single coherence estimator C without relaxation (mu = 1.0)
    """
    cfg = cfg or LCESIConfig()
    mu = 1.0 if ablation in ("no_relaxation", "classical_es") else float(cfg.relaxation)
    n_passes = 3 if ablation == "classical_es" else int(cfg.n_passes)
    bins = _build_common_offset_bins(shot_x, rec_x, tol=cfg.offset_tol)

    # Physical risk maps: full risk for intermediate passes, scaled residual risk for final output
    rho_full = compute_physical_risk_map(
        blended_shots, shot_x, rec_x, firing_times, dt, cfg, scale_subtracted=1.0
    )
    rho_final = compute_physical_risk_map(
        blended_shots,
        shot_x,
        rec_x,
        firing_times,
        dt,
        cfg,
        scale_subtracted=cfg.residual_risk_ratio,
    )

    m = np.zeros_like(blended_shots, dtype=np.float64)

    for ipass in range(1, n_passes + 1):
        if ipass == 1:
            residual = blended_shots.copy()
        else:
            residual = blended_shots - predict_crosstalk(m, firing_times, dt)

        is_final = ipass == n_passes
        rho_use = rho_final if (is_final and ipass > 1) else rho_full
        out = np.empty_like(blended_shots, dtype=np.float64)

        for si, ri in bins:
            X = residual[si, ri, :].T  # (ns, n_traces)
            R = rho_use[si, ri, :].T
            G = m[si, ri, :].T if (ipass > 1 and cfg.slope_from_estimate) else None

            if ablation == "classical_es":
                est = fixed_threshold_es_estimate(X, dt, G, cfg, k_fixed=0.7)
            elif not is_final:
                if ablation == "gated_prediction":
                    est = gated_output_estimate(X, dt, R, G, cfg)
                else:
                    est = prediction_estimate(X, dt, R, G, cfg)
                if ipass > 1 and mu < 1.0:
                    est = (1.0 - mu) * m[si, ri, :].T + mu * est
            else:
                est = gated_output_estimate(X, dt, R, G, cfg)

            out[si, ri, :] = est.T

        m = out

    return m


# =====================================================================
# Evaluation Metrics (Section 3.2, Eq. 19)
# =====================================================================
def evaluate_deblending(
    estimate: np.ndarray,
    reference: np.ndarray,
    blended: np.ndarray,
    dt: float,
    smooth_s: float = 0.04,
) -> Dict[str, float]:
    """Compute Whole-data SNR, Strong-zone SNR, Weak-zone error, P10 and Min SNR (dB)."""
    err = estimate - reference
    sig_e = float(np.sum(reference * reference))
    err_e = float(np.sum(err * err))
    overall_snr = 10.0 * np.log10(sig_e / max(err_e, TINY))

    per_shot_sig = np.sum(reference * reference, axis=(1, 2))
    per_shot_err = np.sum(err * err, axis=(1, 2))
    per_shot_snr = 10.0 * np.log10(per_shot_sig / np.maximum(per_shot_err, TINY))

    # True crosstalk-to-signal smoothed energy ratio
    rt = max(1, int(round(smooth_s / dt)))
    true_xtalk = blended - reference
    n_shots, n_rec, ns = reference.shape
    sig_sm = np.empty_like(reference)
    xt_sm = np.empty_like(reference)
    for i in range(n_shots):
        sig_sm[i] = _box_smooth((reference[i] ** 2).T, rt, 0).T
        xt_sm[i] = _box_smooth((true_xtalk[i] ** 2).T, rt, 0).T
    ratio = xt_sm / np.maximum(sig_sm, float(np.mean(sig_sm)) * 1e-8 + TINY)

    strong = ratio > 1.0
    weak = ratio < 0.01
    strong_snr = (
        10.0 * np.log10(float(np.sum(reference[strong] ** 2)) / max(float(np.sum(err[strong] ** 2)), TINY))
        if np.any(strong)
        else float("nan")
    )
    weak_err = (
        10.0 * np.log10(max(float(np.sum(err[weak] ** 2)), TINY) / max(float(np.sum(reference[weak] ** 2)), TINY))
        if np.any(weak)
        else float("nan")
    )

    return {
        "overall_snr_db": overall_snr,
        "strong_zone_snr_db": strong_snr,
        "weak_zone_error_db": weak_err,
        "p10_snr_db": float(np.percentile(per_shot_snr, 10)),
        "min_snr_db": float(np.min(per_shot_snr)),
    }
