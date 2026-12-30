# LC-ESI: Leakage-Controlled Estimate–Subtract Inversion

Official Python reference implementation for:

> **Yongrui Yu and Yingming Qu**, *"Leakage-controlled estimate–subtract inversion for high-fidelity deblending of simultaneous-source seismic data,"* submitted to *Computers & Geosciences* (2026).

## Overview

`LC-ESI` separates overlapping simultaneous-source (blended) seismic records while suppressing **crosstalk leakage feedback**—the iterative error pathway in which residual crosstalk retained in one shot's estimate is time-shifted back onto the paired shot's signal and cancels weak reflections upon subtraction.

The package provides a pure Python/NumPy implementation of Algorithm 1 and all equations (Eqs. 1–19) and default parameters (Table 1) reported in the manuscript, avoiding 2D/3D spatial transforms or matrix decompositions (using only a lightweight 1D temporal frequency split in the final output pass):

- **Coherence-constrained prediction estimator $C$** (`prediction_estimate`): 7-trace dip-guided stencil discarding the 2 largest deviations ($K=5$), temporally smoothed semblance weighting, and low-threshold risk switching.
- **Physical crosstalk-risk map $\rho$** (`compute_physical_risk_map`): 25% quantile offset–time energy decay table convolved with a triangular timing-uncertainty kernel and geometric-spreading extrapolation.
- **Risk-gated output estimator $G_\rho$** (`gated_output_estimate`): 25 Hz band-split dip-guided median gating (7 traces below 25 Hz, 5 traces above), neighbor-gate recomputation, local signal-and-noise orthogonalization, and unilateral local amplitude safeguard.
- **Relaxed prediction updates** (`deblend_lc_esi`): averaged fixed-point updates ($\mu = 0.5$ by default, $\mu = 0.3$ under dense six-fleet blending) with built-in ablation modes (`full`, `gated_prediction`, `no_relaxation`, `classical_es`).

## Requirements

- Python $\ge$ 3.10
- NumPy $\ge$ 1.22

Install dependencies:

```bash
pip install -r requirements.txt
```

## Quick Start (Reproducible Synthetic Demo)

Run the self-contained 3-fleet synthetic demonstration (no external dataset required):

```bash
python demo_synthetic.py
```

The script synthesizes a multi-shot 2D land dataset containing hyperbolic reflections and dispersive low-frequency surface waves, blends three independently firing fleets, and prints Whole-data SNR, Strong-zone SNR, Weak-zone error, and P10 SNR for the blended input, Classical ES, single-factor ablations, and full LC-ESI.

## Repository Structure

```text
LC-ESI/
├── lc_esi.py           # Core LC-ESI algorithm, physical risk map, estimators, and metrics (Table 1 defaults)
├── demo_synthetic.py   # Self-contained 3-fleet synthetic benchmark and ablation demo
├── requirements.txt    # Minimal dependency list (NumPy)
├── LICENSE             # MIT License
└── README.md           # Documentation
```

## Data Availability

- The Marmousi2 model used for the full-scale synthetic benchmarks is publicly available from the Allied Geophysical Laboratories, University of Houston: https://www.agl.uh.edu/downloads/downloads.htm
- The industrial land 3D ultra-high-productivity vibroseis field dataset is proprietary and cannot be redistributed publicly.

## License

This software is released under the [MIT License](LICENSE).

## Contact

For questions or inquiries, please contact:
- **Yingming Qu** (Corresponding Author): `quyingming@upc.edu.cn`
- State Key Laboratory of Deep Oil and Gas, China University of Petroleum (East China), Qingdao 266580, P.R. China
