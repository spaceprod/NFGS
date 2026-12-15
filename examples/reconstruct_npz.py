#!/usr/bin/env python3
"""Reconstruct a vector photospheric boundary stored as Bx/By/Bz, dx/dy/dz and Nz.

Choose the configuration with --profile only.
  observation (default): SHARP/HMI magnetograms. Mixed-precision vertical solve,
                         c0=1 weak-field regularization, lateral J_par taper, and
                         weighted fixed-point stop r_w < 5e-4 (at most 300 steps).
  benchmark            : analytic tests (TD, Low--Lou). Stops after 40 steps without
                         sigma_J improvement and returns the lowest-sigma_J state.
Zero-mode policies, calculation grid and the remaining settings are common to both.
"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, torch
from nfgs_solver import NFGSSolverGPU, resolve_profile
p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("boundary", type=Path)
p.add_argument("--output", type=Path, default=Path("reconstruction.npz"))
p.add_argument("--profile", choices=("observation", "benchmark"), default="observation")
p.add_argument("--rho", type=float, default=None, help="mixed bottom weight (default: profile, 0.5)")
p.add_argument("--device", default="auto")
p.add_argument("--max-iter", type=int, default=None, help="default: profile (300 / 3000)")
a = p.parse_args()
if a.rho is None:
    a.rho = resolve_profile(a.profile)["bottom_divergence_robin_weight"]
if not 0 <= a.rho <= 1:
    p.error("--rho must be in [0,1]")
with np.load(a.boundary) as d:
    bx, by, bz = (np.asarray(d[k]) for k in ["Bx", "By", "Bz"])
    ny, nx = bz.shape
    nz = int(d["Nz"])
    dx, dy, dz = (float(d[k]) for k in ["dx", "dy", "dz"])
device = (
    ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
)
solver = NFGSSolverGPU(
    nx, ny, nz, dx, dy, dz,
    device=device,
    profile=a.profile,
    bottom_divergence_robin_weight=a.rho,
)
solver.set_bottom_vector_boundary(
    bx, by, bz, zero_net_current=False, smooth_passes=0, ijzbcor=3
)
iterate_kwargs = {} if a.max_iter is None else {"max_iter": a.max_iter}
with torch.inference_mode():
    history = solver.iterate(init_mode="gs_cfcf", **iterate_kwargs)
a.output.parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(a.output, **solver.fields_to_numpy(crop_to_observed_fov=True))
a.output.with_suffix(".json").write_text(
    json.dumps(
        {
            "profile": a.profile,
            "rho": a.rho,
            "stop_mode": history.get("stop_mode"),
            "n_iters": history.get("n_iters"),
            "best_iter": history.get("best_iter"),
            "best_sigma": history.get("best_sigma"),
            "stop_reason": history.get("stop_reason"),
        },
        indent=2,
        default=float,
    )
    + "\n"
)
