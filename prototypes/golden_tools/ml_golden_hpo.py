"""Prototype 2: ML Hyperparameter Optimization (HPO) & 6D Integration with Golden R_d.

Compares Random Search, Grid Search, SciPy Sobol, and Roberts Golden R_d (x^(d+1) = x + 1) on:
  A) 6D oscillatory integration (Genz product-peak) — pure convergence rate test
  B) Real ML HPO: MLPClassifier (5 hyperparameters) on sklearn digits dataset (budget = 16 and 32 trials)
"""

from __future__ import annotations

import math
import time
import warnings
import numpy as np
from scipy.stats import qmc
from sklearn.datasets import load_digits
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from .raytrace_golden import golden_r_sequence


def _genz_6d_integral(pts: np.ndarray) -> float:
    """6D Genz corner-peak integrand with known exact value."""
    # f(x) = (1 + sum(a_i * x_i)) ^ -(d+1)  -> exact integral over [0,1]^d
    a = np.array([0.8, 0.6, 0.5, 0.4, 0.3, 0.2], dtype=np.float64)
    vals = (1.0 + pts @ a) ** -(len(a) + 1)
    return float(np.mean(vals))


def _exact_genz_6d() -> float:
    """Exact analytical integral of (1 + sum a_i x_i)^-(d+1) over [0,1]^d via inclusion-exclusion."""
    a = np.array([0.8, 0.6, 0.5, 0.4, 0.3, 0.2], dtype=np.float64)
    d = len(a)
    total = 0.0
    for mask in range(1 << d):
        bits = [(mask >> i) & 1 for i in range(d)]
        sign = (-1.0) ** (d - sum(bits))
        s = 1.0 + sum(a[i] for i in range(d) if bits[i])
        total += sign / s
    return total / (math.factorial(d) * float(np.prod(a)))


def bench_6d_integration() -> dict:
    exact = _exact_genz_6d()
    n_seeds = 40
    budgets = (64, 256, 1024)
    out = {}
    print("=== [2A] 6D Integration (Genz Corner-Peak, 40 random shifts) ===")
    for n in budgets:
        errs = {m: [] for m in ("random", "sobol", "golden_rd")}
        for s in range(n_seeds):
            rng = np.random.default_rng(1000 + s)
            # Random
            pr = rng.random((n, 6))
            errs["random"].append(abs(_genz_6d_integral(pr) - exact))
            # Scrambled Sobol
            ps = qmc.Sobol(d=6, scramble=True, seed=1000 + s).random(n)
            errs["sobol"].append(abs(_genz_6d_integral(ps) - exact))
            # Randomly shifted Golden R_6
            shift = rng.random(6)
            pg = golden_r_sequence(n, d=6, offset=shift)
            errs["golden_rd"].append(abs(_genz_6d_integral(pg) - exact))
        out[n] = {m: float(np.sqrt(np.mean(np.square(v)))) for m, v in errs.items()}
        r = out[n]
        print(
            f"  N={n:4d} | Random RMSE={r['random']:.2e} | Sobol RMSE={r['sobol']:.2e}"
            f" | Golden R_6 RMSE={r['golden_rd']:.2e} ({r['random']/max(r['golden_rd'],1e-15):.1f}x vs Random)"
        )
    return out


def _eval_mlp(u: np.ndarray, X: np.ndarray, y: np.ndarray, cv) -> float:
    """Map u in [0,1)^5 -> MLPClassifier hyperparameters and return 3-fold CV accuracy."""
    lr = 10.0 ** (-4.0 + 2.5 * u[0])          # [1e-4, 3.16e-2]
    alpha = 10.0 ** (-5.0 + 4.0 * u[1])       # [1e-5, 1e-1]
    h1 = int(round(24 + 104 * u[2]))          # [24, 128]
    h2 = int(round(16 + 80 * u[3]))           # [16, 96]
    momentum = 0.5 + 0.48 * u[4]              # [0.5, 0.98]
    clf = MLPClassifier(
        hidden_layer_sizes=(h1, h2),
        learning_rate_init=lr,
        alpha=alpha,
        solver="sgd",
        momentum=momentum,
        batch_size=64,
        max_iter=45,
        early_stopping=False,
        random_state=0,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        scores = cross_val_score(clf, X, y, cv=cv, n_jobs=1)
    return float(np.mean(scores))


def bench_ml_hpo() -> dict:
    """Real 5D HPO on sklearn digits (first 900 samples for fast multi-seed comparison)."""
    digits = load_digits()
    X = StandardScaler().fit_transform(digits.data[:900])
    y = digits.target[:900]
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=7)

    # Compare 32-trial HPO across 5 seeds + 2^5=32 Grid Search baseline
    n_trials = 32
    n_seeds = 5

    # Grid search: 2 points per dim (2^5 = 32)
    grid_1d = [0.25, 0.75]
    grid_pts = np.array(np.meshgrid(*([grid_1d] * 5))).T.reshape(-1, 5)
    grid_scores = [_eval_mlp(p, X, y, cv) for p in grid_pts]
    grid_best = float(max(grid_scores))

    best_at_16 = {m: [] for m in ("random", "sobol", "golden_rd")}
    best_at_32 = {m: [] for m in ("random", "sobol", "golden_rd")}

    t0 = time.perf_counter()
    for s in range(n_seeds):
        rng = np.random.default_rng(200 + s)
        seqs = {
            "random": rng.random((n_trials, 5)),
            "sobol": qmc.Sobol(d=5, scramble=True, seed=200 + s).random(n_trials),
            "golden_rd": golden_r_sequence(n_trials, d=5, offset=rng.random(5)),
        }
        for m, pts in seqs.items():
            sc = [_eval_mlp(p, X, y, cv) for p in pts]
            best_at_16[m].append(max(sc[:16]))
            best_at_32[m].append(max(sc))

    print(f"\n=== [2B] Real ML HPO: 5D MLPClassifier on sklearn digits (budget=32, {n_seeds} seeds, {time.perf_counter()-t0:.1f}s) ===")
    print(f"  Grid (2^5=32): best={grid_best:.4f}")
    summary = {"grid": grid_best}
    for m in ("random", "sobol", "golden_rd"):
        m16, s16 = float(np.mean(best_at_16[m])), float(np.std(best_at_16[m]))
        m32, s32 = float(np.mean(best_at_32[m])), float(np.std(best_at_32[m]))
        w32 = float(np.min(best_at_32[m]))
        summary[m] = {"mean_16": m16, "std_16": s16, "mean_32": m32, "std_32": s32, "worst_32": w32}
        print(f"  {m:9s} | @16: {m16:.4f} ± {s16:.4f} | @32: {m32:.4f} ± {s32:.4f} (worst={w32:.4f})")
    return summary


def run_benchmark() -> dict:
    r_int = bench_6d_integration()
    r_hpo = bench_ml_hpo()
    return {"integration_6d": r_int, "ml_hpo": r_hpo}


if __name__ == "__main__":
    run_benchmark()
