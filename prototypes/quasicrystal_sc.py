"""Поисковый прототип (отдельно от физического ядра): глубокая BdG-диагностика сверхпроводимости
на апериодическом золотом квазикристалле Z[τ]² против периодической квадратной решётки Z².

Измеряет:
  1. T_c^onset  — линеаризованный BdG (порог появления локальных куперовских пар);
  2. T_c^global — глобальная медианная щель Δ_med > 0.02 при участии PR > 0.45;
  3. Настоящий постоянный сверхток I_super(φ) и сверхтекучую жёсткость D_s(T) через
     калибровочно-инвариантный джозефсоновский фазовый твист (комплексный BdG);
  4. T_BKT — истинную 2D температуру Костерлица–Таулеса (D_s(T_BKT) = 2 T_BKT / π) и
     псевдощелевое окно T_BKT < T < T_onset.
"""
from __future__ import annotations

import math
import os
import sys
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "goldlab")))
from goldlab.world.core import TAU, crystal, numbers, r_for_density


def _build_lattices(n_side: int = 12) -> Dict[str, Tuple[np.ndarray, np.ndarray, List[Tuple[int, int, float]]]]:
    N = n_side * n_side
    pts_s = np.array([[ix - (n_side - 1) / 2.0, iy - (n_side - 1) / 2.0] for ix in range(n_side) for iy in range(n_side)], float)
    Hs = np.zeros((N, N))
    es_list: List[Tuple[int, int, float]] = []
    for ix in range(n_side):
        for iy in range(n_side):
            i = ix * n_side + iy
            if ix + 1 < n_side:
                j = (ix + 1) * n_side + iy
                Hs[i, j] = Hs[j, i] = -1.0
                es_list.append((i, j, -1.0))
            if iy + 1 < n_side:
                j = ix * n_side + iy + 1
                Hs[i, j] = Hs[j, i] = -1.0
                es_list.append((i, j, -1.0))
    es = np.linalg.eigvalsh(Hs)
    sc = 8.0 / (es[-1] - es[0])
    Hs *= sc
    es_list = [(i, j, t * sc) for i, j, t in es_list]

    r = r_for_density(1.0, 2)
    L_box = max(9.0, n_side * 0.78)
    X = crystal([(-L_box, L_box), (-L_box, L_box)], r)
    Xq = X[np.argsort(np.max(np.abs(X), axis=1))[:N]]
    tree = cKDTree(Xq)
    pairs = set()
    _, idxs = tree.query(Xq, k=5)
    for i in range(N):
        for j in idxs[i, 1:]:
            pairs.add((min(i, int(j)), max(i, int(j))))
    Hq = np.zeros((N, N))
    eq_list: List[Tuple[int, int, float]] = []
    for i, j in pairs:
        Hq[i, j] = Hq[j, i] = -1.0
        eq_list.append((i, j, -1.0))
    eq = np.linalg.eigvalsh(Hq)
    sc = 8.0 / (eq[-1] - eq[0])
    Hq *= sc
    eq_list = [(i, j, t * sc) for i, j, t in eq_list]

    c, _ = numbers(-L_box, L_box, -r, r)
    c = np.sort(c)[:n_side]
    c = c - c.mean()
    dc = np.diff(c)
    pts_f = np.array([[c[ix], c[iy]] for ix in range(n_side) for iy in range(n_side)], float)
    Hf = np.zeros((N, N))
    ef_list: List[Tuple[int, int, float]] = []
    for ix in range(n_side):
        for iy in range(n_side):
            i = ix * n_side + iy
            if ix + 1 < n_side:
                t = -(TAU if dc[ix] < 0.8 else 1.0)
                j = (ix + 1) * n_side + iy
                Hf[i, j] = Hf[j, i] = t
                ef_list.append((i, j, t))
            if iy + 1 < n_side:
                t = -(TAU if dc[iy] < 0.8 else 1.0)
                j = ix * n_side + iy + 1
                Hf[i, j] = Hf[j, i] = t
                ef_list.append((i, j, t))
    ef = np.linalg.eigvalsh(Hf)
    sc = 8.0 / (ef[-1] - ef[0])
    Hf *= sc
    ef_list = [(i, j, t * sc) for i, j, t in ef_list]

    return {"square_Z2": (Hs, pts_s, es_list), "golden_Ztau2": (Hq, Xq, eq_list), "fibonacci_2d": (Hf, pts_f, ef_list)}


def _chi_max_eig(E: np.ndarray, V: np.ndarray, mu: float, T: float) -> float:
    xi = E - mu
    x = np.clip(xi / (2.0 * T), -40.0, 40.0)
    th = np.tanh(x)
    denom = xi[:, None] + xi[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        ch = np.cosh(x)
        K = np.where(np.abs(denom) > 1e-10, (th[:, None] + th[None, :]) / (2.0 * denom), 1.0 / (4.0 * T * ch * ch))
    lk, uk = np.linalg.eigh(K)
    keep = np.abs(lk) > 1e-6 * max(float(np.max(np.abs(lk))), 1e-30)
    lk, uk = lk[keep], uk[:, keep]
    chi = np.zeros((V.shape[0], V.shape[0]))
    for a in range(len(lk)):
        A = (V * uk[:, a][None, :]) @ V.T
        chi += lk[a] * (A * A)
    return float(np.linalg.eigvalsh(chi)[-1])


def find_tc_onset(H: np.ndarray, mu: float, U: float) -> float:
    E, V = np.linalg.eigh(H)
    lo, hi = 0.002, 1.2
    if _chi_max_eig(E, V, mu, lo) < 1.0 / U:
        return 0.0
    for _ in range(13):
        mid = 0.5 * (lo + hi)
        if _chi_max_eig(E, V, mu, mid) > 1.0 / U:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def solve_bdg(H: np.ndarray, mu: float, U: float, T: float, n_iter: int = 65) -> Dict[str, Any]:
    N = H.shape[0]
    D = np.full(N, 0.15)
    H0 = H - mu * np.eye(N)
    for _ in range(n_iter):
        M = np.block([[H0, np.diag(D)], [np.diag(D), -H0]])
        E, V = np.linalg.eigh(M)
        pos = E > 0
        Ep = E[pos]
        u = V[:N, pos]
        v = V[N:, pos]
        D_new = U * np.sum(u * v * np.tanh(Ep / (2.0 * max(T, 1e-4)))[None, :], axis=1)
        if np.max(np.abs(D_new - D)) < 1e-4:
            D = D_new
            break
        D = 0.65 * D_new + 0.35 * D
    Da = np.abs(D)
    pr = float((Da.sum() ** 2) / max(N * (Da ** 2).sum(), 1e-30))
    return {"mean": float(Da.mean()), "median": float(np.median(Da)), "max": float(Da.max()), "pr": pr, "Delta": Da}


def find_tc_global(H: np.ndarray, mu: float, U: float) -> float:
    lo, hi = 0.01, 0.40
    for _ in range(9):
        mid = 0.5 * (lo + hi)
        r = solve_bdg(H, mu, U, mid, n_iter=70)
        if r["median"] > 0.02 and r["pr"] > 0.45:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def measure_supercurrent(
    H: np.ndarray,
    pts: np.ndarray,
    edges: List[Tuple[int, int, float]],
    mu: float,
    U: float,
    T: float,
    phi: float = 0.4,
    n_iter: int = 75,
) -> Dict[str, Any]:
    """Джозефсоновский фазовый твист: фаза Δ=0 слева, Δ=φ справа, свободная релаксация внутри, точный сверхток I_super."""
    N = H.shape[0]
    xs, ys = pts[:, 0], pts[:, 1]
    xmin, xmax = float(xs.min()), float(xs.max())
    Lx = max(xmax - xmin, 1e-6)
    Ly = max(float(ys.max() - ys.min()), 1e-6)
    left = xs <= xmin + 0.10 * Lx
    right = xs >= xmax - 0.10 * Lx
    D = 0.20 * np.exp(1j * phi * (xs - xmin) / Lx)
    H0 = H - mu * np.eye(N)
    for _ in range(n_iter):
        M = np.block([[H0, np.diag(D)], [np.diag(np.conj(D)), -H0]])
        E, V = np.linalg.eigh(M)
        pos = E > 0
        Ep = E[pos]
        u, v = V[:N, pos], V[N:, pos]
        D_new = U * np.sum(u * np.conj(v) * np.tanh(Ep / (2.0 * max(T, 1e-4)))[None, :], axis=1)
        D_new[left] = np.abs(D_new[left])
        D_new[right] = np.abs(D_new[right]) * np.exp(1j * phi)
        if np.max(np.abs(D_new - D)) < 1e-4:
            D = D_new
            break
        D = 0.65 * D_new + 0.35 * D

    M = np.block([[H0, np.diag(D)], [np.diag(np.conj(D)), -H0]])
    E, V = np.linalg.eigh(M)
    pos = E > 0
    Ep = E[pos]
    u, v = V[:N, pos], V[N:, pos]
    f = 1.0 / (1.0 + np.exp(np.clip(Ep / max(T, 1e-4), -50.0, 50.0)))
    rho = (np.conj(u) * f[None, :]) @ u.T + (v * (1.0 - f)[None, :]) @ np.conj(v).T
    xmid = 0.5 * (xmin + xmax)
    I_tot = 0.0
    for i, j, t in edges:
        if xs[i] < xmid <= xs[j]:
            I_tot += 4.0 * float(np.imag(t * rho[i, j]))
        elif xs[j] < xmid <= xs[i]:
            I_tot += 4.0 * float(np.imag(t * rho[j, i]))
    Ds = abs(I_tot) * (0.8 * Lx) / (Ly * 2.0 * phi)
    Da = np.abs(D)
    pr = float((Da.sum() ** 2) / max(N * (Da ** 2).sum(), 1e-30))
    return {"I_super": float(abs(I_tot)), "D_s": float(Ds), "Delta_med": float(np.median(Da)), "pr": pr, "Delta": Da}


def find_t_bkt(H: np.ndarray, pts: np.ndarray, edges: List[Tuple[int, int, float]], mu: float, U: float) -> Tuple[float, List[Dict[str, float]]]:
    """Температура Костерлица–Таулеса T_BKT: адаптивный скан пересечения D_s(T) = 2 T / π."""
    t_hi = max(0.08, min(0.28, 0.11 * U))
    Ts = [round(t_hi * frac, 4) for frac in (0.15, 0.35, 0.55, 0.72, 0.88, 1.05)]
    curve: List[Dict[str, float]] = []
    for T in Ts:
        m = measure_supercurrent(H, pts, edges, mu, U, T, n_iter=65)
        curve.append({"T": T, "D_s": round(m["D_s"], 5), "I_super": round(m["I_super"], 5),
                      "Delta_med": round(m["Delta_med"], 4), "bkt_line": round(2.0 * T / math.pi, 5)})
    t_bkt = 0.0
    for a, b in zip(curve[:-1], curve[1:]):
        fa = a["D_s"] - a["bkt_line"]
        fb = b["D_s"] - b["bkt_line"]
        if fa >= 0 and fb <= 0:
            t_bkt = a["T"] + (b["T"] - a["T"]) * fa / max(fa - fb, 1e-12)
            break
    return float(t_bkt), curve


def run_superconductor_study(U: float = 1.5, n_side: int = 12, include_josephson: bool = True) -> Dict[str, Any]:
    lats = _build_lattices(n_side=n_side)
    configs = [
        ("square_Z2", "Квадратная решётка Z² (БКШ)", 0.0),
        ("golden_Ztau2", "Золотой квазикристалл Z[τ]² (μ=+1.0)", 1.0),
        ("fibonacci_2d", "2D сетка Фибоначчи (t_S/t_L=τ)", 0.0),
    ]
    rows: List[Dict[str, Any]] = []
    for key, label, mu in configs:
        H, pts, edges = lats[key]
        tc_on = find_tc_onset(H, mu, U)
        tc_gl = find_tc_global(H, mu, U)
        low = solve_bdg(H, mu, U, T=0.04)
        t_bkt, curve = find_t_bkt(H, pts, edges, mu, U) if include_josephson else (0.0, [])
        ds0 = curve[0]["D_s"] if curve else 0.0
        rows.append({
            "key": key, "label": label, "mu": mu,
            "Tc_BKT": round(t_bkt, 4), "Tc_global": round(tc_gl, 4), "Tc_onset": round(tc_on, 4),
            "pseudogap_window": round(tc_on / max(t_bkt, 1e-6), 2) if t_bkt > 0 else round(tc_on / max(tc_gl, 1e-6), 2),
            "Ds_lowT": round(ds0, 4),
            "Delta_mean_lowT": round(low["mean"], 4), "Delta_median_lowT": round(low["median"], 4),
            "Delta_max_lowT": round(low["max"], 4), "coherence_PR": round(low["pr"], 3),
            "curve": curve, "pts": np.round(pts, 3).tolist(), "Delta_map": np.round(low["Delta"], 4).tolist(),
        })
    r_sq, r_q = rows[0], rows[1]
    return {
        "N": n_side * n_side, "bandwidth": 8.0, "U": U, "rows": rows,
        "enhancement_BKT": round(r_q["Tc_BKT"] / max(r_sq["Tc_BKT"], 1e-6), 2) if r_sq["Tc_BKT"] > 0 else 0.0,
        "enhancement_global": round(r_q["Tc_global"] / max(r_sq["Tc_global"], 1e-6), 2),
        "enhancement_onset": round(r_q["Tc_onset"] / max(r_sq["Tc_onset"], 1e-6), 2),
        "honesty": (
            "Честный калибровочно-инвариантный BdG + джозефсоновский сверхток (U=1.5, W=8.0, N=144). "
            "Не является заявлением о 300 K сверхпроводнике: разделяет порог спаривания T_onset, "
            "глобальную щель T_global и истинную 2D фазовую жёсткость D_s(T) / T_BKT."
        ),
    }


if __name__ == "__main__":
    res = run_superconductor_study()
    print("=" * 98)
    print(f"  BdG + ДЖОЗЕФСОНОВСКИЙ СВЕРХТОК НА Z[τ]² vs Z² (N={res['N']}, W={res['bandwidth']}, U={res['U']})")
    print("=" * 98)
    for r in res["rows"]:
        print(
            f"  {r['label']:38s} | T_BKT={r['Tc_BKT']:.4f} | T_glob={r['Tc_global']:.4f} | T_onset={r['Tc_onset']:.4f} "
            f"| D_s(0)={r['Ds_lowT']:.4f} | PR={r['coherence_PR']:.3f}"
        )
    print("-" * 98)
    print(f"  Z[τ]² / Z²: T_BKT ×{res['enhancement_BKT']:.2f} | T_glob ×{res['enhancement_global']:.2f} | T_onset ×{res['enhancement_onset']:.2f}")
    print("  Граница:", res["honesty"])
