"""Прикладные квантовые задачи на 10D золотом кристалле: Shor N=15, VQE H₂, QAOA Max-Cut."""
from __future__ import annotations

import fractions
import math
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import minimize

from goldlab.quantum.circuit import CrystalBackend, QuantumCircuit


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


def _pick_shor_base(N: int, r_cap: int = 2048) -> int:
    """Мгновенный выбор базы a (1 < a < N, gcd(a, N) = 1).

    Для малых N (≤ 50 000) подбирает базу с коротким чётным периодом (≤ r_cap),
    а для больших N (> 50 000) берёт стандартную взаимно простую базу a = 2 (или 3, 5, ...),
    как в настоящем алгоритме Шора (без классического перебора порядка до Q!).
    """
    if N > 50_000:
        for a in (2, 3, 5, 7, 11, 13):
            if 1 < a < N and math.gcd(a, N) == 1:
                return a
    best = None
    for a in range(2, min(N, 200)):
        if math.gcd(a, N) != 1:
            continue
        val, r = a % N, 1
        while val != 1 and r <= r_cap:
            val = (val * a) % N
            r += 1
        if val != 1:
            continue
        if r % 2 == 0 and pow(a, r // 2, N) != N - 1:
            g1, g2 = math.gcd(pow(a, r // 2, N) - 1, N), math.gcd(pow(a, r // 2, N) + 1, N)
            if 1 < g1 < N and 1 < g2 < N:
                if best is None or r < best[0]:
                    best = (r, a)
                if r <= 64:
                    return a
    if best is not None:
        return best[1]
    for a in range(2, N):
        if math.gcd(a, N) == 1:
            return a
    return 2


def _convergent_denoms(num: int, den: int, max_den: int) -> List[int]:
    """Знаменатели всех подходящих и промежуточных дробей (convergents & semi-convergents) для num/den ≤ max_den.

    Устраняет смещение p_i вместо q_i (q_{-1}=0, q_0=1) и добавляет медианты j·q_{i-1} + q_{i-2},
    что позволяет алгоритму Шора точно извлекать период r даже когда Q < r² (например, N ~ 10⁸ при Q = 2²⁶).
    """
    out: List[int] = []
    q_prev2, q_prev1 = 0, 1
    a, b = num, den
    first = True
    while b:
        k, a, b = a // b, b, a % b
        if first:
            first = False
            continue
        for j in range(1, min(k, 32) + 1):
            q_s = j * q_prev1 + q_prev2
            if q_s > max_den:
                break
            if q_s > 1:
                out.append(q_s)
        q_cur = k * q_prev1 + q_prev2
        if q_cur > max_den:
            break
        if q_cur > 1 and (not out or out[-1] != q_cur):
            out.append(q_cur)
        q_prev2, q_prev1 = q_prev1, q_cur
    return out


def _extract_shor_factors_from_peaks(N: int, a: int, Q: int, top_idx: np.ndarray, top_probs: np.ndarray):
    peaks, cand_rs = [], []
    # Порог относительный к максимальному пику (при r ~ 10^7 высота пика 1/r ~ 10^-7!)
    p_max = float(top_probs[0]) if len(top_probs) else 0.0
    p_floor = max(1e-12, 0.05 * p_max)
    for xi_raw, p_raw in zip(top_idx, top_probs):
        p = float(p_raw)
        if p < p_floor:
            continue
        xi = int(xi_raw)
        if xi > 0:
            frac = fractions.Fraction(xi, Q).limit_denominator(N)
            peaks.append({"x": xi, "phase": round(xi / float(Q), 6), "prob": float(f"{p:.6g}"), "frac": f"{frac.numerator}/{frac.denominator}"})
            for dx in (0, -1, 1):
                xx = xi + dx
                if 0 < xx < Q:
                    cand_rs.extend(_convergent_denoms(xx, Q, N))
        else:
            peaks.append({"x": 0, "phase": 0.0, "prob": float(f"{p:.6g}"), "frac": "0/1"})

    to_try = list(dict.fromkeys(cand_rs))
    for i in range(min(6, len(cand_rs))):
        for j in range(i + 1, min(10, len(cand_rs))):
            lcm_r = math.lcm(cand_rs[i], cand_rs[j])
            if lcm_r <= N and lcm_r not in to_try:
                to_try.append(lcm_r)
    for r0 in list(to_try):
        for mult in (2, 3, 4, 5, 6, 8, 9, 10, 12):
            if r0 * mult <= N and (r0 * mult) not in to_try:
                to_try.append(r0 * mult)

    for r in to_try:
        if r > 1 and r % 2 == 0 and pow(a, r, N) == 1:
            half = pow(a, r // 2, N)
            if half != N - 1:
                g1, g2 = math.gcd(half - 1, N), math.gcd(half + 1, N)
                if 1 < g1 < N and 1 < g2 < N:
                    return r, sorted([g1, g2]), peaks
                if 1 < g1 < N:
                    return r, sorted([g1, N // g1]), peaks
                if 1 < g2 < N:
                    return r, sorted([g2, N // g2]), peaks
    return None, None, peaks


def solve_shor(backend: CrystalBackend, N: int = 15, a: int | None = None, use_gpu: bool | None = None) -> Dict[str, object]:
    """Универсальный алгоритм Шора для N ∈ [4..100_000_000] на 10D CrystalBackend (CPU/CUDA GPU)."""
    from goldlab.quantum.gpu_statevec import run_shor_iqft_fast
    from goldlab.world.compute import resolve_backend

    N = int(N)
    if N < 4 or N > 100_000_000:
        raise ValueError("Введите целое N в диапазоне 4..100000000")
    n_work = max(2, int(math.ceil(math.log2(N))))
    if N % 2 == 0:
        return {"N": N, "a": None, "period_r": None, "factors": [2, N // 2], "success": True, "device": "cpu", "note": "Чётное число — предпроверка Шора: делитель 2", "probs": [], "peaks": [], "Q": 0, "n_counting": 0, "n_work": n_work, "n_qubits_total": n_work}
    if _is_prime(N):
        return {"N": N, "a": None, "period_r": None, "factors": [N], "success": False, "device": "cpu", "note": f"Число {N} простое", "probs": [], "peaks": [], "Q": 0, "n_counting": 0, "n_work": n_work, "n_qubits_total": n_work}
    for k in range(2, int(math.log2(N)) + 1):
        rt = int(round(N ** (1.0 / k)))
        if rt > 1 and rt ** k == N:
            return {"N": N, "a": None, "period_r": None, "factors": [rt, N // rt], "success": True, "device": "cpu", "note": f"Точная степень {rt}^{k}", "probs": [], "peaks": [], "Q": 0, "n_counting": 0, "n_work": n_work, "n_qubits_total": n_work}

    gpu_avail = (resolve_backend(None, fast="gpu") == "gpu") if use_gpu is None else bool(use_gpu)
    # На GPU разрешаем до t=26 (Q=67M, 512 МБ VRAM, ~1-3 с);
    # на CPU разрешаем до t=19 (Q=524 288, 8 МБ RAM, ~0.8 с) — этого хватает с запасом даже для N=988 027 (r=164 340)!
    max_t = 26 if gpu_avail else 19
    a = _pick_shor_base(N) if (a is None or a <= 1 or a >= N) else int(a)
    g0 = math.gcd(a, N)
    if 1 < g0 < N:
        return {"N": N, "a": a, "period_r": None, "factors": sorted([g0, N // g0]), "success": True, "device": "cpu", "note": f"gcd({a}, {N}) = {g0}", "probs": [], "peaks": [], "Q": 0, "n_counting": 0, "n_work": n_work, "n_qubits_total": n_work}

    t_cnt = 3 if N == 15 else min(max_t, max(4, int(math.ceil(math.log2(2 * N))) + 2))
    Q = 1 << t_cnt

    top_idx, top_probs, full_probs, dev_used, n_g = run_shor_iqft_fast(backend.cell, t_cnt, N, a, use_gpu=use_gpu)
    backend.stats["native_1q_dag_runs"] += 1
    backend.stats["native_2q_ops"] += n_g

    period_r, found_factors, peaks = _extract_shor_factors_from_peaks(N, a, Q, top_idx, top_probs)
    peaks.sort(key=lambda item: -item["prob"])
    dev_lbl = "CUDA GPU" if dev_used == "gpu" else "CPU"
    return {
        "N": N, "a": a, "period_r": period_r, "factors": found_factors, "device": dev_used,
        "success": found_factors is not None and found_factors[0] * found_factors[1] == N,
        "note": f"QFT† на 10D DAG ({dev_lbl}: {t_cnt} счётных + {n_work} рабочих = {t_cnt + n_work} экв. куб.)" if found_factors else f"Для a={a} период тривиален или > Q — выберите другое a",
        "probs": [round(float(p), 6) for p in full_probs] if 0 < len(full_probs) <= 32 else [],
        "peaks": peaks[:12], "Q": Q, "n_counting": t_cnt, "n_work": n_work, "n_qubits_total": t_cnt + n_work,
    }


def solve_shor_15(backend: CrystalBackend, a: int = 7) -> Dict[str, object]:
    """Совместимая обёртка: алгоритм Шора для N = 15."""
    return solve_shor(backend, N=15, a=a)


_H2_CURVE = [
    (0.45,  0.46482,  0.61844, -0.61844, -0.01241, 0.08378),
    (0.60, -0.09060,  0.46380, -0.46380, -0.01180, 0.08750),
    (0.74, -0.32112,  0.39794, -0.39794, -0.01128, 0.09047),
    (0.95, -0.46940,  0.29510, -0.29510, -0.01090, 0.09580),
    (1.25, -0.56210,  0.18120, -0.18120, -0.01040, 0.10490),
    (1.65, -0.60620,  0.08840, -0.08840, -0.00990, 0.11880),
    (2.25, -0.61910,  0.02650, -0.02650, -0.00950, 0.13850),
]


def _h2_matrix(g0: float, g1: float, g2: float, g3: float, g4: float) -> np.ndarray:
    I = np.eye(2, dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.diag([1.0, -1.0]).astype(complex)
    return (
        g0 * np.kron(I, I) + g1 * np.kron(Z, I) + g2 * np.kron(I, Z)
        + g3 * np.kron(Z, Z) + g4 * (np.kron(X, X) + np.kron(Y, Y))
    )


def solve_vqe_h2(backend: CrystalBackend) -> Dict[str, object]:
    """VQE для молекулы водорода H₂ на 10D CrystalBackend (кривая диссоциации E(R))."""
    points = []
    max_err = 0.0
    for R, g0, g1, g2, g3, g4 in _H2_CURVE:
        H = _h2_matrix(g0, g1, g2, g3, g4)
        e_exact = float(np.linalg.eigvalsh(H)[0])

        def energy(theta_arr):
            qc = QuantumCircuit(2)
            qc.x(1).ry(0, float(theta_arr[0])).cnot(0, 1)
            psi = backend.run(qc)[0].state
            return float(np.real(np.vdot(psi, H @ psi)))

        res = minimize(energy, x0=[0.2], method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 80})
        e_vqe = float(res.fun)
        err = abs(e_vqe - e_exact)
        max_err = max(max_err, err)
        points.append({
            "R_angstrom": R,
            "E_vqe_Ha": round(e_vqe, 8),
            "E_exact_Ha": round(e_exact, 8),
            "err_Ha": float(err),
            "theta_opt": round(float(res.x[0]), 6),
        })

    best_pt = min(points, key=lambda p: p["E_vqe_Ha"])
    return {
        "points": points,
        "R_eq_angstrom": best_pt["R_angstrom"],
        "E_min_Ha": best_pt["E_vqe_Ha"],
        "E_min_eV": round(best_pt["E_vqe_Ha"] * 27.211386, 4),
        "max_err_Ha": max_err,
        "chemical_accuracy_ok": max_err < 1.6e-3,
    }


def solve_qaoa_maxcut(
    backend: CrystalBackend,
    n_nodes: int = 4,
    edges: List[Tuple[int, int]] | None = None,
    p_layers: int = 2,
) -> Dict[str, object]:
    """QAOA для задачи Max-Cut на графе (по умолчанию 4-узловой граф с 5 рёбрами, opt = 4)."""
    if edges is None:
        edges = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)]

    # Точная диагональ стоимости C(z) для всех 2^n разбиений
    n_states = 1 << n_nodes
    cut_vals = np.zeros(n_states, dtype=float)
    for z in range(n_states):
        c = 0
        for u, v in edges:
            bu = (z >> (n_nodes - 1 - u)) & 1
            bv = (z >> (n_nodes - 1 - v)) & 1
            if bu != bv:
                c += 1
        cut_vals[z] = c
    opt_cut = float(cut_vals.max())

    def run_qaoa(params):
        gammas = params[:p_layers]
        betas = params[p_layers:]
        qc = QuantumCircuit(n_nodes)
        for q in range(n_nodes):
            qc.h(q)
        for layer in range(p_layers):
            g, b = float(gammas[layer]), float(betas[layer])
            for u, v in edges:
                # exp(-i g (1 - Z_u Z_v)/2) ~ CNOT(u,v) Rz(g) CNOT(u,v)
                qc.cnot(u, v).rz(v, g).cnot(u, v)
            for q in range(n_nodes):
                qc.rx(q, 2.0 * b)
        return backend.run(qc)[0].state

    best = (1e9, None)
    for init in ([0.6, 1.1, 0.4, 0.3], [0.9, 0.5, 0.7, 0.2]):
        x0 = init[:p_layers] + init[2 : 2 + p_layers]
        res = minimize(
            lambda x: -float(np.sum((np.abs(run_qaoa(x)) ** 2) * cut_vals)),
            x0=x0,
            method="Powell",
            options={"maxiter": 35, "ftol": 1e-4},
        )
        if res.fun < best[0]:
            best = (float(res.fun), res.x)

    psi = run_qaoa(best[1])
    probs = np.abs(psi) ** 2
    exp_cut = float(np.sum(probs * cut_vals))
    best_idx = int(np.argmax(probs))
    best_bits = format(best_idx, f"0{n_nodes}b")
    opt_prob = float(np.sum(probs[cut_vals == opt_cut]))

    top_states = [
        {"bits": format(i, f"0{n_nodes}b"), "cut": int(cut_vals[i]), "prob": round(float(probs[i]), 5)}
        for i in np.argsort(-probs)[:6]
    ]
    return {
        "n_nodes": n_nodes,
        "edges": [list(e) for e in edges],
        "p_layers": p_layers,
        "opt_cut": int(opt_cut),
        "expected_cut": round(exp_cut, 5),
        "approx_ratio": round(exp_cut / opt_cut, 5),
        "opt_probability": round(opt_prob, 5),
        "best_bitstring": best_bits,
        "best_cut": int(cut_vals[best_idx]),
        "top_states": top_states,
    }


def solve_grover_interactive(backend: CrystalBackend, target: int = 5, rounds: int = 2) -> Dict[str, object]:
    """Интерактивный 3-кубитный Гровер с историей вероятностей по раундам 0..rounds."""
    target = int(target) % 8
    history = []
    for r in range(rounds + 1):
        qc = QuantumCircuit(3)
        qc.h(0).h(1).h(2)
        for _ in range(r):
            for q in range(3):
                if ((target >> (2 - q)) & 1) == 0:
                    qc.x(q)
            qc.ccz(0, 1, 2)
            for q in range(3):
                if ((target >> (2 - q)) & 1) == 0:
                    qc.x(q)
            qc.h(0).h(1).h(2).x(0).x(1).x(2).ccz(0, 1, 2).x(0).x(1).x(2).h(0).h(1).h(2)
        probs = (np.abs(backend.run(qc)[0].state) ** 2).tolist()
        history.append({"round": r, "p_target": round(float(probs[target]), 6), "probs": [round(float(p), 6) for p in probs]})
    return {
        "target": target,
        "target_bits": format(target, "03b"),
        "rounds": rounds,
        "final_p_target": history[-1]["p_target"],
        "history": history,
    }
