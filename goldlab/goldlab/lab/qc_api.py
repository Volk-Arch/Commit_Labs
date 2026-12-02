"""API-слой 10D квантового компьютера для веб-студии Лаборатории τ (`/api/qc/...`)."""
from __future__ import annotations

import math
import threading
from typing import Any, Dict

import numpy as np

from goldlab.quantum import (
    CrystalBackend,
    CrystalQubitChain,
    QuantumCircuit,
    evaluate_513_readout_channel,
    hong_ou_mandel_10d,
    run_large_scale_3000q,
    solve_bb84_qkd,
    solve_grover_interactive,
    solve_ising_trotter,
    solve_pure_crystal_wave_demo,
    solve_qaoa_maxcut,
    solve_qpe_phase,
    solve_shor,
    solve_shor_15,
    solve_vqe_h2,
)

_LOCK = threading.Lock()
_CACHE: Dict[str, Any] = {}


def _get_backend() -> CrystalBackend:
    with _LOCK:
        if "backend" not in _CACHE:
            cell = CrystalQubitChain(n_gates=1)
            _CACHE["cell"] = cell
            _CACHE["backend"] = CrystalBackend(cell=cell, entangle_mode="exchange")
        return _CACHE["backend"]


# Паспорт честности использования 10D кристалла Z[τ]¹⁰ по каждой задаче вкладки «Квантовый ПК»:
#   tier = "pure_crystal"  -> 100% на реальном многорельсовом 10D DAG (0 statevector)
#   tier = "dag_gate"      -> каждый 1Q-гейт прогоняется через 10D DAG (11 событий), 2Q — обмен/Knill на 10D, состояние хранится в statevector 2^n
#   tier = "hybrid_fast"   -> 10D DAG калибрует гейт H (1 прогон), далее массовая ветвь / диффузор крутится на GPU/CPU statevector (есть классическая редукция y=1 у Шора!)
#   tier = "clifford_sim"  -> классическая стабилизаторная таблица uint64 (Готтесман–Книлль), кристалл не исполняется (только расчёт его ресурсной оценки)
TASK_HONESTY: Dict[str, Dict[str, str]] = {
    "wave_mesh": {
        "tier": "pure_crystal",
        "badge": "💎 100% 10D кристалл (0 statevector)",
        "detail": "Вся волна ψ_M идёт прямо по M рельсам реального 10D DAG Z[τ]¹⁰ (Clements) без классического statevector.",
    },
    "vqe_h2": {
        "tier": "dag_gate",
        "badge": "🔷 10D DAG-гейты + statevector",
        "detail": "Все 1Q-гейты (X, Ry) проходят через 10D ромб-DAG (11 событий), CNOT — из 10D обменной матрицы; вектор состояния 2² в RAM.",
    },
    "qaoa": {
        "tier": "dag_gate",
        "badge": "🔷 10D DAG-гейты + statevector",
        "detail": "Все 1Q-гейты (H, Rx, Rz) прогоняются через 10D ромб-DAG, CNOT — 10D exchange; состояние 2⁴ в RAM.",
    },
    "teleport": {
        "tier": "dag_gate",
        "badge": "🔷 10D DAG + причинный арбитр",
        "detail": "Все 1Q/2Q гейты с 10D DAG + реальная проверка причинного порядка feedforward по конусу 10D DAG (акаузальные связи блокируются).",
    },
    "ising": {
        "tier": "dag_gate",
        "badge": "🔷 10D DAG-гейты + statevector",
        "detail": "Каждый Троттер-шаг прогоняет Rx/Rz через 10D DAG и CNOT через 10D exchange; вектор 2^n в RAM.",
    },
    "bb84": {
        "tier": "dag_gate",
        "badge": "🔷 10D DAG-гейты (1-кубитные фотоны)",
        "detail": "Матрицы H и X получены прогоном реального 10D ромб-DAG и применяются к одиночным кубитам (2D амплитуды без экспоненциального statevector).",
    },
    "qpe": {
        "tier": "dag_gate",
        "badge": "🔷 10D DAG QFT† + оракул-фаза",
        "detail": "Все гейты H и QFT† идут через 10D DAG, но диагональная фаза оракула e^{2πiφx} наносится прямо на вектор 2^t.",
    },
    "grover": {
        "tier": "hybrid_fast",
        "badge": "🟡 n=3: 10D DAG · n>3: гибрид GPU/CPU",
        "detail": "При n=3 (≤4 раунда) — полная схема на 10D DAG; при n>3 10D DAG калибрует 1 гейт H, а оракул и диффузор (2|s⟩⟨s|−I) крутятся векторно на GPU/CPU.",
    },
    "shor": {
        "tier": "hybrid_fast",
        "badge": "🟡 Гибрид: 10D H + GPU QFT† (ветвь y=1)",
        "detail": "10D DAG даёт матрицу H, затем CUDA/CPU исполняет полный in-place QFT† по 2^t; однако ветвь оракула y=1 (шаг гребёнки a^x≡1) готовится классически — это ускоренный симулятор QFT†, а не квантовый взлом RSA.",
    },
    "scale": {
        "tier": "clifford_sim",
        "badge": "⚪ Симулятор Clifford (без 10D DAG)",
        "detail": "Классическая bit-packed uint64 таблица стабилизаторов (теорема Готтесмана–Книлля). 10D кристалл здесь НЕ исполняется — выводятся только его расчётные ресурсы.",
    },
    "qec": {
        "tier": "clifford_sim",
        "badge": "⚪ Аналитика QEC [[5,1,3]] (Pauli-канал)",
        "detail": "Точный перебор 1024 Pauli-строк и вероятностей синдрома для кода [[5,1,3]]; 10D кристалл задаёт модель деполяризации/считывания.",
    },
}


def info_json() -> Dict[str, Any]:
    """Топология 10D кристаллической ячейки (узлы, рёбра, углы смешивания, HOM, Knill, Exchange)."""
    b = _get_backend()
    c = b.cell
    nodes = [
        {
            "id": k,
            "t": round(float(c.dag.X[k, 0]), 4),
            "x": round(float(c.dag.X[k, 1]), 4),
            "deg_in": int(len(li)),
            "deg_out": int(len(lo)),
            "kind": "source" if len(li) == 0 else ("sink" if len(lo) == 0 else ("coupler" if len(li) == 2 else "rail")),
        }
        for k, (li, lo, _) in enumerate(c.dag.legs)
    ]
    edges = [{"id": e, "a": int(a), "b": int(b_idx)} for e, (a, b_idx) in enumerate(c.dag.edges)]
    from goldlab.quantum.gpu_statevec import hardware_limits
    hom = hong_ou_mandel_10d(c)
    kn = b.knill_info
    ex = b.exchange_info
    return {
        "dim": c.dim,
        "rho": c.rho,
        "window_radius": round(c.window_radius, 5),
        "slice_events": c.crystal_slice_events,
        "cell_events": c.dag.n,
        "cell_edges": c.dag.E,
        "stage_mixes": [round(m, 4) for m in c.block_mixes[0]],
        "nodes": nodes,
        "edges": edges,
        "hardware": hardware_limits(),
        "hom": hom,
        "knill": {
            "p_succ": kn["p_succ"],
            "csign_error": kn["csign_error"],
            "concurrence": kn["concurrence_on_plus_plus"],
        },
        "exchange": {
            "J_Ha": ex["J_exchange_Ha"],
            "CZ_error": ex["CZ_error"],
            "CNOT_error": ex["CNOT_error"],
            "concurrence": ex["bell_concurrence"],
        },
        "honesty": TASK_HONESTY,
        "stats": dict(b.stats),
    }


def run_task(body: Dict[str, Any]) -> Dict[str, Any]:
    """Единый диспетчер интерактивных задач вкладки «Квантовый ПК»."""
    b = _get_backend()
    task = str(body.get("task", "grover"))
    honesty = TASK_HONESTY.get(task, {})

    def _wrap(res_obj: Any) -> Dict[str, Any]:
        return {"task": task, "honesty": honesty, "result": res_obj, "stats": dict(b.stats)}

    if task == "grover":
        n_q = int(body.get("n_qubits", 3))
        target = int(body.get("target", 5))
        raw_r = body.get("rounds")
        rounds = None if (raw_r is None or str(raw_r).strip() in ("", "auto")) else int(raw_r)
        res = solve_grover_interactive(b, target=target, rounds=rounds, n_qubits=n_q)
        if n_q == 3 and (rounds is None or rounds <= 4):
            honesty = {
                "tier": "dag_gate",
                "badge": "🔷 10D DAG-гейты + statevector (n=3)",
                "detail": "Все гейты H, X, CCZ прогоняются через реальный 10D ромб-DAG; вектор 2³ в RAM.",
            }
        return _wrap(res)

    if task == "shor":
        N = int(body.get("N", 15))
        raw_a = body.get("a")
        a = None if (raw_a is None or str(raw_a).strip() in ("", "0", "auto")) else int(raw_a)
        raw_t = body.get("t_counting")
        t_cnt = None if (raw_t is None or str(raw_t).strip() in ("", "0", "auto")) else int(raw_t)
        res = solve_shor(b, N=N, a=a, t_counting=t_cnt)
        if res.get("oracle_mode") == "unitary_full":
            honesty = {
                "tier": "dag_gate",
                "badge": "🔷 10D DAG + честный 2-рег. оракул (0 подглядывания r)",
                "detail": "Полный 2-регистровый оракул |x⟩|1⟩→|x⟩|a^x mod N⟩, проективный замер y по Борну и полный QFT† (все H, CP, SWAP) через 10D ромб-DAG!",
            }
        return _wrap(res)

    if task == "vqe_h2":
        return _wrap(solve_vqe_h2(b))

    if task == "qaoa":
        p_layers = max(1, min(3, int(body.get("p_layers", 2))))
        return _wrap(solve_qaoa_maxcut(b, p_layers=p_layers))

    if task == "scale":
        from goldlab.quantum.gpu_statevec import hardware_limits
        lim = hardware_limits()
        n_q = max(10, min(int(lim["max_clifford_qubits"]), int(body.get("n_qubits", 10000))))
        seed = int(body.get("seed", 2026))
        return _wrap(run_large_scale_3000q(n_qubits=n_q, seed=seed))

    if task == "teleport":
        theta = float(body.get("theta", 1.15))
        phi = float(body.get("phi", 0.72))
        psi = np.array([math.cos(theta / 2.0), math.sin(theta / 2.0) * np.exp(1j * phi)], dtype=complex)
        init = np.kron(psi, np.array([1.0, 0.0, 0.0, 0.0], dtype=complex))
        qc = QuantumCircuit(3, 2)
        qc.h(1).cnot(1, 2).cnot(0, 1).h(0).measure(0, 0).measure(1, 1).x_if(2, 1).z_if(2, 0)
        branches = b.run(qc, initial_state=init)
        rows = []
        for br in branches:
            idx0 = (br.cbits[0] << 2) | (br.cbits[1] << 1)
            bob = br.state[idx0 : idx0 + 2]
            fid = float(abs(np.vdot(psi, bob)) ** 2)
            rows.append({
                "m0": br.cbits[0],
                "m1": br.cbits[1],
                "prob": round(br.probability, 6),
                "fidelity": round(fid, 12),
                "arbiter_events": br.arbiter_events,
                "correction": ("X " if br.cbits[1] else "") + ("Z" if br.cbits[0] else "") or "I",
            })
        return _wrap({
            "theta": theta,
            "phi": phi,
            "input_probs": [round(float(abs(psi[0]) ** 2), 6), round(float(abs(psi[1]) ** 2), 6)],
            "branches": rows,
            "min_fidelity": min(r["fidelity"] for r in rows),
        })

    if task == "bb84":
        n_bits = int(body.get("n_bits", 128))
        eve_rate = float(body.get("eve_rate", 0.0))
        seed = int(body.get("seed", 2026))
        return _wrap(solve_bb84_qkd(b, n_bits=n_bits, eve_rate=eve_rate, seed=seed))

    if task == "qpe":
        phase = float(body.get("phase", 0.3125))
        t_bits = int(body.get("t_bits", 8))
        return _wrap(solve_qpe_phase(b, true_phase=phase, t_bits=t_bits))

    if task == "ising":
        n_spins = int(body.get("n_spins", 4))
        h_field = float(body.get("h_field", 0.8))
        t_max = float(body.get("t_max", 2.5))
        steps = int(body.get("steps", 12))
        return _wrap(solve_ising_trotter(b, n_spins=n_spins, h_field=h_field, t_max=t_max, steps=steps))

    if task == "wave_mesh":
        n_modes = max(4, min(128, int(body.get("n_modes", 16))))
        target = int(body.get("target", n_modes - 1))
        raw_sn = body.get("shor_N")
        shor_N = None if (raw_sn is None or str(raw_sn).strip() in ("", "0", "auto")) else int(raw_sn)
        return _wrap(solve_pure_crystal_wave_demo(n_modes=n_modes, target=target, shor_N=shor_N))

    if task == "qec":
        p_data = float(body.get("p_data", 0.001))
        p_ro = float(body.get("p_readout", 0.001))
        return _wrap(evaluate_513_readout_channel(p_data=p_data, p_readout=p_ro, repeats_list=(1, 3, 5)))

    raise ValueError(f"Неизвестная квантовая задача: {task}")
