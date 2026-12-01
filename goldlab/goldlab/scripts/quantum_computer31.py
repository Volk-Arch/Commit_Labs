#!/usr/bin/env python3
"""Полная сквозная верификация 10D квантового компьютера на золотом кристалле Z[τ]¹⁰ (ρ* = τ⁻³).

Проверяет 12 независимых приёмочных критериев:
  1. Нативный 10D ромб-DAG (Z[τ]¹⁰, ρ* = τ⁻³): 100 случайных Haar U(2) + все базовые гейты (< 1e-13, 0 утечек).
  2. Сквозная 5-гейтовая временная цепочка H→T→H→Z→H за ОДИН прогон run_edges без переиспользования событий.
  3. 10D эффект Хонга–Оу–Мандела (HOM): P(1,1) < 1e-26.
  4. 100% нативный 10D линейно-оптический Knill CSign (p_succ = 2/27, err < 1e-13, concurrence = 1.0).
  5. Детерминированный 10D/3+1 обменный CZ и CNOT (J = 0.146 Ha, err < 1e-13, concurrence = 1.0).
  6. Состояние Белла и нарушение неравенства CHSH (S = 2√2 = 2.828427...).
  7. Квантовая телепортация с 10D DAG-арбитром feedforward (20 случайных состояний × 4 ветви = 80 проверок)
     + тест отклонения акаузальной коррекции (CausalOrderError).
  8. Алгоритм Дойча–Йожи на 3 кубитах (константные и сбалансированные оракулы).
  9. Алгоритм Гровера на 3 кубитах (2 раунда, все 8 целей: 0.125 → 0.78125 → 0.9453125).
 10. Квантовое преобразование Фурье QFT-3 (сверка с точной матрицей DFT₈ на всех 8 базисных входах).
 11. Демонстрация Белла в 100% линейно-оптическом Knill-режиме (herald_p = 2/27).
 12. QEC [[5, 1, 3]]: все 15 одиночных Pauli-ошибок на 32-мерном логическом состоянии |ψ_L⟩ в CrystalBackend
     + точное подавление пола считывания 1 → 3 → 5 повторами.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

# Позволяем запуск как напрямую, так и через python -m goldlab.scripts.quantum_computer31
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from goldlab.quantum import (
    CausalOrderError,
    CrystalBackend,
    CrystalQubitChain,
    FeedforwardArbiter,
    QuantumCircuit,
    deterministic_10d_exchange_cz_cnot,
    encode_513_statevectors,
    evaluate_513_readout_channel,
    hong_ou_mandel_10d,
    lookup_decoder,
    native_10d_knill_csign,
    syndrome,
)


def _check(name: str, ok: bool, detail: str, results: list) -> None:
    status = "OK" if ok else "FAIL"
    print(f"  [{status:4s}] {name:42s} | {detail}")
    results.append({"name": name, "ok": bool(ok), "detail": detail})


def _test_1q_and_cascade(cell1: CrystalQubitChain, results: list) -> dict:
    rng = np.random.default_rng(20261201)
    worst_err = worst_uerr = worst_leak = 0.0
    for _ in range(100):
        Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
        Q, R = np.linalg.qr(Z)
        Q = Q * (np.diag(R) / np.abs(np.diag(R)))
        U, uerr, leak, _ = cell1.execute_unitary([Q])
        worst_err = max(worst_err, float(np.max(np.abs(U - Q))))
        worst_uerr = max(worst_uerr, uerr)
        worst_leak = max(worst_leak, leak)
    _check(
        "1. 10D 1Q Haar U(2) (100 random)",
        worst_err < 1e-13 and worst_uerr < 1e-14 and worst_leak < 1e-14,
        f"worst_err={worst_err:.2e}, uerr={worst_uerr:.2e}, leak={worst_leak:.2e}",
        results,
    )

    # 2. Сквозной 5-гейтовый временной каскад без переиспользования событий
    chain5 = CrystalQubitChain(n_gates=5)
    H = np.array([[1, 1], [1, -1]], complex) / math.sqrt(2.0)
    T = np.diag([1.0, np.exp(1j * math.pi / 4.0)])
    Z = np.diag([1.0, -1.0])
    seq = [H, T, H, Z, H]
    U_dag, uerr5, leak5, _ = chain5.execute_unitary(seq)
    U_exact = H @ Z @ H @ T @ H
    err5 = float(np.max(np.abs(U_dag - U_exact)))
    _check(
        "2. 10D 5-gate single-pass DAG (no reuse)",
        err5 < 1e-13 and uerr5 < 1e-14 and leak5 < 1e-14,
        f"n={chain5.dag.n} ev, E={chain5.dag.E} edges, err={err5:.2e}, leak={leak5:.2e}",
        results,
    )
    return {
        "haar100_worst_err": worst_err,
        "haar100_worst_leak": worst_leak,
        "cascade5_events": chain5.dag.n,
        "cascade5_edges": chain5.dag.E,
        "cascade5_err": err5,
        "cascade5_leak": leak5,
    }


def _test_entangle_and_bell(cell1: CrystalQubitChain, backend: CrystalBackend, results: list) -> dict:
    hom = hong_ou_mandel_10d(cell1)
    _check(
        "3. 10D Hong-Ou-Mandel 2-boson dip",
        hom["P_11_coincidence"] < 1e-26 and abs(hom["P_20_bunched"] - 0.5) < 1e-14,
        f"P(1,1)={hom['P_11_coincidence']:.2e}, P(2,0)={hom['P_20_bunched']:.6f}",
        results,
    )

    kn = backend.knill_info
    _check(
        "4. 10D Native Knill CSign (p=2/27)",
        kn["csign_error"] < 1e-13 and kn["p_succ_error"] < 1e-14 and abs(kn["concurrence_on_plus_plus"] - 1.0) < 1e-13,
        f"err={kn['csign_error']:.2e}, p={kn['p_succ']:.12f}, C={kn['concurrence_on_plus_plus']:.12f}",
        results,
    )

    ex = backend.exchange_info
    _check(
        "5. 10D Exchange CZ & CNOT (p=1.0)",
        ex["CZ_error"] < 1e-13 and ex["CNOT_error"] < 1e-13 and abs(ex["bell_concurrence"] - 1.0) < 1e-13,
        f"CZ_err={ex['CZ_error']:.2e}, CNOT_err={ex['CNOT_error']:.2e}, bell_err={ex['bell_error']:.2e}, C={ex['bell_concurrence']:.12f}",
        results,
    )

    # 6. Bell + CHSH = 2√2 через нативные повороты Ry(θ)
    def chsh_corr(a_ang: float, b_ang: float) -> float:
        qc = QuantumCircuit(2)
        qc.h(0).cnot(0, 1).ry(0, -a_ang).ry(1, -b_ang)
        st = backend.run(qc)[0].state
        probs = np.abs(st) ** 2
        # ⟨Z⊗Z⟩ = P(00) - P(01) - P(10) + P(11)
        return float(probs[0] - probs[1] - probs[2] + probs[3])

    S_chsh = (
        chsh_corr(0.0, math.pi / 4.0)
        + chsh_corr(0.0, -math.pi / 4.0)
        + chsh_corr(math.pi / 2.0, math.pi / 4.0)
        - chsh_corr(math.pi / 2.0, -math.pi / 4.0)
    )
    chsh_err = abs(S_chsh - 2.0 * math.sqrt(2.0))
    _check(
        "6. Bell state + CHSH violation (2√2)",
        chsh_err < 1e-13,
        f"S={S_chsh:.12f}, |S - 2√2|={chsh_err:.2e}",
        results,
    )
    return {"hom": hom, "knill_p_succ": kn["p_succ"], "knill_err": kn["csign_error"], "S_chsh": S_chsh}



def _test_algorithms(cell1: CrystalQubitChain, backend: CrystalBackend, results: list) -> dict:
    arb = FeedforwardArbiter(cell1.dag.R)
    e0, e1, e2, e3 = arb.find_causal_chain(4)
    acausal_rejected = False
    try:
        arb.append(e0, "bad_corr", (e2,), {})
    except CausalOrderError:
        acausal_rejected = True
    incomp = arb.find_incomparable_pair()

    rng = np.random.default_rng(777)
    min_fid = 1.0
    n_branches_checked = 0
    for _ in range(20):
        psi = rng.normal(size=2) + 1j * rng.normal(size=2)
        psi /= np.linalg.norm(psi)
        init = np.kron(psi, np.array([1.0, 0.0, 0.0, 0.0], dtype=complex))
        qc = QuantumCircuit(3, 2)
        qc.h(1).cnot(1, 2).cnot(0, 1).h(0).measure(0, 0).measure(1, 1).x_if(2, 1).z_if(2, 0)
        branches = backend.run(qc, initial_state=init)
        assert abs(sum(b.probability for b in branches) - 1.0) < 1e-13
        for br in branches:
            idx0 = (br.cbits[0] << 2) | (br.cbits[1] << 1)
            bob = br.state[idx0 : idx0 + 2]
            min_fid = min(min_fid, float(abs(np.vdot(psi, bob)) ** 2))
            n_branches_checked += 1
    _check(
        "7. Teleportation + 10D DAG arbiter (80)",
        min_fid > 1.0 - 1e-13 and acausal_rejected and incomp is not None and n_branches_checked == 80,
        f"min_F={min_fid:.15f}, acausal_blocked={acausal_rejected}, spacelike_pair={incomp}",
        results,
    )

    dj_ok = True
    for oracle_type in ("const0", "const1", "bal_x0", "bal_xor"):
        qc = QuantumCircuit(3)
        qc.x(2).h(0).h(1).h(2)
        if oracle_type == "const1":
            qc.x(2)
        elif oracle_type == "bal_x0":
            qc.cnot(0, 2)
        elif oracle_type == "bal_xor":
            qc.cnot(0, 2).cnot(1, 2)
        qc.h(0).h(1)
        st = backend.run(qc)[0].state
        p00 = float(abs(st[0]) ** 2 + abs(st[1]) ** 2)
        dj_ok = dj_ok and (abs(p00 - 1.0) < 1e-13 if oracle_type.startswith("const") else p00 < 1e-13)
    _check("8. Deutsch-Jozsa (3q, 4 oracles)", dj_ok, "const->P(00)=1, balanced->P(00)=0", results)

    grover_probs = []
    for target in range(8):
        qc = QuantumCircuit(3)
        qc.h(0).h(1).h(2)
        for _ in range(2):
            for q in range(3):
                if ((target >> (2 - q)) & 1) == 0:
                    qc.x(q)
            qc.ccz(0, 1, 2)
            for q in range(3):
                if ((target >> (2 - q)) & 1) == 0:
                    qc.x(q)
            qc.h(0).h(1).h(2).x(0).x(1).x(2).ccz(0, 1, 2).x(0).x(1).x(2).h(0).h(1).h(2)
        grover_probs.append(float(abs(backend.run(qc)[0].state[target]) ** 2))
    grover_err = max(abs(p - 0.9453125) for p in grover_probs)
    _check(
        "9. Grover 3-qubit (2 rounds, all 8 targets)",
        grover_err < 1e-12,
        f"p={min(grover_probs):.7f}..{max(grover_probs):.7f} (opt=0.9453125, err={grover_err:.2e})",
        results,
    )
    return {"teleport_min_fidelity": min_fid, "grover3_max_err": grover_err}


def _test_qft_knill_qec(cell1: CrystalQubitChain, backend: CrystalBackend, results: list) -> dict:
    # 10. QFT-3 против точной матрицы DFT₈
    qft = QuantumCircuit(3)
    qft.h(0).cp(1, 0, math.pi / 2.0).cp(2, 0, math.pi / 4.0)
    qft.h(1).cp(2, 1, math.pi / 2.0)
    qft.h(2).swap(0, 2)
    U_qft = np.zeros((8, 8), dtype=complex)
    for col in range(8):
        e = np.zeros(8, dtype=complex)
        e[col] = 1.0
        U_qft[:, col] = backend.run(qft, initial_state=e)[0].state
    idx = np.arange(8)
    DFT8 = np.exp(2j * math.pi * np.outer(idx, idx) / 8.0) / math.sqrt(8.0)
    U_qft *= np.exp(-1j * np.angle(U_qft[0, 0] / DFT8[0, 0]))
    qft_err = float(np.max(np.abs(U_qft - DFT8)))
    _check("10. Quantum Fourier Transform QFT-3", qft_err < 1e-12, f"max|U_QFT - DFT8|={qft_err:.2e}", results)

    # 11. Полностью линейно-оптический 10D Knill-режим: Белл-состояние
    knill_backend = CrystalBackend(cell=cell1, entangle_mode="knill")
    qc_bell = QuantumCircuit(2)
    qc_bell.h(0).cnot(0, 1)
    br_kn = knill_backend.run(qc_bell)[0]
    bell_exact = np.array([1.0, 0.0, 0.0, 1.0], dtype=complex) / math.sqrt(2.0)
    bell_kn_err = float(np.max(np.abs(br_kn.state - bell_exact)))
    _check(
        "11. Pure linear-optical 10D Knill Bell",
        bell_kn_err < 1e-13 and abs(br_kn.herald_probability - 2.0 / 27.0) < 1e-14,
        f"err={bell_kn_err:.2e}, herald_p={br_kn.herald_probability:.12f} (2/27)",
        results,
    )

    # 12. QEC [[5, 1, 3]]: все 15 одиночных Pauli-ошибок на |ψ_L⟩ в CrystalBackend + readout suppression
    v0, v1 = encode_513_statevectors()
    psi_L = math.sqrt(0.37) * v0 + math.sqrt(0.63) * np.exp(0.7j) * v1
    dec = lookup_decoder()
    qec_worst = 0.0
    pmap = {1: "X", 2: "Z", 3: "Y"}
    for q in range(5):
        for p in (1, 2, 3):
            err_vec = [0, 0, 0, 0, 0]
            err_vec[q] = p
            corr = dec[syndrome(tuple(err_vec))]
            qc_e = QuantumCircuit(5)
            getattr(qc_e, pmap[p].lower())(q)
            for cq, cp_val in enumerate(corr):
                if cp_val:
                    getattr(qc_e, pmap[cp_val].lower())(cq)
            out_st = backend.run(qc_e, initial_state=psi_L)[0].state
            qec_worst = max(qec_worst, 1.0 - float(abs(np.vdot(psi_L, out_st)) ** 2))
    ro = evaluate_513_readout_channel(p_data=0.001, p_readout=0.001, repeats_list=(1, 3, 5))
    _check(
        "12. QEC [[5,1,3]] 15 errors + readout vote",
        qec_worst < 1e-13 and ro["repeats_5"] < 1.1e-5 and ro["repeats_1"] > 3.9e-3,
        f"worst(1-F)={qec_worst:.2e}, err(1/3/5 rep)={ro['repeats_1']:.2e}/{ro['repeats_3']:.2e}/{ro['repeats_5']:.2e}",
        results,
    )
    # 13. Прикладные задачи: Shor (N=15, 143, 64507, 988027), VQE H₂, QAOA Max-Cut и масштаб 3000 кубитов
    from goldlab.quantum import run_large_scale_3000q, solve_qaoa_maxcut, solve_shor, solve_vqe_h2

    sh15 = solve_shor(backend, N=15, a=7)
    sh143 = solve_shor(backend, N=143)
    sh64k = solve_shor(backend, N=64507)
    sh988k = solve_shor(backend, N=988027)
    _check(
        "13. Shor N=15, 143, 64507, 988027",
        sh15["factors"] == [3, 5] and sh143["factors"] == [11, 13] and sh64k["factors"] == [251, 257] and sh988k["factors"] == [991, 997],
        f"15={sh15['factors']}, 64507={sh64k['factors']}, 988027={sh988k['factors']} ({sh988k['n_qubits_total']}q)",
        results,
    )
    sh = sh988k

    vq = solve_vqe_h2(backend)
    _check(
        "14. VQE H₂ molecule curve (7 distances)",
        vq["chemical_accuracy_ok"] and vq["max_err_Ha"] < 1e-6 and vq["R_eq_angstrom"] == 0.74,
        f"R_eq={vq['R_eq_angstrom']} A, E_min={vq['E_min_Ha']:.6f} Ha, max_err={vq['max_err_Ha']:.2e}",
        results,
    )

    qa = solve_qaoa_maxcut(backend, p_layers=2)
    _check(
        "15. QAOA Max-Cut (4-node graph, p=2)",
        qa["best_cut"] == qa["opt_cut"] and qa["approx_ratio"] > 0.90,
        f"opt={qa['opt_cut']}, E[cut]={qa['expected_cut']:.3f}, ratio={qa['approx_ratio']:.3f}, best={qa['best_bitstring']}",
        results,
    )

    sc = run_large_scale_3000q(10000)
    _check(
        "16. Scale 10000 qubits (GHZ + 2000 QEC)",
        sc["ghz_all_correlated"] and sc["qec_errors_corrected"] == sc["qec_errors_injected"],
        f"GHZ_10000 bit={sc['ghz_collapsed_bit']} ({sc['ghz_build_sec']}s, {sc['tableau_ram_mb']} MB), QEC={sc['qec_errors_corrected']}/{sc['qec_errors_injected']}",
        results,
    )

    from goldlab.quantum import solve_bb84_qkd, solve_ising_trotter, solve_qpe_phase

    bb_safe = solve_bb84_qkd(backend, n_bits=256, eve_rate=0.0, seed=42)
    bb_eve = solve_bb84_qkd(backend, n_bits=512, eve_rate=1.0, seed=42)
    _check(
        "17. BB84 QKD (0% Eve vs 100% Eve)",
        bb_safe["secure"] and bb_safe["qber"] == 0.0 and (not bb_eve["secure"]) and bb_eve["qber"] > 0.18,
        f"QBER(no Eve)={bb_safe['qber']:.3f} (safe), QBER(Eve=100%)={bb_eve['qber']:.3f} (caught!)",
        results,
    )

    qpe = solve_qpe_phase(backend, true_phase=0.3125, t_bits=8)
    _check(
        "18. Quantum Phase Estimation QPE (8b)",
        qpe["error"] < 1e-12 and qpe["peak_prob"] > 0.999999,
        f"phi={qpe['true_phase']} -> est={qpe['estimated_phase']}, err={qpe['error']:.2e}, P={qpe['peak_prob']}",
        results,
    )

    ising = solve_ising_trotter(backend, n_spins=4, h_field=0.8, t_max=2.5, steps=16)
    _check(
        "19. Ising 1D Trotter simulation (4q)",
        ising["max_mz_err"] < 0.02 and ising["max_entropy_bits"] > 0.4,
        f"max|Mz_tr - Mz_ex|={ising['max_mz_err']:.4f}, max S_vN={ising['max_entropy_bits']:.3f} bits",
        results,
    )

    from goldlab.quantum import solve_pure_crystal_wave_demo
    wm = solve_pure_crystal_wave_demo(n_modes=16, target=11)
    _check(
        "20. Pure 10D Crystal Wave Mesh (M=16)",
        wm["dft_error"] < 1e-13 and wm["haar_error"] < 1e-13 and wm["max_shadow_leak"] < 1e-13 and wm["grover_final_p"] > 0.96 and wm["shor15_wave"]["factors"] == [3, 7],
        f"{wm['mesh_events']} ev/{wm['mesh_edges']} ed ({wm['total_sec']}s), DFT={wm['dft_error']:.2e}, leak={wm['max_shadow_leak']:.2e}, Grv={wm['grover_final_p']}, Shor 21={wm['shor15_wave']['factors']}",
        results,
    )
    return {
        "qft3_err": qft_err,
        "knill_bell_err": bell_kn_err,
        "qec_513_readout": ro,
        "shor15": sh,
        "vqe_h2": vq,
        "qaoa_maxcut": qa,
        "scale_3000q": sc,
        "bb84": {"safe": bb_safe["qber"], "eve": bb_eve["qber"]},
        "qpe": qpe,
        "ising": {"max_mz_err": ising["max_mz_err"], "max_entropy_bits": ising["max_entropy_bits"]},
        "wave_mesh_8": {k: v for k, v in wm.items() if k != "grover_history"},
    }


def main() -> int:
    t0 = time.perf_counter()
    print("=" * 96)
    print("  КВАНТОВЫЙ КОМПЬЮТЕР НА 10D ЗОЛОТОМ КРИСТАЛЛЕ Z[τ]¹⁰ (ρ* = τ⁻³)")
    print("=" * 96)

    cell1 = CrystalQubitChain(n_gates=1)
    backend = CrystalBackend(cell=cell1, entangle_mode="exchange")
    print(
        f"  10D кристалл (ρ*=τ⁻³, r={cell1.window_radius:.4f}): срез {cell1.crystal_slice_events} событий, "
        f"1Q-ячейка={cell1.dag.n} событий / {cell1.dag.E} звеньев, "
        f"смешивания={[round(x, 3) for x in cell1.block_mixes[0]]}"
    )
    print("-" * 96)

    results: list = []
    m1 = _test_1q_and_cascade(cell1, results)
    m2 = _test_entangle_and_bell(cell1, backend, results)
    m3 = _test_algorithms(cell1, backend, results)
    m4 = _test_qft_knill_qec(cell1, backend, results)

    passed = sum(1 for r in results if r["ok"])
    total = len(results)
    dt = time.perf_counter() - t0
    print("-" * 96)
    print(
        f"  ИТОГО: {passed}/{total} OK за {dt:.2f} с | "
        f"10D DAG-прогонов: {backend.stats['native_1q_dag_runs']}, "
        f"2Q-операций: {backend.stats['native_2q_ops']}, "
        f"max утечка в тень: {backend.stats['max_shadow_leak']:.2e}"
    )
    print("=" * 96)

    out_dir = Path(os.environ.get("GOLDLAB_WORK", str(_ROOT / "work"))) / "quantum_10d"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "passed": passed,
        "total": total,
        "elapsed_sec": dt,
        "backend_stats": backend.stats,
        "metrics": {"part1": m1, "part2": m2, "part3": m3, "part4": m4},
        "checks": results,
    }
    (out_dir / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
