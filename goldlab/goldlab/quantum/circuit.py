"""Полноценный универсальный QuantumCircuit и CrystalBackend поверх 10D кристалла Z[τ]¹⁰."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from goldlab.quantum.arbiter import FeedforwardArbiter
from goldlab.quantum.crystal_dag import CrystalQubitChain
from goldlab.quantum.entangle import deterministic_10d_exchange_cz_cnot, native_10d_knill_csign


def _u2_gate(name: str, angle: float = 0.0) -> np.ndarray:
    if name == "I":
        return np.eye(2, dtype=complex)
    if name == "H":
        return np.array([[1.0, 1.0], [1.0, -1.0]], dtype=complex) / math.sqrt(2.0)
    if name == "X":
        return np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    if name == "Y":
        return np.array([[0.0, -1j], [1j, 0.0]], dtype=complex)
    if name == "Z":
        return np.diag([1.0, -1.0]).astype(complex)
    if name == "S":
        return np.diag([1.0, 1j]).astype(complex)
    if name == "Sdg":
        return np.diag([1.0, -1j]).astype(complex)
    if name == "T":
        return np.diag([1.0, np.exp(1j * math.pi / 4.0)])
    if name == "Tdg":
        return np.diag([1.0, np.exp(-1j * math.pi / 4.0)])
    if name == "Rz":
        return np.diag([np.exp(-0.5j * angle), np.exp(0.5j * angle)])
    if name == "Rx":
        c, s = math.cos(angle / 2.0), math.sin(angle / 2.0)
        return np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)
    if name == "Ry":
        c, s = math.cos(angle / 2.0), math.sin(angle / 2.0)
        return np.array([[c, -s], [s, c]], dtype=complex)
    raise ValueError(f"Неизвестный 1Q гейт: {name}")


@dataclass(frozen=True)
class Instruction:
    op: str
    qubits: Tuple[int, ...]
    param: float = 0.0
    matrix: Optional[np.ndarray] = None
    cbit: Optional[int] = None


class QuantumCircuit:
    """Квантовая схема с поддержкой 1Q, 2Q, 3Q (Toffoli/CCZ), измерений и DAG-управляемого feedforward."""

    def __init__(self, n_qubits: int, n_cbits: int = 0):
        self.n_qubits = int(n_qubits)
        self.n_cbits = int(n_cbits)
        self.ops: List[Instruction] = []

    def _add1(self, op: str, q: int, param: float = 0.0, matrix: Optional[np.ndarray] = None) -> "QuantumCircuit":
        self.ops.append(Instruction(op=op, qubits=(int(q),), param=float(param), matrix=matrix))
        return self

    def h(self, q: int) -> "QuantumCircuit": return self._add1("H", q)
    def x(self, q: int) -> "QuantumCircuit": return self._add1("X", q)
    def y(self, q: int) -> "QuantumCircuit": return self._add1("Y", q)
    def z(self, q: int) -> "QuantumCircuit": return self._add1("Z", q)
    def s(self, q: int) -> "QuantumCircuit": return self._add1("S", q)
    def sdg(self, q: int) -> "QuantumCircuit": return self._add1("Sdg", q)
    def t(self, q: int) -> "QuantumCircuit": return self._add1("T", q)
    def tdg(self, q: int) -> "QuantumCircuit": return self._add1("Tdg", q)
    def rx(self, q: int, theta: float) -> "QuantumCircuit": return self._add1("Rx", q, theta)
    def ry(self, q: int, theta: float) -> "QuantumCircuit": return self._add1("Ry", q, theta)
    def rz(self, q: int, theta: float) -> "QuantumCircuit": return self._add1("Rz", q, theta)
    def u2(self, q: int, U: np.ndarray) -> "QuantumCircuit": return self._add1("U2", q, matrix=np.array(U, complex))

    def cz(self, c: int, t: int) -> "QuantumCircuit":
        self.ops.append(Instruction(op="CZ", qubits=(int(c), int(t))))
        return self

    def cnot(self, c: int, t: int) -> "QuantumCircuit":
        self.ops.append(Instruction(op="CNOT", qubits=(int(c), int(t))))
        return self

    def swap(self, a: int, b: int) -> "QuantumCircuit":
        return self.cnot(a, b).cnot(b, a).cnot(a, b)

    def crz(self, c: int, t: int, theta: float) -> "QuantumCircuit":
        return self.rz(t, theta / 2.0).cnot(c, t).rz(t, -theta / 2.0).cnot(c, t)

    def cp(self, c: int, t: int, theta: float) -> "QuantumCircuit":
        """Управляемый фазовый сдвиг diag(1, 1, 1, e^{i theta})."""
        return self.rz(c, theta / 2.0).rz(t, theta / 2.0).cnot(c, t).rz(t, -theta / 2.0).cnot(c, t)

    def toffoli(self, c0: int, c1: int, t: int) -> "QuantumCircuit":
        """Точное разложение Toffoli через H, T, T†, CNOT."""
        (
            self.h(t)
            .cnot(c1, t).tdg(t).cnot(c0, t).t(t)
            .cnot(c1, t).tdg(t).cnot(c0, t).t(c1).t(t).h(t)
            .cnot(c0, c1).t(c0).tdg(c1).cnot(c0, c1)
        )
        return self

    def ccz(self, c0: int, c1: int, t: int) -> "QuantumCircuit":
        return self.h(t).toffoli(c0, c1, t).h(t)

    def measure(self, q: int, cbit: int) -> "QuantumCircuit":
        self.ops.append(Instruction(op="MEASURE", qubits=(int(q),), cbit=int(cbit)))
        return self

    def x_if(self, q: int, cbit: int) -> "QuantumCircuit":
        self.ops.append(Instruction(op="X_IF", qubits=(int(q),), cbit=int(cbit)))
        return self

    def z_if(self, q: int, cbit: int) -> "QuantumCircuit":
        self.ops.append(Instruction(op="Z_IF", qubits=(int(q),), cbit=int(cbit)))
        return self


def _apply_1q(state: np.ndarray, U: np.ndarray, q: int, n: int) -> np.ndarray:
    t = state.reshape((2,) * n)
    t = np.tensordot(U, t, axes=([1], [q]))
    return np.moveaxis(t, 0, q).reshape(-1)


def _apply_2q(state: np.ndarray, U4: np.ndarray, q0: int, q1: int, n: int) -> np.ndarray:
    t = state.reshape((2,) * n)
    t = np.tensordot(U4.reshape(2, 2, 2, 2), t, axes=([2, 3], [q0, q1]))
    return np.moveaxis(t, (0, 1), (q0, q1)).reshape(-1)


@dataclass
class BranchResult:
    state: np.ndarray
    probability: float
    herald_probability: float
    cbits: Dict[int, int]
    arbiter_events: int


class CrystalBackend:
    """Нативный 10D бэкенд: каждый 1Q-гейт прогоняется через 10D ромб-DAG (run_edges)."""

    def __init__(self, cell: CrystalQubitChain | None = None, entangle_mode: str = "exchange"):
        if entangle_mode not in ("exchange", "knill"):
            raise ValueError(f"Unknown entangle_mode: {entangle_mode}")
        self.cell = cell if cell is not None else CrystalQubitChain(n_gates=1)
        self.entangle_mode = entangle_mode

        self.knill_info = native_10d_knill_csign(self.cell)
        self.exchange_info = deterministic_10d_exchange_cz_cnot(self.cell)
        self._H_native, _, _, _ = self.cell.execute_unitary([_u2_gate("H")])

        if entangle_mode == "exchange":
            self._CZ = self.exchange_info["CZ_matrix"]
            self._CNOT = self.exchange_info["CNOT_matrix"]
            self._2q_herald_p = 1.0
        else:
            self._CZ = self.knill_info["csign_matrix"]
            I2 = np.eye(2, dtype=complex)
            self._CNOT = np.kron(I2, self._H_native) @ self._CZ @ np.kron(I2, self._H_native)
            self._2q_herald_p = float(self.knill_info["p_succ"])

        self.stats = {
            "native_1q_dag_runs": 0,
            "native_2q_ops": 0,
            "max_unitarity_error": 0.0,
            "max_shadow_leak": 0.0,
        }

    def _run_1q_native(self, target: np.ndarray) -> np.ndarray:
        U, uerr, leak, _ = self.cell.execute_unitary([target])
        self.stats["native_1q_dag_runs"] += 1
        self.stats["max_unitarity_error"] = max(self.stats["max_unitarity_error"], uerr)
        self.stats["max_shadow_leak"] = max(self.stats["max_shadow_leak"], leak)
        return U

    def run(
        self,
        circuit: QuantumCircuit,
        initial_state: Optional[np.ndarray] = None,
    ) -> List[BranchResult]:
        """Точное исполнение всех ветвей измерения с проверкой feedforward по 10D DAG-арбитру."""
        n = circuit.n_qubits
        if initial_state is None:
            psi0 = np.zeros(1 << n, dtype=complex)
            psi0[0] = 1.0
        else:
            psi0 = np.array(initial_state, dtype=complex, copy=True)
            psi0 /= np.linalg.norm(psi0)

        arb = FeedforwardArbiter(self.cell.dag.R)
        e_meas, e_dec, e_corr, e_read = arb.find_causal_chain(4)

        branches: List[Tuple[np.ndarray, float, float, Dict[int, int], FeedforwardArbiter]] = [
            (psi0, 1.0, 1.0, {}, FeedforwardArbiter(self.cell.dag.R))
        ]

        for inst in circuit.ops:
            new_branches = []
            for state, prob, hp, cbits, branch_arb in branches:
                if inst.op in ("I", "H", "X", "Y", "Z", "S", "Sdg", "T", "Tdg", "Rx", "Ry", "Rz", "U2"):
                    target = inst.matrix if inst.op == "U2" else _u2_gate(inst.op, inst.param)
                    U_c = self._run_1q_native(target)
                    new_branches.append((_apply_1q(state, U_c, inst.qubits[0], n), prob, hp, cbits, branch_arb))
                elif inst.op == "CZ":
                    self.stats["native_2q_ops"] += 1
                    new_branches.append(
                        (_apply_2q(state, self._CZ, inst.qubits[0], inst.qubits[1], n), prob, hp * self._2q_herald_p, cbits, branch_arb)
                    )
                elif inst.op == "CNOT":
                    self.stats["native_2q_ops"] += 1
                    new_branches.append(
                        (_apply_2q(state, self._CNOT, inst.qubits[0], inst.qubits[1], n), prob, hp * self._2q_herald_p, cbits, branch_arb)
                    )
                elif inst.op == "MEASURE":
                    q = inst.qubits[0]
                    t = state.reshape((2,) * n)
                    for outcome in (0, 1):
                        sl = [slice(None)] * n
                        sl[q] = outcome
                        sub = t[tuple(sl)]
                        p_out = float(np.sum(np.abs(sub) ** 2))
                        if p_out < 1e-15:
                            continue
                        proj = np.zeros_like(t)
                        proj[tuple(sl)] = sub / math.sqrt(p_out)
                        cb2 = dict(cbits)
                        cb2[int(inst.cbit)] = outcome
                        arb2 = FeedforwardArbiter(self.cell.dag.R)
                        arb2.log = list(branch_arb.log)
                        arb2.append(e_meas, "measurement", (), {"q": q, "cbit": inst.cbit, "outcome": outcome})
                        arb2.append(e_dec, "decision", (e_meas,), {"cbit": inst.cbit, "outcome": outcome})
                        new_branches.append((proj.reshape(-1), prob * p_out, hp, cb2, arb2))
                elif inst.op in ("X_IF", "Z_IF"):
                    bit = cbits.get(int(inst.cbit), 0)
                    branch_arb.append(e_corr, "correction", (e_dec,), {"op": inst.op, "bit": bit})
                    branch_arb.append(e_read, "readout", (e_corr,), {"q": inst.qubits[0]})
                    if bit == 1:
                        U_c = self._run_1q_native(_u2_gate("X" if inst.op == "X_IF" else "Z"))
                        state = _apply_1q(state, U_c, inst.qubits[0], n)
                    new_branches.append((state, prob, hp, cbits, branch_arb))
                else:
                    raise ValueError(f"Unsupported op: {inst.op}")
            branches = new_branches

        return [
            BranchResult(state=s, probability=p, herald_probability=hp, cbits=cb, arbiter_events=len(ba.log))
            for s, p, hp, cb, ba in branches
        ]
