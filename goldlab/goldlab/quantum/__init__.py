"""Квантовый компьютер на 10D золотом кристалле Z[τ]¹⁰ (ρ* = τ⁻³)."""
from goldlab.quantum.algorithms import (
    solve_bb84_qkd,
    solve_grover_interactive,
    solve_ising_trotter,
    solve_qaoa_maxcut,
    solve_qpe_phase,
    solve_shor,
    solve_shor_15,
    solve_vqe_h2,
)
from goldlab.quantum.arbiter import ArbiterEvent, CausalOrderError, FeedforwardArbiter
from goldlab.quantum.circuit import BranchResult, CrystalBackend, QuantumCircuit
from goldlab.quantum.crystal_dag import CausalDAG, CrystalQubitChain, DiamondLayer, analytic_u2_phases
from goldlab.quantum.entangle import (
    deterministic_10d_exchange_cz_cnot,
    hong_ou_mandel_10d,
    knill_u4_matrix,
    native_10d_knill_csign,
    permanent,
    reck_decompose,
)
from goldlab.quantum.qec import encode_513_statevectors, evaluate_513_readout_channel, lookup_decoder, syndrome
from goldlab.quantum.stabilizer import CliffordTableau, run_large_scale_3000q
from goldlab.quantum.crystal_factor import crystal_factor
from goldlab.quantum.wave_mesh import CrystalWaveMesh, solve_pure_crystal_wave_demo

__all__ = [
    "ArbiterEvent",
    "BranchResult",
    "CausalDAG",
    "CausalOrderError",
    "CliffordTableau",
    "CrystalBackend",
    "CrystalQubitChain",
    "CrystalWaveMesh",
    "DiamondLayer",
    "FeedforwardArbiter",
    "QuantumCircuit",
    "analytic_u2_phases",
    "crystal_factor",
    "deterministic_10d_exchange_cz_cnot",
    "encode_513_statevectors",
    "evaluate_513_readout_channel",
    "hong_ou_mandel_10d",
    "knill_u4_matrix",
    "lookup_decoder",
    "native_10d_knill_csign",
    "permanent",
    "reck_decompose",
    "run_large_scale_3000q",
    "solve_bb84_qkd",
    "solve_grover_interactive",
    "solve_ising_trotter",
    "solve_pure_crystal_wave_demo",
    "solve_qaoa_maxcut",
    "solve_qpe_phase",
    "solve_shor",
    "solve_shor_15",
    "solve_vqe_h2",
    "syndrome",
]

