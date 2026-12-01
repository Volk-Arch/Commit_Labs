"""Нативный 10D кристаллический ромб-DAG на Z[τ]¹⁰ при канонической плотности ρ* = τ⁻³."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy import sparse

from goldlab.instruments.closed import mink
from goldlab.world.core import RHO_STAR, TAU, crystal, r_for_density


class CausalDAG:
    """Разреженный причинный DAG с полными полярными операторами событий V = A B†."""

    def __init__(self, X: np.ndarray, W: np.ndarray, m0: float = 2.0, block: int = 128):
        order = np.lexsort((X[:, 1], X[:, 0]))
        self.X = np.asarray(X[order], dtype=float)
        self.W = np.asarray(W[order], dtype=float)
        self.n = len(self.X)
        self.dim = self.X.shape[1]
        self.m0 = float(m0)

        self.R = self._precedes(block)
        R_int = self.R.astype(np.int32)
        R2 = (R_int @ R_int).tocsr()
        links = self.R.copy().tocsr()
        if R2.nnz:
            R2_bool = sparse.csr_matrix(
                (np.ones(R2.nnz, dtype=bool), R2.indices, R2.indptr),
                shape=self.R.shape,
            )
            links = links - links.multiply(R2_bool)
            links.eliminate_zeros()

        I, J = links.nonzero()
        self.edges: List[Tuple[int, int]] = list(zip(I.tolist(), J.tolist()))
        self.E = len(self.edges)
        self.d = self.X[J] - self.X[I] if self.E else np.zeros((0, self.dim))

        ein: List[List[int]] = [[] for _ in range(self.n)]
        eout: List[List[int]] = [[] for _ in range(self.n)]
        for e, (a, b) in enumerate(self.edges):
            eout[a].append(e)
            ein[b].append(e)

        self.legs: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for k in range(self.n):
            li = np.array(ein[k], dtype=int)
            lo = np.array(eout[k], dtype=int)
            if len(li) and len(lo):
                K = np.exp(-mink(self.d[lo][:, None, :], self.d[li][None, :, :]) / self.m0)
                A, sv, Bt = np.linalg.svd(K, full_matrices=False)
                keep = sv > 1e-9 * sv.max()
                Vm = A[:, keep] @ Bt[keep]
            else:
                Vm = np.zeros((len(lo), len(li)), dtype=float)
            self.legs.append((li, lo, Vm))

    def _precedes(self, block: int) -> sparse.csr_matrix:
        rows, cols = [], []
        for start in range(0, self.n, block):
            d = self.X[None, :, :] - self.X[start : start + block, None, :]
            s2 = d[..., 0] ** 2 - np.sum(d[..., 1:] ** 2, axis=2)
            causal = (d[..., 0] > 0.0) & (s2 > 1e-12)
            ii, jj = np.nonzero(causal)
            rows.append(start + ii)
            cols.append(jj)
        I = np.concatenate(rows) if rows else np.empty(0, dtype=int)
        J = np.concatenate(cols) if cols else np.empty(0, dtype=int)
        return sparse.csr_matrix(
            (np.ones(len(I), dtype=bool), (I, J)),
            shape=(self.n, self.n),
            dtype=bool,
        )

    def run_edges(
        self,
        injections: Dict[int, np.ndarray],
        phases: Dict[int, float] | None = None,
        record: Sequence[int] = (),
    ) -> Tuple[np.ndarray, np.ndarray, Dict[int, np.ndarray]]:
        """Прямой прогон полных полярных событий через DAG с фазовыми пластинками на ногах."""
        phases = phases or {}
        rec_set = set(record)
        f = np.ones(self.E, dtype=complex)
        for edge, phi in phases.items():
            f[edge] = np.exp(1j * float(phi))

        ncols = len(next(iter(injections.values())))
        amp = np.zeros((self.E, ncols), dtype=complex)
        reservoir = np.zeros((self.n, ncols), dtype=float)
        snapshots: Dict[int, np.ndarray] = {}

        for k, (li, lo, V) in enumerate(self.legs):
            vin = amp[li] if len(li) else np.zeros((0, ncols), dtype=complex)
            vout = V @ vin if (len(li) and len(lo)) else np.zeros((len(lo), ncols), dtype=complex)
            reservoir[k] = (np.abs(vin) ** 2).sum(0) - (np.abs(vout) ** 2).sum(0)
            if k in injections and len(lo):
                vout = vout + np.outer(np.ones(len(lo)) / math.sqrt(len(lo)), injections[k])
            if len(lo):
                amp[lo] += vout * f[lo][:, None]
            if k in rec_set:
                snapshots[k] = amp.copy()

        return amp, reservoir, snapshots


@dataclass(frozen=True)
class DiamondLayer:
    """Один физический 2→2 ромб-узел кристалла с выровненными по (rail 0, rail 1) ногами."""
    node: int
    in_edges: Tuple[int, int]
    out_edges: Tuple[int, int]
    V: np.ndarray


def analytic_u2_phases(layers3: Sequence[DiamondLayer], U_target: np.ndarray) -> Dict[int, float]:
    """Замкнутый аналитический синтез фазовых пластинок на ногах 3-ромбового блока для любого U ∈ U(2)."""
    V0, V1, V2 = layers3[0].V, layers3[1].V, layers3[2].V
    t = min(1.0, max(0.0, float(abs(U_target[0, 0]))))

    m_target = float(abs(V2[0, 1])) if t < 0.5 else float(abs(V2[0, 0]))
    p = float(V1[0, 0] * V0[0, 0])
    q = float(V1[0, 1] * V0[1, 0])
    cos_a = float(np.clip((m_target ** 2 - p * p - q * q) / (2.0 * p * q), -1.0, 1.0))
    alpha = math.acos(cos_a)

    M = V1 @ np.diag([1.0, np.exp(1j * alpha)]) @ V0
    r = V2[0, 0] * M[0, 0]
    s = V2[0, 1] * M[1, 0]

    if 1.0 - t < 1e-14:
        beta = float(-(np.angle(s) - np.angle(r)))
    elif t < 1e-14:
        beta = float(math.pi - (np.angle(s) - np.angle(r)))
    else:
        cos_b = float(np.clip((t * t - abs(r) ** 2 - abs(s) ** 2) / (2.0 * abs(r) * abs(s)), -1.0, 1.0))
        beta = float(math.acos(cos_b) - (np.angle(s) - np.angle(r)))

    W = V2 @ np.diag([1.0, np.exp(1j * beta)]) @ M

    i0 = i1 = o0 = o1 = 0.0
    if t > 0.5:
        o0 = float(np.angle(U_target[0, 0] / W[0, 0]))
        if abs(U_target[0, 1]) > 1e-12:
            i1 = float(np.angle(U_target[0, 1] / (np.exp(1j * o0) * W[0, 1])))
        o1 = float(np.angle(U_target[1, 1] / (W[1, 1] * np.exp(1j * i1))))
    else:
        o0 = float(np.angle(U_target[0, 1] / W[0, 1]))
        o1 = float(np.angle(U_target[1, 0] / W[1, 0]))
        if abs(U_target[1, 1]) > 1e-12:
            i1 = float(np.angle(U_target[1, 1] / (np.exp(1j * o1) * W[1, 1])))
            o0 = float(np.angle(U_target[0, 1] / (W[0, 1] * np.exp(1j * i1))))
        elif abs(U_target[0, 0]) > 1e-12:
            i0 = float(np.angle(U_target[0, 0] / (np.exp(1j * o0) * W[0, 0])))
            o1 = float(np.angle(U_target[1, 0] / (W[1, 0] * np.exp(1j * i0))))

    return {
        layers3[0].in_edges[0]: i0,
        layers3[0].in_edges[1]: i1,
        layers3[0].out_edges[1]: alpha,
        layers3[1].out_edges[1]: beta,
        layers3[2].out_edges[0]: o0,
        layers3[2].out_edges[1]: o1,
    }


def _polar_2x2(X: np.ndarray, aL: int, aR: int, c: int, bL: int, bR: int, m0: float) -> np.ndarray:
    d_in = np.array([X[c] - X[aL], X[c] - X[aR]])
    d_out = np.array([X[bL] - X[c], X[bR] - X[c]])
    K = np.exp(-mink(d_out[:, None, :], d_in[None, :, :]) / m0)
    A, _, Bt = np.linalg.svd(K, full_matrices=False)
    return A @ Bt


def _block_is_universal(V0: np.ndarray, V1: np.ndarray, V2: np.ndarray, margin: float = 0.015) -> bool:
    a0 = abs(V1[0, 0] * V0[0, 0])
    b0 = abs(V1[0, 1] * V0[1, 0])
    lo_r, hi_r = abs(a0 - b0), a0 + b0
    v00, v01 = abs(V2[0, 0]), abs(V2[0, 1])
    return (lo_r + margin <= v00 <= hi_r - margin) and (lo_r + margin <= v01 <= hi_r - margin)


def _build_chain_nodes(
    X: np.ndarray,
    xL: float,
    xC: float,
    xR: float,
    n_gates: int,
    m0: float,
) -> Tuple[List[int], List[Tuple[float, float, float]]]:
    eL = sorted([k for k in range(len(X)) if abs(X[k, 1] - xL) < 1e-5], key=lambda k: X[k, 0])
    eC = sorted([k for k in range(len(X)) if abs(X[k, 1] - xC) < 1e-5], key=lambda k: X[k, 0])
    eR = sorted([k for k in range(len(X)) if abs(X[k, 1] - xR) < 1e-5], key=lambda k: X[k, 0])

    def prec(a: int, b: int) -> bool:
        d = X[b] - X[a]
        return bool(d[0] > 0.0 and (d[0] ** 2 - float(np.sum(d[1:] ** 2))) > 1e-9)

    def spacelike(a: int, b: int) -> bool:
        return (not prec(a, b)) and (not prec(b, a))

    def pick_diamond(aL: int, aR: int, target_mix: float, min_mix: float, max_look: int = 22):
        cs = [c for c in eC if prec(aL, c) and prec(aR, c)][:max_look]
        best = None
        for c in cs:
            for bL in [k for k in eL if prec(c, k)][:6]:
                for bR in [k for k in eR if prec(c, k)][:6]:
                    if spacelike(bL, bR):
                        V = _polar_2x2(X, aL, aR, c, bL, bR, m0)
                        mix = float(min(abs(V[0, 0]), abs(V[0, 1])))
                        if mix < min_mix:
                            continue
                        dt = max(X[bL, 0], X[bR, 0]) - min(X[aL, 0], X[aR, 0])
                        score = -abs(mix - target_mix) - 0.002 * dt
                        if best is None or score > best[0]:
                            best = (score, mix, c, bL, bR, V)
        return best

    aL = eL[0]
    aR_cands = [k for k in eR if spacelike(aL, k)]
    if not aR_cands:
        raise RuntimeError("No spacelike initial rail pair found")
    aR = aR_cands[0]
    chosen = [aL, aR]
    block_mixes: List[Tuple[float, float, float]] = []

    for g in range(n_gates):
        built = None
        curL, curR = aL, aR
        wait_nodes: List[int] = []
        for _ in range(10):
            s0 = pick_diamond(curL, curR, target_mix=0.38, min_mix=0.20)
            if s0 is None:
                break
            _, m0_v, c0, bL0, bR0, V0 = s0
            s1 = pick_diamond(bL0, bR0, target_mix=0.7071, min_mix=0.48)
            if s1 is not None:
                _, m1_v, c1, bL1, bR1, V1 = s1
                cs2 = [c for c in eC if prec(bL1, c) and prec(bR1, c)][:28]
                best2 = None
                for c2 in cs2:
                    for bL2 in [k for k in eL if prec(c2, k)][:6]:
                        for bR2 in [k for k in eR if prec(c2, k)][:6]:
                            if spacelike(bL2, bR2):
                                V2 = _polar_2x2(X, bL1, bR1, c2, bL2, bR2, m0)
                                if _block_is_universal(V0, V1, V2, margin=0.015):
                                    dt = max(X[bL2, 0], X[bR2, 0]) - min(X[bL1, 0], X[bR1, 0])
                                    mix2 = float(min(abs(V2[0, 0]), abs(V2[0, 1])))
                                    score = mix2 - 0.004 * dt
                                    if best2 is None or score > best2[0]:
                                        best2 = (score, mix2, c2, bL2, bR2, V2)
                if best2 is not None:
                    _, m2_v, c2, bL2, bR2, V2 = best2
                    built = (wait_nodes, c0, bL0, bR0, c1, bL1, bR1, c2, bL2, bR2, (m0_v, m1_v, m2_v))
                    break
            nextL = [k for k in eL if prec(curL, k)]
            nextR = [k for k in eR if prec(curR, k)]
            if nextL and nextR and spacelike(nextL[0], nextR[0]):
                curL, curR = nextL[0], nextR[0]
                wait_nodes.extend([curL, curR])
            else:
                break
        if built is None:
            raise RuntimeError(f"Failed to build universal 10D block #{g}")
        wn, c0, bL0, bR0, c1, bL1, bR1, c2, bL2, bR2, mixes = built
        for node in (*wn, c0, bL0, bR0, c1, bL1, bR1, c2, bL2, bR2):
            if node not in chosen:
                chosen.append(node)
        block_mixes.append(mixes)
        aL, aR = bL2, bR2

    return chosen, block_mixes


class CrystalQubitChain:
    """Нативная 10D цепочка из n_gates универсальных 3-ромбовых 1Q-блоков в одном причинном DAG."""

    def __init__(
        self,
        n_gates: int = 1,
        dim: int = 10,
        rho: float = RHO_STAR,
        m0: float = 2.0,
        xL: float = -1.0,
        xC: float = 0.0,
        xR: float = TAU,
        t_half: float | None = None,
    ):
        self.dim, self.rho, self.m0 = dim, float(rho), float(m0)
        self.n_gates = int(n_gates)
        self.xL, self.xC, self.xR = float(xL), float(xC), float(xR)

        t_span = float(t_half) if t_half is not None else max(22.0, 24.0 * n_gates + 25.0)
        r_win = r_for_density(self.rho, self.dim)
        box = [(-t_span, t_span), (-2.2, 2.2)] + [(-0.01, 0.01)] * (self.dim - 2)
        X, W = crystal(box, r_win, shadow=True)
        self.crystal_slice_events = len(X)
        self.window_radius = float(r_win)

        chosen, self.block_mixes = _build_chain_nodes(X, self.xL, self.xC, self.xR, self.n_gates, self.m0)
        ev = np.array(sorted(set(chosen)), dtype=int)
        self.dag = CausalDAG(X[ev], W[ev], m0=self.m0)

        for k, (li, lo, _) in enumerate(self.dag.legs):
            if len(li) > 0 and len(lo) > 0 and len(li) != len(lo):
                raise RuntimeError(f"Non-lossless node {k}: deg=({len(li)}->{len(lo)})")

        self.sources = sorted(
            [k for k, (li, lo, _) in enumerate(self.dag.legs) if len(li) == 0],
            key=lambda k: self.dag.X[k, 1],
        )
        self.sinks = sorted(
            [k for k, (li, lo, _) in enumerate(self.dag.legs) if len(lo) == 0],
            key=lambda k: self.dag.X[k, 1],
        )
        couplers = [k for k, (li, lo, _) in enumerate(self.dag.legs) if len(li) == 2 and len(lo) == 2]
        assert len(self.sources) == 2 and len(self.sinks) == 2 and len(couplers) == 3 * n_gates

        self.layers: List[DiamondLayer] = []
        for c in couplers:
            li, lo, V = self.dag.legs[c]
            pi = np.argsort([self.dag.X[self.dag.edges[e][0], 1] for e in li])
            po = np.argsort([self.dag.X[self.dag.edges[e][1], 1] for e in lo])
            self.layers.append(
                DiamondLayer(
                    c,
                    (int(li[pi[0]]), int(li[pi[1]])),
                    (int(lo[po[0]]), int(lo[po[1]])),
                    V[np.ix_(po, pi)].copy(),
                )
            )
        self.blocks = [self.layers[3 * g : 3 * g + 3] for g in range(n_gates)]

    def execute_unitary(self, gates: Sequence[np.ndarray]) -> Tuple[np.ndarray, float, float, Dict[int, float]]:
        """Прогоняет последовательность из n_gates матриц U(2) за ОДИН сквозной прогон 10D DAG."""
        if len(gates) != self.n_gates:
            raise ValueError(f"Expected {self.n_gates} gates, got {len(gates)}")
        phases: Dict[int, float] = {}
        for g, target in enumerate(gates):
            for edge, val in analytic_u2_phases(self.blocks[g], target).items():
                phases[edge] = phases.get(edge, 0.0) + val

        cols, max_leak = [], 0.0
        sink_set = set(self.sinks)
        for src in self.sources:
            _, res, snaps = self.dag.run_edges(
                {src: np.array([1.0 + 0j])}, phases=phases, record=self.sinks
            )
            leak = max(abs(float(res[k, 0])) for k in range(self.dag.n) if k not in sink_set)
            max_leak = max(max_leak, leak)
            cols.append(np.array([snaps[sk][self.dag.legs[sk][0][0], 0] for sk in self.sinks]))
        U = np.column_stack(cols)
        return U, float(np.max(np.abs(U.conj().T @ U - np.eye(2)))), max_leak, phases
