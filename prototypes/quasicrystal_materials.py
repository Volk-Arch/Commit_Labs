"""Три поисковых эксперимента по необычным материалам на золотом квазикристалле (изолировано в `prototypes/`):
  1. 3D-слоистый сверхпроводник Z[τ]² (AA-укладка vs фазонно-сдвинутая AB-укладка vs Z² бислой);
  2. 2D фотонная запрещённая щель (Z² vs Z[τ]² vs 10-кратный золотой Пенроуз vs случайный Пуассон);
  3. Топологический сверхпроводник класса D и майорановские нулевые моды на Z[τ]² (маркер Черна Бьянко–Ресты).
"""
from __future__ import annotations

import math, os, sys
from typing import Any, Dict, List

import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import eigsh
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "goldlab")))
from goldlab.world.core import TAU, crystal, r_for_density


# === 1. 3D-СЛОИСТЫЙ СВЕРХПРОВОДНИК (БИСЛОЙ AA / ФАЗОННЫЙ AB vs Z²) ===
def _build_bilayer(kind: str, n_side: int = 10, tz: float = 0.45):
    Nxy = n_side * n_side
    r = r_for_density(1.0, 2)

    def one_layer(shift=None, sq=False):
        if sq:
            pts = np.array([[ix - (n_side - 1) / 2.0, iy - (n_side - 1) / 2.0]
                            for ix in range(n_side) for iy in range(n_side)], float)
            H, ed = np.zeros((Nxy, Nxy)), []
            for ix in range(n_side):
                for iy in range(n_side):
                    i = ix * n_side + iy
                    if ix + 1 < n_side:
                        j = (ix + 1) * n_side + iy; H[i, j] = H[j, i] = -1.0; ed.append((i, j, -1.0))
                    if iy + 1 < n_side:
                        j = ix * n_side + iy + 1; H[i, j] = H[j, i] = -1.0; ed.append((i, j, -1.0))
            return H, pts, ed
        X = crystal([(-8.2, 8.2), (-8.2, 8.2)], r, shift=shift)
        Xq = X[np.argsort(np.max(np.abs(X), axis=1))[:Nxy]]
        _, idxs = cKDTree(Xq).query(Xq, k=5)
        pairs = {(min(i, int(j)), max(i, int(j))) for i in range(Nxy) for j in idxs[i, 1:]}
        H, ed = np.zeros((Nxy, Nxy)), []
        for i, j in pairs:
            H[i, j] = H[j, i] = -1.0; ed.append((i, j, -1.0))
        return H, Xq, ed

    if kind == "Z2_bilayer":
        H1, p1, e1 = one_layer(sq=True); H2, p2, e2 = H1.copy(), p1.copy(), list(e1)
    elif kind == "Ztau2_AA":
        H1, p1, e1 = one_layer(); H2, p2, e2 = H1.copy(), p1.copy(), list(e1)
    else:
        H1, p1, e1 = one_layer()
        H2, p2, e2 = one_layer(shift=np.array([0.42 * r, 0.31 * r]))

    N = 2 * Nxy
    H = np.zeros((N, N))
    H[:Nxy, :Nxy] = H1; H[Nxy:, Nxy:] = H2
    dists, idxs = cKDTree(p2).query(p1, k=2)
    for i in range(Nxy):
        for d, j in zip(dists[i], idxs[i]):
            w = -tz * math.exp(-d * d / 0.8) if kind == "Ztau2_phason_AB" else (-tz if d < 1e-6 else 0.0)
            if abs(w) > 1e-6:
                H[i, Nxy + int(j)] += w; H[Nxy + int(j), i] += w
    ev = np.linalg.eigvalsh(H)
    sc = 8.0 / (ev[-1] - ev[0])
    H *= sc
    pts = np.vstack([p1, p2])
    edges = [(i, j, t * sc) for i, j, t in e1] + [(Nxy + i, Nxy + j, t * sc) for i, j, t in e2]
    return H, pts, edges


def _bilayer_josephson(H, pts, edges, mu, U, T, phi=0.4, n_iter=60):
    N = H.shape[0]; xs, ys = pts[:, 0], pts[:, 1]
    xmin, xmax = float(xs.min()), float(xs.max()); Lx, Ly = xmax - xmin, float(ys.max() - ys.min())
    left, right = xs <= xmin + 0.12 * Lx, xs >= xmax - 0.12 * Lx
    D = 0.20 * np.exp(1j * phi * (xs - xmin) / Lx)
    H0 = H - mu * np.eye(N)
    for _ in range(n_iter):
        E, V = np.linalg.eigh(np.block([[H0, np.diag(D)], [np.diag(np.conj(D)), -H0]]))
        pos = E > 0; Ep = E[pos]; u, v = V[:N, pos], V[N:, pos]
        Dn = U * np.sum(u * np.conj(v) * np.tanh(Ep / (2.0 * max(T, 1e-4)))[None, :], axis=1)
        Dn[left] = np.abs(Dn[left]); Dn[right] = np.abs(Dn[right]) * np.exp(1j * phi)
        if np.max(np.abs(Dn - D)) < 1e-4:
            D = Dn; break
        D = 0.65 * Dn + 0.35 * D
    E, V = np.linalg.eigh(np.block([[H0, np.diag(D)], [np.diag(np.conj(D)), -H0]]))
    pos = E > 0; Ep = E[pos]; u, v = V[:N, pos], V[N:, pos]
    f = 1.0 / (1.0 + np.exp(np.clip(Ep / max(T, 1e-4), -50.0, 50.0)))
    rho = (np.conj(u) * f[None, :]) @ u.T + (v * (1.0 - f)[None, :]) @ np.conj(v).T
    xmid, I_tot = 0.5 * (xmin + xmax), 0.0
    for i, j, t in edges:
        if xs[i] < xmid <= xs[j]: I_tot += 4.0 * float(np.imag(t * rho[i, j]))
        elif xs[j] < xmid <= xs[i]: I_tot += 4.0 * float(np.imag(t * rho[j, i]))
    return float(abs(I_tot) * (0.76 * Lx) / (2.0 * Ly * 2.0 * phi)), float(np.median(np.abs(D)))


def run_exp1_bilayer(U: float = 1.5, tz: float = 0.45) -> Dict[str, Any]:
    Ts = [0.008, 0.016, 0.025, 0.038] if U <= 1.1 else ([0.06, 0.11, 0.15, 0.19] if U >= 2.0 else [0.04, 0.07, 0.095, 0.125])
    rows = []
    for kind, label, mu in (
        ("Z2_bilayer", "Z² бислой (БКШ контроль)", 0.0),
        ("Ztau2_AA", "Z[τ]² бислой (AA укладка)", 1.0),
        ("Ztau2_phason_AB", "Z[τ]² бислой (AB фазонный сдвиг)", 1.0),
    ):
        H, pts, ed = _build_bilayer(kind, n_side=10, tz=tz)
        curve = []
        for T in Ts:
            ds, dm = _bilayer_josephson(H, pts, ed, mu, U=U, T=T)
            curve.append({"T": T, "D_s": round(ds, 5), "Delta_med": round(dm, 4)})
        tbkt = 0.0
        for a, b in zip(curve[:-1], curve[1:]):
            f1, f2 = a["D_s"] - 2.0 * a["T"] / math.pi, b["D_s"] - 2.0 * b["T"] / math.pi
            if f1 >= 0 and f2 <= 0:
                tbkt = a["T"] + (b["T"] - a["T"]) * f1 / max(f1 - f2, 1e-12); break
        rows.append({"kind": kind, "label": label, "T_BKT": round(tbkt, 4),
                     "Ds_0": curve[0]["D_s"], "Delta_0": curve[0]["Delta_med"], "curve": curve})
    return {"U": U, "tz": tz, "rows": rows}



# === 2. 2D ФОТОННАЯ ЗАПРЕЩЁННАЯ ЩЕЛЬ (TM, Si ε=11.5) ===
def _penrose_10fold_rods(L: float, target_n: int) -> np.ndarray:
    """Классический 10-кратный золотой квазикристалл (пентасетка де Брёйна, поле Q(tau)),
    масштабированный ровно к той же средней плотности стержней, что Z[τ]² и Z²."""
    ang = np.array([2.0 * math.pi * k / 5.0 for k in range(5)])
    e_par = np.stack([np.cos(ang), np.sin(ang)], axis=1)
    gamma = np.array([0.13, 0.27, 0.41, 0.59, 0.73])
    pts = []
    K = 5
    for i in range(5):
        for j in range(i + 1, 5):
            M = np.array([[math.cos(ang[i]), math.sin(ang[i])],
                          [math.cos(ang[j]), math.sin(ang[j])]])
            if abs(M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0]) < 1e-6:
                continue
            Minv = np.linalg.inv(M)
            for ki in range(-K, K + 1):
                for kj in range(-K, K + 1):
                    x = Minv @ np.array([ki - gamma[i], kj - gamma[j]])
                    if abs(x[0]) > 4.5 or abs(x[1]) > 4.5:
                        continue
                    idx = np.floor(e_par @ x + gamma + 1e-9)
                    pts.append(idx @ e_par)
    P = np.array(pts, float)
    keep = []
    for p in P:
        if not keep or np.min(np.linalg.norm(np.array(keep) - p, axis=1)) > 1e-2:
            keep.append(p)
    P = np.array(keep, float)
    r_sort = np.sort(np.max(np.abs(P), axis=1))
    scale = (0.495 * L) / max(r_sort[min(target_n - 1, len(r_sort) - 1)], 1e-6)
    P = P * scale
    return P[(P[:, 0] >= -L / 2) & (P[:, 0] < L / 2) & (P[:, 1] >= -L / 2) & (P[:, 1] < L / 2)]


def run_exp2_photonic(L: float = 8.0, Ng: int = 64, R_rod: float = 0.22, eps_rod: float = 11.5) -> Dict[str, Any]:
    h = L / Ng
    xs = np.linspace(-L / 2, L / 2, Ng, endpoint=False)
    XX, YY = np.meshgrid(xs, xs, indexing="ij")
    r = r_for_density(1.0, 2)
    Xq = crystal([(-L / 2, L / 2), (-L / 2, L / 2)], r)
    Xq = Xq[(Xq[:, 0] >= -L / 2) & (Xq[:, 0] < L / 2) & (Xq[:, 1] >= -L / 2) & (Xq[:, 1] < L / 2)]
    N_rods = len(Xq)

    n_sq = int(round(math.sqrt(N_rods)))
    s1 = np.linspace(-L / 2, L / 2, n_sq, endpoint=False) + L / (2 * n_sq)
    Xs = np.array([[a, b] for a in s1 for b in s1])
    X10 = _penrose_10fold_rods(L, N_rods)
    Xp = np.random.default_rng(7).uniform(-L / 2, L / 2, size=(N_rods, 2))

    N2 = Ng * Ng
    rows_i, cols_i, vals = [], [], []
    inv_h2 = 1.0 / (h * h)
    for ix in range(Ng):
        for iy in range(Ng):
            i = ix * Ng + iy
            rows_i.append(i); cols_i.append(i); vals.append(4.0 * inv_h2)
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                j = ((ix + dx) % Ng) * Ng + ((iy + dy) % Ng)
                rows_i.append(i); cols_i.append(j); vals.append(-inv_h2)
    Lap = csr_matrix((vals, (rows_i, cols_i)), shape=(N2, N2))

    results = []
    ths = np.linspace(0, 2 * math.pi, 90, endpoint=False)
    ks = np.linspace(3.5, 9.5, 25)
    for nm, pts in (
        ("Квадрат Z²", Xs),
        ("Золотой Z[τ]² (прямоуг.)", Xq),
        ("10-кратный Пенроуз (Q(τ))", X10),
        ("Пуассон (случайный)", Xp),
    ):
        eps = np.ones((Ng, Ng), float)
        for rx, ry in pts:
            dx = np.abs(XX - rx); dx = np.minimum(dx, L - dx)
            dy = np.abs(YY - ry); dy = np.minimum(dy, L - dy)
            eps[dx * dx + dy * dy <= R_rod * R_rod] = eps_rod
        fill = float(np.mean(eps > 1.5))
        inv_sq = diags(1.0 / np.sqrt(eps.ravel()))
        ev = eigsh(inv_sq @ Lap @ inv_sq, k=min(150, len(pts) * 3), sigma=-0.01, which="LM", return_eigenvectors=False)
        om = np.sqrt(np.maximum(np.sort(ev), 0.0)) / (2.0 * math.pi)
        best = (0.0, 0.0, 0.0, 0)
        for k in range(15, len(om) - 1):
            fm = 0.5 * (om[k + 1] + om[k])
            if fm > 0.15:
                rel = (om[k + 1] - om[k]) / fm
                if rel > best[0]:
                    best = (float(rel), float(om[k]), float(om[k + 1]), k + 1)
        peak_ring = (0.0, 0.0, 0)
        for k_r in ks:
            sv = np.array([abs(np.exp(1j * (pts[:, 0] * k_r * math.cos(th) + pts[:, 1] * k_r * math.sin(th))).sum()) ** 2
                           / len(pts) for th in ths])
            sm = float(sv.max())
            if sm > peak_ring[0]:
                n_peaks = int(sum(1 for m in range(len(sv)) if sv[m] >= 0.35 * sm
                                  and sv[m] >= sv[(m - 1) % len(sv)] and sv[m] > sv[(m + 1) % len(sv)]))
                peak_ring = (sm, float(np.std(sv) / max(np.mean(sv), 1e-9)), n_peaks)
        results.append({
            "label": nm, "n_rods": int(len(pts)), "fill": round(fill, 3),
            "gap_pct": round(best[0] * 100.0, 2), "f_low": round(best[1], 4), "f_high": round(best[2], 4),
            "band": best[3], "S_max": round(peak_ring[0], 2), "bragg_peaks": peak_ring[2],
            "angular_cv": round(peak_ring[1], 2),
        })
    return {"L": L, "Ng": Ng, "R_rod": R_rod, "eps_rod": eps_rod, "rows": results}


# === 3. ТОПОЛОГИЧЕСКИЙ СВЕРХПРОВОДНИК (КЛАСС D, CHIRAL p+ip) И МАЙОРАНА НА Z[τ]² ===
def _build_topo_disk(kind: str = "Ztau2", N: int = 300):
    if kind == "Z2":
        n = int(round(math.sqrt(N)))
        pts = np.array([[ix - (n - 1) / 2.0, iy - (n - 1) / 2.0] for ix in range(n) for iy in range(n)], float)
        pairs = sorted({(min(i, j), max(i, j)) for i, j in cKDTree(pts).query_pairs(1.65)})
        return pts, pairs
    r = r_for_density(1.0, 2)
    X = crystal([(-13.0, 13.0), (-13.0, 13.0)], r)
    Xq = X[np.argsort(np.linalg.norm(X, axis=1))[:N]]
    pairs = sorted({(min(i, j), max(i, j)) for i, j in cKDTree(Xq).query_pairs(1.65)})
    return Xq, pairs


def _solve_pip_classD(pts, pairs, mu: float = -1.5, Delta: float = 1.0, vortex: bool = False, disorder: float = 0.0):
    """Бесспиновый хиральный p+ip сверхпроводник (класс D, 2N x 2N BdG) с физическим экспоненциальным перекрытием."""
    N = len(pts)
    H0 = np.zeros((N, N), complex)
    Dm = np.zeros((N, N), complex)
    rng = np.random.default_rng(7)
    for i in range(N):
        H0[i, i] = -mu + (rng.uniform(-disorder, disorder) if disorder > 0 else 0.0)
    for i, j in pairs:
        d = pts[j] - pts[i]; dn = float(np.linalg.norm(d))
        w = math.exp(-(dn - 1.0))
        H0[i, j] -= w; H0[j, i] -= w
        e_th = complex(d[0], d[1]) / dn
        if vortex:
            xm, ym = 0.5 * (pts[i] + pts[j]); rm = math.hypot(xm, ym)
            vph = (complex(xm, ym) / max(rm, 1e-9)) * math.tanh(rm / 0.6)
        else:
            vph = 1.0
        Dm[i, j] += 0.5 * Delta * w * e_th * vph
        Dm[j, i] -= 0.5 * Delta * w * e_th * vph
    return np.linalg.eigh(np.block([[H0, Dm], [Dm.conj().T, -H0.conj()]]))


def _bianco_resta_chern_pip(pts, E, V) -> float:
    """Локальный маркер Черна Бьянко–Ресты C = (1/Area) sum_{r in bulk} [-4π Im Tr_r(P x Q y P)] без тора Бриллюэна."""
    N = len(pts)
    occ = V[:, E < 0]
    P = occ @ occ.conj().T
    Q = np.eye(2 * N, dtype=complex) - P
    x2 = np.concatenate([pts[:, 0], pts[:, 0]])
    y2 = np.concatenate([pts[:, 1], pts[:, 1]])
    M_diag = np.sum(((P * x2[None, :]) @ Q * y2[None, :]) * P.T, axis=1)
    c_site = np.array([float(-4.0 * math.pi * np.imag(M_diag[i] + M_diag[N + i])) for i in range(N)])
    rq = np.linalg.norm(pts, axis=1)
    R = 0.45 * float(rq.max())
    return float(np.sum(c_site[rq < R]) / (math.pi * R * R))


def run_exp3_topological(N: int = 300) -> Dict[str, Any]:
    rows = []
    for kind, label, mu, dis in (
        ("Z2",    "Z² контроль (топо, чистая)",         -1.5, 0.0),
        ("Z2",    "Z² контроль (топо, примеси W=1.5)",  -1.5, 1.5),
        ("Ztau2", "Z[τ]² (тривиальная, μ=-9.5)",        -9.5, 0.0),
        ("Ztau2", "Z[τ]² (топофаза, чистая, μ=-1.5)",   -1.5, 0.0),
        ("Ztau2", "Z[τ]² (топофаза, примеси W=1.5)",    -1.5, 1.5),
        ("Ztau2", "Z[τ]² (топофаза, предел W=3.0)",     -1.5, 3.0),
    ):
        pts, pairs = _build_topo_disk(kind, N=N)
        nn = len(pts); rq = np.linalg.norm(pts, axis=1)
        E, V = _solve_pip_classD(pts, pairs, mu=mu, Delta=1.0, vortex=False, disorder=dis)
        C_bulk = _bianco_resta_chern_pip(pts, E, V)
        pos0 = np.where(E >= 0)[0]
        psi_e = V[:, pos0[0]]
        edge_novtx = float(((np.abs(psi_e[:nn]) ** 2 + np.abs(psi_e[nn:]) ** 2)[rq > float(rq.max()) - 1.5]).sum())
        Ev, Vv = _solve_pip_classD(pts, pairs, mu=mu, Delta=1.0, vortex=True, disorder=dis)
        posv = np.where(Ev >= 0)[0]; i0, i1 = posv[0], posv[1]
        psi_p, psi_m = Vv[:, i0], Vv[:, i0 - 1]
        maj_core = max(
            float(((np.abs((psi_p + np.exp(1j * a) * psi_m) / math.sqrt(2))[:nn] ** 2
                    + np.abs((psi_p + np.exp(1j * a) * psi_m) / math.sqrt(2))[nn:] ** 2)[rq < 2.5]).sum())
            for a in np.linspace(0, 2 * math.pi, 36, endpoint=False)
        )
        rows.append({
            "kind": kind, "label": label, "C_bulk": round(C_bulk, 3),
            "E_edge": round(float(E[pos0[0]]), 4), "edge_pct": round(edge_novtx * 100.0, 1),
            "E0_vortex": round(float(Ev[i0]), 6), "E1_next": round(float(Ev[i1]), 4),
            "majorana_core_pct": round(maj_core * 100.0, 1),
        })
    return {"N": N, "rows": rows}


if __name__ == "__main__":
    print("=== [1] 3D-СЛОИСТЫЙ СВЕРХПРОВОДНИК (БИСЛОЙ, N=200, W=8.0, U=1.5, tz=0.85) ===")
    for r in run_exp1_bilayer(U=1.5, tz=0.85)["rows"]:
        print(f"  {r['label']:34s} | T_BKT={r['T_BKT']:.4f} | Ds(0.04)={r['Ds_0']:.4f} | Δ(0.04)={r['Delta_0']:.3f}")
    print("\n=== [2] 2D ФОТОННАЯ ЗАПРЕЩЁННАЯ ЩЕЛЬ (TM, Si ε=11.5, Ng=64x64) ===")
    for r in run_exp2_photonic()["rows"]:
        print(f"  {r['label']:26s} | rods={r['n_rods']:2d} | fill={r['fill']:.3f} | GAP={r['gap_pct']:5.2f}% [{r['f_low']:.3f},{r['f_high']:.3f}] | Bragg peaks={r['bragg_peaks']:2d}, CV={r['angular_cv']:.2f}")
    print("\n=== [3] ТОПОЛОГИЧЕСКИЙ p+ip СВЕРХПРОВОДНИК И МАЙОРАНА НА Z[τ]² (N=300) ===")
    for r in run_exp3_topological()["rows"]:
        print(f"  {r['label']:34s} | Chern C={r['C_bulk']:+.3f} | E_edge={r['E_edge']:.4f} (edge={r['edge_pct']:4.1f}%) | Vortex E0={r['E0_vortex']:.6f} (E1={r['E1_next']:.4f}, Majorana core={r['majorana_core_pct']:4.1f}%)")

