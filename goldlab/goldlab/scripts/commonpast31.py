"""§494 (б): оператор среза 3+1 из связей 4D-порядка: соседство двух событий среза — число общих событий в их прошлом на глубину δ (счёт порядка, изотропно, шар окна не дробит);
D_a(x, z) = K(x, z)·(z − x)_a / c, K — общее прошлое, c — так, чтобы D_a·(линейная функция) = 1 в среднем. H = Σ Γ_a (−i D_a) + β m. Меры — как в slicecount_31."""
import sys, math, time, numpy as np, scipy.sparse as sp
from scipy.spatial import cKDTree
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from goldlab.world.core import crystal, r_for_density
from goldlab.world.threads import gammas
from goldlab.world.mir import cheb, c_win
def build(C, delta, m, rho=1.0, kind='crystal', seed=1):
    r = r_for_density(rho, 4)
    if kind == 'crystal':
        X4 = crystal([(-delta - 1e-9, 1e-9)] + [(-C - delta, C + delta)] * 3, r)
    else:
        rs = np.random.default_rng(seed); vol = delta * (2 * C + 2 * delta) ** 3; n = rs.poisson(rho * vol); P = np.column_stack([rs.uniform(-delta, 0, n)] + [rs.uniform(-C - delta, C + delta, n) for _ in range(3)])
        ns = rs.poisson(rho * 0 + 1); X4 = None
    if kind == 'crystal':
        S = X4[np.abs(X4[:, 0]) < 1e-9][:, 1:]; S = S[(np.abs(S) <= C).all(1)]; P = X4[X4[:, 0] < -1e-9]
    else:   # посев: срез — случайные точки той же плотности, что срез кристалла (для сравнения шума)
        S = rs.uniform(-C, C, (int(round(0.6 * (2 * C) ** 3)), 3))
    tr = cKDTree(P[:, 1:]); rows, cols = [], []
    for i, x in enumerate(S):
        for j in tr.query_ball_point(x, delta):
            d = x - P[j, 1:]; dt = -P[j, 0]
            if dt * dt - d @ d > 1e-12: rows.append(i); cols.append(j)
    A = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(S), len(P))); K = (A @ A.T).tocoo()
    off = K.row != K.col; i, j, k = K.row[off], K.col[off], K.data[off]; D = S[j] - S[i]
    c = (k * D[:, 0] ** 2).sum() / len(S)                                                   # Σ_z K Δx² на событие ⇒ D_x(x) = 1
    G = gammas(4); N = len(S); H = sp.csr_matrix((4 * N, 4 * N), dtype=complex); Ds = []
    for a in range(3):
        Da = sp.csr_matrix((k * D[:, a] / c, (i, j)), shape=(N, N)); Ds.append(Da); H = H + sp.kron(-1j * Da, sp.csr_matrix(G[a]))
    H = H + sp.kron(sp.diags(np.full(N, m)), sp.csr_matrix(G[3])); H = ((H + H.conj().T) / 2).tocsr()
    return S, H, Ds, len(S) / (2 * C) ** 3, np.asarray(A.sum(1)).ravel()
def dos(H, S, C, m, rho_s, nr=6, deg=2000, rng=None, bands=((0.01, 0.12), (0.12, 0.27), (0.27, 0.45))):
    v = rng.normal(size=H.shape[0]) + 0j
    for _ in range(200): v = H @ (H @ v); v /= np.linalg.norm(v)
    R = 1.04 * float(np.linalg.norm(H @ v)); xi = np.exp(2j * np.pi * rng.random((H.shape[0], nr))); inner = np.repeat((np.abs(S) < C - 3.0).all(1), 4).astype(float)[:, None]; rows = []
    for a, b in bands:
        lo, hi = m + a, m + b; p = np.abs(cheb(lambda u: H @ u, R, c_win(R, lo, hi, deg), xi)) ** 2
        free = 2 * (4 * math.pi / 3) * ((hi * hi - m * m) ** 1.5 - (lo * lo - m * m) ** 1.5) / (2 * math.pi) ** 3 / rho_s
        rows.append(((p * inner).sum() / nr / max(1.0, inner.sum() / 4)) / free)
    return R / 1.04, rows
def com(Ds, rng):
    u = rng.normal(size=Ds[0].shape[0]); a = Ds[0] @ (Ds[1] @ u); b = Ds[1] @ (Ds[0] @ u); return float(np.linalg.norm(a - b) / np.linalg.norm(a))
if __name__ == '__main__':
    C = float(sys.argv[1]); deltas = [float(x) for x in sys.argv[2].split(',')]; m = 0.3; rng = np.random.default_rng(3)
    for dl in deltas:
        t = time.time(); S, H, Ds, rs, npast = build(C, dl, m); Emax, rows = dos(H, S, C, m, rs, rng=rng)
        print('δ = %.2f: событий среза %d (плотность %.3f), прошлых связей на событие %.1f ± %.1f; [D_x, D_y]/D_xD_y = %.3f; |E|max %.2f; у щели к свободным: %s   %.0f с'
              % (dl, len(S), rs, npast.mean(), npast.std(), com(Ds, rng), Emax, ' '.join('%.2f' % x for x in rows), time.time() - t), flush=True)
