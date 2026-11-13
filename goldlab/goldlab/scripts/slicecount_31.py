"""§489: общий счёт у нитей среза 3+1 — три правила счёта на одном срезе t = 0 (окно тени — шар) против решётки счёта (окно — куб, контроль).
(1) свой счёт у нити (как world.threads.order_op); (2) общий счёт оси — номер значения координаты в алфавите оси (у всех нитей оси один ряд, пропуски — где тень вне шара);
(3) свой счёт × плотность нити (шаг нити в единицах общего счёта). Меры: [D_x, D_y]/D_xD_y; состояний у щели к свободной частице в трёх полосах над m (середина среза).
Запуск: python slicecount_31.py C   (полуребро среза; C = 9 — 7233 события, ~8 мин)."""
import sys, math, time, numpy as np, scipy.sparse as sp
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from goldlab.world import core
from goldlab.world.threads import gammas, order_op
from goldlab.world.mir import cheb, c_win
def threads_by(X, a):
    oth = [b for b in range(X.shape[1]) if b != a]; key = {}
    for i, v in enumerate(np.round(X[:, oth], 9)): key.setdefault(tuple(v), []).append(i)
    return [np.array(sorted(g, key=lambda i: X[i, a])) for g in key.values() if len(g) > 1]
def op_global(X, mass, cube_alpha=None):
    """D_a — синк по ГЛОБАЛЬНОМУ номеру значения координаты в алфавите оси (общий счёт у всех нитей оси)"""
    G = gammas(4); d = 4; N = len(X); H = sp.csr_matrix((N * d, N * d), dtype=complex); Ds = []
    for a in range(3):
        alph = np.unique(np.round(X[:, a], 9)); n = np.searchsorted(alph, np.round(X[:, a], 9)); r, c, v = [], [], []
        for g in threads_by(X, a):
            i, j = np.meshgrid(g, g, indexing='ij'); ok = i != j; dn = n[i[ok]] - n[j[ok]]
            r.append(i[ok]); c.append(j[ok]); v.append((-1.0) ** dn / dn)
        D = sp.csr_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), shape=(N, N)); Ds.append(D)
        H = H + sp.kron(1j * D, sp.csr_matrix(G[a]))
    H = H + sp.kron(sp.diags(np.full(N, mass)), sp.csr_matrix(G[3])); return ((H + H.conj().T) / 2).tocsr(), Ds
def op_seq(X, mass):
    Ds = []
    for a in range(3):
        r, c, v = [], [], []
        for g in threads_by(X, a):
            i, j = np.meshgrid(np.arange(len(g)), np.arange(len(g)), indexing='ij'); ok = i != j
            r.append(g[i[ok]]); c.append(g[j[ok]]); v.append((-1.0) ** (i[ok] - j[ok]) / (i[ok] - j[ok]))
        Ds.append(sp.csr_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), shape=(len(X), len(X))))
    return order_op(X, [0, 1, 2], np.full(len(X), mass)), Ds
def op_resc(X, mass):
    """свой счёт у нити, но шаг нити — в единицах общего счёта оси: D_a × (событий нити / шагов алфавита на её длине)"""
    G = gammas(4); N = len(X); H = sp.csr_matrix((N * 4, N * 4), dtype=complex); Ds = []
    for a in range(3):
        alph = np.unique(np.round(X[:, a], 9)); n = np.searchsorted(alph, np.round(X[:, a], 9)); r, c, v = [], [], []
        for g in threads_by(X, a):
            rho = (len(g) - 1) / max(1, n[g[-1]] - n[g[0]]); i, j = np.meshgrid(np.arange(len(g)), np.arange(len(g)), indexing='ij'); ok = i != j
            r.append(g[i[ok]]); c.append(g[j[ok]]); v.append(rho * (-1.0) ** (i[ok] - j[ok]) / (i[ok] - j[ok]))
        D = sp.csr_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), shape=(N, N)); Ds.append(D); H = H + sp.kron(1j * D, sp.csr_matrix(G[a]))
    H = H + sp.kron(sp.diags(np.full(N, mass)), sp.csr_matrix(G[3])); return ((H + H.conj().T) / 2).tocsr(), Ds
def com(Ds, rng):
    u = rng.normal(size=Ds[0].shape[0]); a = Ds[0] @ (Ds[1] @ u); b = Ds[1] @ (Ds[0] @ u); return float(np.linalg.norm(a - b) / np.linalg.norm(a))
def dos(H, N, X, C, m, nr=6, deg=2000, rng=None):
    v = rng.normal(size=H.shape[0]) + 0j
    for _ in range(200): v = H @ (H @ v); v /= np.linalg.norm(v)
    R = 1.04 * float(np.linalg.norm(H @ v)); xi = np.exp(2j * np.pi * rng.random((H.shape[0], nr))); inner = np.repeat((np.abs(X) < C - 3.0).all(1), 4).astype(float)[:, None]; rows = []
    for lo, hi in ((m + 0.01, m + 0.2), (m + 0.2, m + 0.45), (m + 0.45, m + 0.7)):
        p = np.abs(cheb(lambda u: H @ u, R, c_win(R, lo, hi, deg), xi)) ** 2; free = 2 * (4 * math.pi / 3) * ((hi * hi - m * m) ** 1.5 - (lo * lo - m * m) ** 1.5) / (2 * math.pi) ** 3
        rows.append(((p * inner).sum() / nr / max(1.0, inner.sum() / 4)) / free)
    return R / 1.04, rows
if __name__ == '__main__':
    C = float(sys.argv[1]); m = 0.3; rng = np.random.default_rng(3); r = core.r_for_density(1.0, 4)
    X = core.crystal([(-1e-9, 1e-9)] + [(-C, C)] * 3, r)[:, 1:]; N = len(X)
    # куб-окно (решётка счёта): все тройки значений алфавитов
    al = [np.unique(np.round(X[:, a], 9)) for a in range(3)]; Xc = np.array(np.meshgrid(*al, indexing='ij')).reshape(3, -1).T
    for nm, (H, Ds), XX in (('срез, свой счёт у нити', op_seq(X, m), X), ('срез, общий счёт оси', op_global(X, m), X), ('срез, свой счёт × плотность нити', op_resc(X, m), X), ('решётка счёта (куб)', op_global(Xc, m), Xc)):
        t = time.time(); Emax, rows = dos(H, len(XX), XX, C, m, rng=rng)
        print('%-24s событий %6d: [D_x, D_y]/D_xD_y = %.3f; |E|max %.2f; состояний у щели к свободным (3 полосы над m): %s   %.0f с' % (nm, len(XX), com(Ds, rng), Emax, ' '.join('%.2f' % x for x in rows), time.time() - t), flush=True)
