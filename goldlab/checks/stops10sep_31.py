"""Копия stops10_31 другой сессии (ветвь 1 + 6, масса в первом порядке) с добавленным правилом PROF=sep — «раздельно»: событие глубокое по толстой тени (x′² < r_k²) И метка
глубокая по тонкой (|y′|² < r_k²), единичный вес; для сравнения PROF=ind — 10D-шар (x′² + |y′|² < r_k²) с единичным весом, как в §256. Остальное без изменений.
Запуск из goldlab: PROF=sep XMAX=300 PYTHONUTF8=1 python checks/stops10sep_31.py"""
import os, sys, time, itertools, numpy as np, scipy.linalg as la
_D = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'goldlab', 'scripts')); sys.path.insert(0, _D); T0 = time.time()
os.environ['NLEV'] = '1'; os.environ.setdefault('XMAX', '300')
src = open(os.path.join(_D, 'transport_31.py'), encoding='utf-8').read(); src = src[:src.index("e, V = la.eigh(H, subset_by_value")]
g = {'__file__': os.path.join(_D, 'transport_31.py'), '__name__': 'tr'}; exec(compile(src, 'transport_31.py', 'exec'), g)
H, WS, wid, L, off, xs, xps, NW, R0, R2, TAU, G, d, cp, I, n, sh, y2 = (g[k] for k in ('H', 'WS', 'wid', 'L', 'off', 'xs', 'xps', 'NW', 'R0', 'R2', 'TAU', 'G', 'd', 'cp', 'I', 'n', 'sh', 'y2'))
def Umat(eps):
    for r in range(7):
        for S in itertools.combinations(range(6), r):
            M = np.eye(d, dtype=complex)
            for i in S: M = M @ G[i]
            if all(np.allclose(M @ a_.conj() @ M.conj().T, eps * a_) for a_ in G): return M
U = Umat(1); N = H.shape[0]
Sw = {(a_, b_): np.einsum('lam,lan->mn', WS[a_][1].conj(), WS[b_][1]) for a_ in range(NW) for b_ in range(NW)}
xs_full = np.concatenate([np.full(off[i + 1] - off[i], xs[i]) for i in range(L)]); Lx = xs[-1] - xs[0]
e0, V0 = la.eigh(H, subset_by_value=(-0.1, 0.1), driver='evr')
Sb = np.zeros((N, N), complex)
for i in range(L):
    for j in range(L): Sb[off[i]:off[i + 1], off[j]:off[j + 1]] = Sw[wid[i], wid[j]]
sel = set()
for jk in (1, 2, 3):
    k = 2 * np.pi * jk / Lx; Wk = np.exp(-1j * k * xs_full)[:, None] * V0; Aw = np.real(np.sum(Wk.conj() * (Sb @ Wk), 0)); sel.update(np.argsort(-Aw)[:16].tolist())
del Sb; Vb = V0[:, sorted(sel)]
UP = [np.einsum('ab,lbn->lan', U, WS[w][1].conj()) for w in range(NW)]
def pert(fev):
    M = 0
    for i in range(L):
        f = fev(i)
        if not f.any(): continue
        P = WS[wid[i]][1]; Dl = P.reshape(-1, 8).conj().T @ (UP[wid[i]] * f[:, None, None]).reshape(-1, 8)
        M = M + Vb[off[i]:off[i + 1]].conj().T @ Dl @ Vb[off[i]:off[i + 1]].conj()
    return la.svdvals(M).max()
PROF = os.environ.get('PROF', 'sep'); print('событий %d; мод ветви %d; правило %s' % (L, Vb.shape[1], PROF), flush=True)
rows = []
for k in range(4):
    rk2 = R2 * TAU ** (-2 * k)
    if PROF == 'sep': fev = lambda i: (float(xps[i] ** 2 < rk2) * (y2 < rk2)).astype(float)
    else: fev = lambda i: ((rk2 - xps[i] ** 2 - y2) > 0).astype(float)
    m = pert(fev); w = sum(fev(i)[y2 < R2 - xps[i] ** 2].sum() for i in range(L)); rows.append((m, w))
    print('слой %d: масса ветви %.4e; вес остановок (счёт пар) %.4e   %.0f с' % (k, m, w, time.time() - T0), flush=True)
print('лестница ветви [%s]: %s (ступени ×%s)' % (PROF, ' : '.join('%.2e' % (r[0] / rows[0][0]) for r in rows), ', '.join('%.0f' % (rows[k][0] / rows[k + 1][0]) for k in range(3))))
print('лестница счёта пар [%s]: %s' % (PROF, ' : '.join('%.2e' % (r[1] / rows[0][1]) for r in rows)))
print('готово   %.0f с' % (time.time() - T0))
