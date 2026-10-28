"""Остановки в полном окне (журнал `track31-doc` §254). Самоподобие ×τ точно для всей решётки Z[τ]¹⁰ (τ — единица кольца), а не только для тонкой части: глубокое событие слоя k —
это пара (событие, метка), у которой ВСЯ внутренняя координата (толстая тень x′ и тонкая y′) лежит в окне, уменьшенном в τ^k раз: |x′|² + |y′|² < r_k² = R²τ^{−2k}.
Объём такого окна в D внутренних измерениях падает как τ^{−Dk}: в 10D — τ^{−10} ≈ 1/123 на слой (в модели 1 + 6 на цепочке — τ^{−7} ≈ 1/29).
Счёт на цепочке 1 + 6 (как `stops_31`): профиль остановок события i — f_i(y) = (r_k² − x′_i² − |y′|²)₊; масса бегущей ветви — первый порядок (спаривание внутри ветви);
для сравнения — прежнее правило (только тонкая глубина, §250) и просто счёт веса остановок Σ_i Σ_y f_i(y)."""
import os, sys, time, itertools, numpy as np, scipy.linalg as la
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D); T0 = time.time()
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
print('событий %d; мод ветви %d' % (L, Vb.shape[1]), flush=True)
IND = os.environ.get('PROF') == 'ind'                                                        # ind — остановка с единичным весом внутри окна (вместо (r² − d²)₊)
prof = (lambda a: (a > 0).astype(float)) if (IND or os.environ.get('PROF') == 'sep') else (lambda a: np.clip(a, 0, None))
rows = []
for k in range(4):
    rk2 = R2 * TAU ** (-2 * k)
    f_thin = prof(rk2 - y2)
    m_thin = pert(lambda i: f_thin)
    PR = os.environ.get('PROF')
    if PR == 'thick': fev = lambda i: np.full(len(y2), float(xps[i] ** 2 < rk2))                     # thick — глубина только по толстой тени, метка не важна
    elif PR == 'sep': fev = lambda i: float(xps[i] ** 2 < rk2) * (y2 < rk2).astype(float)            # sep — раздельно: событие глубокое по толстой тени И метка глубокая по тонкой (§272)
    else: fev = lambda i: prof(rk2 - xps[i] ** 2 - y2)
    m_full = pert(fev)
    w_full = sum((fev(i) * (y2 < R2 - xps[i] ** 2)).sum() for i in range(L))
    rows.append((m_thin, m_full, w_full))
    print('слой %d: масса ветви — тонкое правило %.4e, полное окно %.4e; вес остановок в полном окне %.4e   %.0f с' % (k, m_thin, m_full, w_full, time.time() - T0), flush=True)
for j, nm in ((0, 'тонкое правило (§250)'), (1, 'полное окно'), (2, 'вес остановок (счёт)')):
    print('лестница, %s: %s' % (nm, ' : '.join('%.2e' % (r[j] / rows[0][j]) for r in rows)))
print('для сравнения: τ^{−7k} (объём окна 1 + 6) = %s; τ^{−10k} (10D) = %s' % (' : '.join('%.2e' % TAU ** (-7 * k) for k in range(4)), ' : '.join('%.2e' % TAU ** (-10 * k) for k in range(4))))
print('остановки в полном окне: готово   %.0f с' % (time.time() - T0))
