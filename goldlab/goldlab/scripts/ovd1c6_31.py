"""Д1.в на шести осях (журнал `track31-doc` §192): тонкий Дирак по рецепту 1+1 (счётная координата вдоль нити, точная синк-производная, без Вильсона и M) — по секторам поворотов
(базисы секторов — те же, что у всего трека, `sec6_31`; проверяется, что новый оператор с ними коммутирует). Печать: нули по секторам, киральность, следующий уровень, дома."""
import os, sys, math, time, numpy as np, scipy.linalg as la, scipy.sparse as sp
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
exec(open(os.path.join(_D, 'sec6_31.py'), encoding='utf-8').read().split('# нуль тройки')[0])
TAU = (1 + 5 ** 0.5) / 2; ab = np.abs(Y)
key = {tuple(v): i for i, v in enumerate(I)}; Ds = []
for a in range(6):
    rows, cols, vals = [], [], []; seen = set()
    for i, v in enumerate(I):
        if i in seen: continue
        ch = [key[tuple(list(v[:a]) + [s] + list(v[a + 1:]))] for s in range(len(c)) if tuple(list(v[:a]) + [s] + list(v[a + 1:])) in key]
        ch = sorted(ch, key=lambda q: c[I[q][a]]); seen.update(ch)
        for x, p in enumerate(ch):
            for z, q in enumerate(ch):
                if x != z: rows.append(p); cols.append(q); vals.append((-1) ** (x - z) / (x - z))
    Ds.append(sp.csr_matrix((vals, (rows, cols)), shape=(n, n)))
Hn = sum(sp.kron(1j * Ds[a], sp.csr_matrix(G[a])) for a in range(6)).tocsr(); Hn = (Hn + Hn.conj().T) / 2
x = np.random.default_rng(3).normal(size=N) + 0j
print('новый H: ненулевых %d; коммутаторы с поворотами R_j: %s   %.0f с' % (Hn.nnz, ' '.join('%.1e' % (np.linalg.norm(R @ (Hn @ x) - Hn @ (R @ x)) / np.linalg.norm(Hn @ x)) for R in Rs), time.time() - T0), flush=True)
vert = (np.abs(ab - TAU) < 1e-6).all(1); edge = ((ab < 1e-6).sum(1) == 1) & ((np.abs(ab - TAU) < 1e-6).sum(1) == 5)
tot0 = 0; chi = []; nxt = []; dens = np.zeros(n); per = []
for kk, B in Bs.items():
    h = (B.conj().T @ (Hn @ B)).toarray(); g = (B.conj().T @ (G7 @ B)).toarray(); h = (h + h.conj().T) / 2
    e, U = la.eigh(h); ae = np.abs(e); z = ae < 1e-8; nz = int(z.sum()); tot0 += nz
    if nz:
        Z = U[:, z]; cz = la.eigvalsh(Z.conj().T @ g @ Z); chi += list(cz); V = (B @ Z).reshape(n, d, -1); dens += (np.abs(V) ** 2).sum(1).sum(1); per.append((kk, nz))
    nxt.append(ae[~z].min() if (~z).any() else np.inf)
nxt = np.sort(nxt); chi = np.array(chi)
print('нулей всего %d (Γ₇ = +1: %d, −1: %d); по секторам %s; следующий уровень (наименьший ненулевой по секторам) %s' % (tot0, (chi > 0.5).sum(), (chi < -0.5).sum(), per[:12], ' '.join('%.3f' % v for v in nxt[:8])), flush=True)
if tot0: dens /= tot0; print('дома нулей: вершины %.2f, середины рёбер %.2f   %.0f с' % (dens[vert].sum(), dens[edge].sum(), time.time() - T0), flush=True)
print('Д1.в-6: готово   %.0f с' % (time.time() - T0))
