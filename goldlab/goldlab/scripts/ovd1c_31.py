"""Д1.в (журнал `track31-doc` §192): тонкий Дирак по рецепту 1+1 (dirac-doc §64–65): координата — **счёт** (номер метки вдоль нити), производная — точная (синк = Фурье вакуума порядка ×
массовая оболочка, при m = 0 — синк), без Вильсона, без M. Нить по оси a — цепочка меток с одинаковыми прочими координатами; номер вдоль нити j = 0 … N − 1 (N = 1, 3, 5, 7).
Синк-производная на открытой цепочке (как срез-антицепь 1+1, окно обрывает события): D_jk = (−1)^{j−k}/(j − k), D_jj = 0. H₀ = Σ_a Γ_a ⊗ iD_a (эрмитов, антикоммутирует с Γ₅).
Контроль: «по линейке» — та же формула, но расстояние — настоящая разность значений (золотые шаги 0.382 / 0.618), как предупреждал §64 (по линейке — ложная щель).
Печать: низший спектр, сколько точных и почти нулей, их Γ₅ (киральность) и дома; гистограмма (есть ли «двойники» у π)."""
import os, sys, math, time, numpy as np, scipy.linalg as la
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
from k10_31 import thin_set_r, r_of_rho
from worldgen31 import gammas
T0 = time.time(); TAU = (1 + 5 ** 0.5) / 2; K = int(os.environ.get('K', '4')); R0 = r_of_rho(0.24)
_, c, cp, I, w = thin_set_r(float(os.environ.get('RTHIN', R0)), k=K, rax=R0)
SH = np.array([float(x) for x in os.environ.get('SHIFT', '0').split(',')]); SH = np.resize(SH, K) if SH.size else np.zeros(K)
if os.environ.get('SHIFT') or os.environ.get('NOZERO'):                                    # контроль: окно со сдвигом тени (фазон) и/или без нуля в алфавите
    m_ = len(c); Iall = np.indices((m_,) * K).reshape(K, -1).T; Q = ((cp[Iall] - SH) ** 2).sum(1); ok = Q < float(os.environ.get('RTHIN', R0)) ** 2
    if os.environ.get('NOZERO'): ok &= (np.abs(c[Iall]) > 1e-9).all(1)
    I = Iall[ok]; w = (float(os.environ.get('RTHIN', R0)) ** 2 - Q[ok]) ** 2
Y = c[I]; n = len(I); ab = np.abs(Y)
G, _ = gammas(K); G = [np.array(g, complex) for g in G]; d = G[0].shape[0]
g5 = np.eye(d, dtype=complex)
for g in G: g5 = g5 @ g
g5 = g5 / np.sqrt((g5 @ g5)[0, 0]); g5 = (g5 + g5.conj().T) / 2; import scipy.sparse as _sp; G5 = _sp.kron(_sp.identity(n), _sp.csr_matrix(g5)).tocsr()
vert = (np.abs(ab - TAU) < 1e-6).all(1); edge = ((ab < 1e-6).sum(1) == 1) & ((np.abs(ab - TAU) < 1e-6).sum(1) == K - 1)
wall = ((np.abs(ab - 1) < 1e-6).sum(1) == 1) & ((np.abs(ab - TAU) < 1e-6).sum(1) == K - 1)
def homes(V):
    p = (np.abs(V.reshape(n, d, -1)) ** 2).sum(1).sum(1) / V.shape[1]; return 'верш %.2f / сер.рёбер %.2f / стена %.2f' % (p[vert].sum(), p[edge].sum(), p[wall].sum())
key = {tuple(v): i for i, v in enumerate(I)}
for mode in os.environ.get('MODES', 'count,ruler').split(','):
    import scipy.sparse as sp, scipy.sparse.linalg as sla
    Ds = []
    for a in range(K):
        Dm = sp.lil_matrix((n, n)); seen = set()
        for i, v in enumerate(I):
            if i in seen: continue
            chain = [key[tuple(list(v[:a]) + [s] + list(v[a + 1:]))] for s in range(len(c)) if tuple(list(v[:a]) + [s] + list(v[a + 1:])) in key]
            chain = sorted(chain, key=lambda q: c[I[q][a]]); seen.update(chain)
            pos = np.arange(len(chain), dtype=float) if mode == 'count' else np.array([c[I[q][a]] for q in chain]) / 0.5
            for x, p in enumerate(chain):
                for z, q in enumerate(chain):
                    if x != z: Dm[p, q] = (-1) ** (x - z) / (pos[x] - pos[z])
        Ds.append(Dm.tocsr())
    H = sum(sp.kron(1j * Ds[a], sp.csr_matrix(G[a])) for a in range(K)).tocsc(); H = (H + H.conj().T) / 2
    if n * d <= 12000:
        e, U = la.eigh(H.toarray())
    else:
        e, U = sla.eigsh(H, k=int(os.environ.get('NEV', '48')), sigma=1e-7, which='LM')
    o = np.argsort(np.abs(e)); e = e[o]; U = U[:, o]; ae = np.abs(e)
    nz = int((ae < 1e-8).sum()); nl = int((ae < 0.05 * ae.max()).sum())
    ch = None
    hist, _ = np.histogram(ae / ae.max(), bins=10, range=(0, 1)) if n * d <= 12000 else (np.array([len(ae)]), None)
    if nz:
        Z = U[:, :nz]; cz = la.eigvalsh(Z.conj().T @ G5 @ Z); npl = int((cz > 0.5).sum()); nmi = int((cz < -0.5).sum())
    else: npl = nmi = 0
    print('[%s] K = %d, меток %d: точных нулей %d (Γ₅ = +1: %d, −1: %d; индекс %+d), почти нулей (< 5%% max) %d; |λ| следующие %s; max %.2f; гистограмма %s; дома нулей: %s   %.0f с'
          % (mode, K, n, nz, npl, nmi, npl - nmi, nl, ' '.join('%.3f' % x for x in ae[nz:nz + 8]), ae.max(), ' '.join(str(x) for x in hist), homes(U[:, :nz]) if nz else '—', time.time() - T0), flush=True)
    Lall = np.array([[sum(1 for s_ in range(len(c)) if tuple(list(v[:a]) + [s_] + list(v[a + 1:])) in key) for a in range(K)] for v in I])
    print('      нити: доля нечётных длин %.3f; длины %s' % ((Lall % 2 == 1).mean(), sorted(set(Lall.ravel()))), flush=True)
    if nz:
        P = U[:, :nz]; pl = (np.abs(P.reshape(n, d, -1)) ** 2).sum(1).sum(1) / nz
        thr = [len(set()) for _ in range(0)]
        # длины нитей у меток, где живут нули
        Lth = np.array([[sum(1 for s in range(len(c)) if tuple(list(v[:a]) + [s] + list(v[a + 1:])) in key) for a in range(K)] for v in I])
        for Lv in sorted(set(map(tuple, np.sort(Lth, 1))))[:12]:
            m_ = (np.sort(Lth, 1) == np.array(Lv)).all(1)
            if pl[m_].sum() > 0.02: print('      нули на метках с длинами нитей %s: %.2f (меток %d)' % (Lv, pl[m_].sum(), m_.sum()), flush=True)
print('Д1.в: готово   %.0f с' % (time.time() - T0))
