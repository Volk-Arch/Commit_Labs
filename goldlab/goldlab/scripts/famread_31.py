"""Иерархия из режима на пороге, прочитанная собственными семействами подкристаллов (журнал `track31-doc` §247; п. 6–7.2 разбора другой сессии `00-РАЗБОР-28-окт-масса`).
Режим на пороге (§242, `gap2_31`: линейное уравнение щели на море всего мира, 19 типов) — чистая часть 10 (калибровочное ядро) или чистая 15 (гравитация). Его профиль f(тип) — форма
конденсата без v. Семейство k (миры 5917, 245, 13 — нули из кэша `transport_31`, общий базис меток) читает f на своих метках: юкавы Y_kj = Z_kᴴ (f ⊗ M) Z_j*, лептон и кварк —
сингулярные числа (без деления нулей на L/R — киральность не нужна). Выход: диагональ (масса семейства), лестница 3 : 2 : 1, смешивание соседей, лептон/кварк."""
import os, sys, numpy as np, scipy.linalg as la, itertools
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
from k10_31 import thin_set_r, r_of_rho
from worldgen31 import gammas
TAU = (1 + 5 ** 0.5) / 2; R0 = r_of_rho(0.24); W = os.path.join(_D, '..', '..', 'work')
_, c, cp, I, _ = thin_set_r(R0, k=6, rax=R0); n = len(I)
G, _ = gammas(6); G = [np.array(g, complex) for g in G]; d = 8
def Umat(eps):
    for r in range(7):
        for S in itertools.combinations(range(6), r):
            M = np.eye(d, dtype=complex)
            for i in S: M = M @ G[i]
            if all(np.allclose(M @ a.conj() @ M.conj().T, eps * a) for a in G): return M
U = Umat(1); J = sum(1j * G[2 * j] @ G[2 * j + 1] / 2 for j in range(3)); CH = {'10': U / np.sqrt(8), '15': U @ J / np.sqrt(6)}
av = np.abs(c[I]); lev = [0.0, 1 / TAU, 1.0, TAU]; typ = [tuple(int((np.abs(av[l] - v) < 1e-9).sum()) for v in lev) for l in range(n)]
bs = np.load(os.path.join(W, 'bitshelf.npz')); TY = [tuple(int(x) for x in t) for t in bs['types']]; tix = np.array([TY.index(t) for t in typ]); T = len(TY)
g2 = np.load(os.path.join(W, 'gap2.npz')); chi, cnt = g2['chi'], g2['cnt']
assert np.array_equal(np.bincount(tix, minlength=T), cnt), 'типы меток не совпали с gap2'
def mode(r):
    Gd = np.concatenate([np.ones(T), r * np.ones(T)]); n2 = np.concatenate([cnt, cnt]); ev, EV = la.eig(np.diag(Gd / n2) @ chi); i = np.argmax(ev.real); v = EV[:, i].real; return v[:T], v[T:]
FAM = [('5917', 17), ('245', 4), ('13', 1)]
Z = {nm: np.load(os.path.join(W, 'transport_w%02d_N1.npz' % i))['P'].reshape(n * d, -1) for nm, i in FAM}
def sorts(B):
    sv = np.sort(la.svdvals(B))
    for v in sv:
        if (np.abs(sv - v) <= 1e-6 * max(sv.max(), 1e-300) + 1e-3 * v).sum() >= 6: q = v; break
    else: q = np.median(sv)
    far = sv[np.abs(sv - q) > 1e-3 * max(q, 1e-300)]; return (far.mean() if len(far) else q), q
for tag, r in (('калибровочное ядро — чистая 10', -5 / 27), ('гравитация — чистая 15', 1.0)):
    a10, a15 = mode(r); ch, a = ('10', a10) if np.abs(a10).max() > np.abs(a15).max() else ('15', a15)
    f = a[tix]; f = f / np.sqrt((f ** 2).mean()); Mc = CH[ch]
    def FZ(Zc): Zr = Zc.reshape(n, d, -1); return (f[:, None, None] * np.einsum('ab,lbm->lam', Mc, Zr)).reshape(n * d, -1)
    print('%s (профиль нормирован: ⟨f²⟩ = 1 по меткам мира):' % tag)
    Y = {}
    for k1, _ in FAM:
        for k2, _ in FAM: Y[k1, k2] = Z[k1].conj().T @ FZ(Z[k2].conj())
    for k, _ in FAM:
        l, q = sorts(Y[k, k]); print('   семейство %5s: лептон %.3e, кварк %.3e, лептон/кварк %.3f' % (k, l, q, l / q))
    diag = [la.svdvals(Y[k, k]).max() for k, _ in FAM]
    print('   лестница (наиб. сингулярное диагонали): 1 : %.2e : %.2e;  смешивание (наиб. сингулярное / √(диаг·диаг)): 5917–245 %.3f, 245–13 %.3f, 5917–13 %.3f' %
          (diag[1] / diag[0], diag[2] / diag[0], *[la.svdvals(Y[a_, b_]).max() / np.sqrt(la.svdvals(Y[a_, a_]).max() * la.svdvals(Y[b_, b_]).max()) for a_, b_ in (('5917', '245'), ('245', '13'), ('5917', '13'))]))
    print('   профиль режима на своих оболочках: среднее по миру %+.3f; обод 245 (1.146) %+.3f; обод 13 (0.382) %+.3f; центр %+.3f' %
          (f.mean(), f[np.abs((cp[I] ** 2).sum(1) - 1.146) < 2e-3].mean(), f[np.abs((cp[I] ** 2).sum(1) - 0.382) < 2e-3].mean(), f[(cp[I] ** 2).sum(1) < 1e-9].mean()))
print('семейства читают режим: готово')
