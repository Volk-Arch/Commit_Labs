"""Идея «лестницы вложенности» (журнал `track31-doc` §251): поколения — семейства трёх вложенных миров (5917, 245, 13), Хиггс — конденсат с профилем f по меткам.
Матрица масс в базисе семейств Y = [Z_kᴴ (f ⊗ U) Z_j*] (24 × 24; лептон = кварк в канале 10, цвет точный ⇒ значения восьмёрками); массы поколений — три различных сингулярных числа,
состав — веса правых сингулярных векторов по семействам. Если Хиггс живёт в большом мире, а лёгкие семейства — глубоко, то лёгкие видят его только через перекрытие с семейством большого
мира (0.40, 0.040) ⇒ ожидалось 1 : 0.16 : 0.0016 («подъём и спуск по матрёшке»). Профили: ровный; режим на пороге (§242, калибровочный); Хиггс только вне слоя 1; Хиггс ∝ |y′|²; профиль остановок §231."""
import os, sys, numpy as np, scipy.linalg as la, itertools
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
from k10_31 import thin_set_r, r_of_rho
from worldgen31 import gammas
TAU = (1 + 5 ** 0.5) / 2; R0 = r_of_rho(0.24); R2 = R0 * R0; W = os.path.join(_D, '..', '..', 'work')
_, c, cp, I, _ = thin_set_r(R0, k=6, rax=R0); n = len(I); yy = (cp[I] ** 2).sum(1)
G, _ = gammas(6); G = [np.array(g, complex) for g in G]; d = 8
def Umat(eps):
    for r in range(7):
        for S in itertools.combinations(range(6), r):
            M = np.eye(d, dtype=complex)
            for i in S: M = M @ G[i]
            if all(np.allclose(M @ a.conj() @ M.conj().T, eps * a) for a in G): return M
U = Umat(1)
av = np.abs(c[I]); lev = [0.0, 1 / TAU, 1.0, TAU]; typ = [tuple(int((np.abs(av[l] - v) < 1e-9).sum()) for v in lev) for l in range(n)]
bs = np.load(os.path.join(W, 'bitshelf.npz')); TY = [tuple(int(x) for x in t) for t in bs['types']]; tix = np.array([TY.index(t) for t in typ]); T = len(TY)
g2 = np.load(os.path.join(W, 'gap2.npz')); chi, cnt = g2['chi'], g2['cnt']
Gd = np.concatenate([np.ones(T), -5 / 27 * np.ones(T)]); n2 = np.concatenate([cnt, cnt]); ev, EV = la.eig(np.diag(Gd / n2) @ chi); a10 = EV[:T, np.argmax(ev.real)].real
Z = np.concatenate([np.load(os.path.join(W, 'transport_w%02d_N1.npz' % i))['P'].reshape(n * d, -1) for i in (17, 4, 1)], 1)   # 5917, 245, 13
r1 = R2 / TAU ** 2
PROF = [('ровный', np.ones(n)), ('режим на пороге (10)', a10[tix]), ('Хиггс только вне слоя 1', (yy >= r1 - 1e-9).astype(float)),
        ('Хиггс ∝ |y′|²', yy / R2), ('Хиггс ∝ |y′|⁴', (yy / R2) ** 2), ('профиль остановок §231', sum(np.clip(R2 * TAU ** (-2 * k) - yy, 0, None) for k in range(4)))]
for nm, f in PROF:
    Zc = Z.conj().reshape(n, d, -1); Y = Z.conj().T @ (f[:, None, None] * np.einsum('ab,lbm->lam', U, Zc)).reshape(n * d, -1)
    Uu, sv, Vh = la.svd(Y); vals = []
    for v in sv:
        if not any(abs(v - w) <= 1e-6 * sv.max() + 1e-4 * v for w, _ in vals): vals.append((v, int((np.abs(sv - v) <= 1e-6 * sv.max() + 1e-4 * v).sum())))
    vals = sorted(vals, reverse=True)
    comp = []
    for v, m in vals[:3]:
        idx = np.where(np.abs(sv - v) <= 1e-6 * sv.max() + 1e-4 * v)[0]; V = Vh[idx].conj().T; comp.append([np.sum(np.abs(V[24 * 0 // 24 * 0 + 8 * q:8 * q + 8]) ** 2) / len(idx) for q in range(3)])
    print('%-26s массы (кратность): %s; отношения %s; состав (5917/245/13): %s' % (nm, ' '.join('%.3e (%d)' % x for x in vals[:4]),
          ' : '.join('%.2e' % (v / vals[0][0]) for v, _ in vals[:3]), ' | '.join('%.2f/%.2f/%.2f' % tuple(cm) for cm in comp)))
print('перекрытия семейств (средний квадрат сингулярных): 5917–245 %.3f, 245–13 %.3f, 5917–13 %.3f' % tuple((la.svdvals(Z[:, 8 * a:8 * a + 8].conj().T @ Z[:, 8 * b:8 * b + 8]) ** 2).mean() for a, b in ((0, 1), (1, 2), (0, 2))))
print('лестница вложенности: готово')
