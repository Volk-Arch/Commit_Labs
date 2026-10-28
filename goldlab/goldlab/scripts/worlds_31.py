"""М2: почему у каждого слоя своё поле (журнал `track31-doc` §245). У каждого события тонкий мир свой — по толстой тени, всего 18 разных миров (§235), в каждом одно семейство (8 нулей).
Частица, переходя с события на событие, переносит тонкое состояние; между событиями с разными мирами — через перекрытие их семейств. Если 18 семейств по перекрытиям сбиваются
в несколько тесных групп (внутри — перекрытие ≈ 1, между — мало), то частица почти не выходит из своей группы: группа = отдельное поле = поколение. Сколько групп — столько полей.
Счёт: нули всех 18 миров (плотно для малых, по секторам `b7p_31` с RTHIN для больших — в отдельном процессе), общий набор меток по координатам; матрица перекрытий
s_ww′ = средний квадрат сингулярных чисел Z_wᴴZ_w′; доли событий p_w (|x′| равномерно в 4-шаре тени, как `zcount_31`); собственные числа матрицы √(p_w p_w′)·s_ww′
(«сколько независимых семейств несёт поток событий»). Нули сохраняются в work/worlds.npz."""
import os, sys, time, subprocess, numpy as np, scipy.linalg as la
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D); T0 = time.time()
from k10_31 import thin_set_r, r_of_rho
from worldgen31 import gammas
R0 = r_of_rho(0.24); R2 = R0 * R0
_, c, cp, I, _ = thin_set_r(R0, k=6, rax=R0); y2 = (cp[I] ** 2).sum(1); n = len(I); Y = c[I]
G, _ = gammas(6); G = [np.array(g, complex) for g in G]; d = 8
key0 = {tuple(np.round(Y[l], 6)): l for l in range(n)}
sh = sorted(set(np.round(y2, 9))); edges = sh + [R2]
WORK = os.path.join(_D, '..', '..', 'work'); os.makedirs(WORK, exist_ok=True)
def zeros_dense(keep):
    ls = np.where(keep)[0]; m = len(ls); pos = {l: i for i, l in enumerate(ls)}; key = {tuple(I[l]): l for l in ls}
    H = np.zeros((m * d, m * d), complex)
    for a in range(6):
        D = np.zeros((m, m)); seen = set()
        for l in ls:
            if l in seen: continue
            v = I[l]; ch = [key[t] for t in (tuple(list(v[:a]) + [s] + list(v[a + 1:])) for s in range(len(c))) if t in key]
            ch = sorted(ch, key=lambda q: c[I[q][a]]); seen.update(ch)
            for x, p in enumerate(ch):
                for zz, q in enumerate(ch):
                    if x != zz: D[pos[p], pos[q]] = (-1) ** (x - zz) / (x - zz)
        H += np.kron(1j * D, G[a])
    e, V = la.eigh((H + H.conj().T) / 2); Zl = V[:, np.abs(e) < 1e-8]
    Zf = np.zeros((n, d, Zl.shape[1]), complex); Zf[ls] = Zl.reshape(m, d, -1); return Zf.reshape(n * d, -1)
def zeros_sectors(rb, tag):
    out = os.path.join(WORK, 'worlds_%s.npz' % tag)
    code = ("import os,sys,numpy as np,scipy.linalg as la; sys.path.insert(0,%r)\n" % _D +
            "s_=open(os.path.join(%r,'b7p_31.py'),encoding='utf-8').read(); s_=s_[:s_.index('E0, _ = E_of')]\n" % _D +
            "g_={'__file__':os.path.join(%r,'b7p_31.py'),'__name__':'b7p'}; exec(compile(s_,'b7p_31.py','exec'),g_)\n" % _D +
            "Z=[]\nfor k,h in g_['hb'].items():\n e,U=la.eigh(h); z=np.abs(e)<1e-8\n if z.any(): Z.append(g_['Bs'][k]@U[:,z])\n" +
            "Z=np.concatenate(Z,1); np.savez(%r, Z=Z, Y=g_['c'][g_['I']])\n" % out)
    subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, env=dict(os.environ, RTHIN=repr(rb)), check=True)
    z = np.load(out); Zw, Yw = z['Z'], z['Y']; m = len(Yw); Zw = Zw.reshape(m, d, -1)
    Zf = np.zeros((n, d, Zw.shape[2]), complex)
    for i in range(m): Zf[key0[tuple(np.round(Yw[i], 6))]] = Zw[i]
    return Zf.reshape(n * d, -1)
W = []
for i in range(len(sh)):
    lo, hi = edges[i], edges[i + 1]; keep = y2 < (lo + hi) / 2; m = int(keep.sum())
    u1, u2 = max(R2 - hi, 0), R2 - lo; p = (u2 / R2) ** 2 - (u1 / R2) ** 2
    Z = zeros_dense(keep) if m * d <= 6000 else zeros_sectors(float(np.sqrt((lo + hi) / 2)), 'w%02d' % i)
    W.append((m, p, Z)); print('мир %2d: меток %5d, нулей %d, доля событий %.4f   %.0f с' % (i, m, Z.shape[1], p, time.time() - T0), flush=True)
# сверка: мир 245 плотно и по секторам — одно и то же подпространство?
i245 = [i for i, w in enumerate(W) if w[0] == 245][0]; lo, hi = edges[i245], edges[i245 + 1]
Zs_ = zeros_sectors(float(np.sqrt((lo + hi) / 2)), 'chk'); print('сверка мира 245 (плотно ↔ сектора): сингулярные числа перекрытия %s' % ' '.join('%.4f' % s for s in la.svdvals(W[i245][2].conj().T @ Zs_)), flush=True)
K = len(W); S = np.zeros((K, K)); SV = {}
for a in range(K):
    for b in range(K):
        sv = la.svdvals(W[a][2].conj().T @ W[b][2]); S[a, b] = (sv ** 2).mean(); SV[a, b] = sv
print('перекрытия s_ww′ (средний квадрат сингулярных чисел; строки — миры по числу меток):')
print('      ' + ' '.join('%5d' % w[0] for w in W))
for a in range(K): print('%5d ' % W[a][0] + ' '.join('%5.2f' % S[a, b] for b in range(K)))
print('разброс сингулярных чисел внутри пары (max − min, наибольший по парам): %.3f' % max(v.max() - v.min() for v in SV.values()))
p = np.array([w[1] for w in W]); M = np.sqrt(np.outer(p, p)) * S; ev = np.sort(la.eigvalsh(M))[::-1]
print('собств. числа √(p p′)·s (поток событий; сумма = 1): %s' % ' '.join('%.3f' % x for x in ev))
print('без точки (доля %.3f): %s' % (p[0], ' '.join('%.3f' % x for x in np.sort(la.eigvalsh(M[1:, 1:]))[::-1])))
np.savez(os.path.join(WORK, 'worlds.npz'), S=S, p=p, m=np.array([w[0] for w in W]), y2edges=np.array(edges))
print('миры и группы: готово   %.0f с' % (time.time() - T0))
