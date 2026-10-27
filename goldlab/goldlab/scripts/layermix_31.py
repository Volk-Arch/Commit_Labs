"""C0 (журнал `track31-doc` §228): как поколение переходит в низшее — перекрытия семейств вложенных слоёв глубины (вопрос пользователя «почему и как оно превращается в низшие поколения»).
Слой k ⊃ слой k + 1 (глубокие события вложены). Семейство слоя k — 8 нулей оператора порядка на его метках (§226–227). Переход k → j идёт через общую часть: матрица перекрытий
Z_kᴴ Z_j (сингулярные числа). Если два слоя дают одно и то же тонкое состояние (перекрытие 1), это одна частица, а не две. Печать: перекрытия всех пар k, j = 0…4 и веса семейств на слоях."""
import os, sys, numpy as np, scipy.linalg as la
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
from k10_31 import thin_set
from worldgen31 import gammas
TAU = (1 + 5 ** 0.5) / 2
r, c, cp, I, w = thin_set(0.24); y2 = (cp[I] ** 2).sum(1); n = len(I)
G, _ = gammas(6); G = [np.array(g, complex) for g in G]; d = 8
_s = open(os.path.join(_D, 'b7p_31.py'), encoding='utf-8').read(); _s = _s[:_s.index("E0, _ = E_of")]
_g = {'__file__': os.path.join(_D, 'b7p_31.py'), '__name__': 'b7p'}; exec(compile(_s, 'b7p_31.py', 'exec'), _g)   # нули всего мира — заново по секторам (файл ovd1d хранит их в другом базисе)
assert np.allclose(_g['c'][_g['I']], c[I])
_Z = []
for _k, _B in _g['Bs'].items():
    _e, _U = la.eigh(_g['hb'][_k]); _z = np.abs(_e) < 1e-8
    if _z.any(): _Z.append(_B @ _U[:, _z])
Z0 = np.concatenate(_Z, 1)
def layer_zeros(k):
    keep = y2 < r * r * TAU ** (-2 * k) - 1e-12; ls = np.where(keep)[0]; m = len(ls); pos = {l: i for i, l in enumerate(ls)}; key = {tuple(I[l]): l for l in ls}
    H = np.zeros((m * d, m * d), complex)
    for a in range(6):
        D = np.zeros((m, m)); seen = set()
        for l in ls:
            if l in seen: continue
            v = I[l]; ch = [key[tuple(list(v[:a]) + [s] + list(v[a + 1:]))] for s in range(len(c)) if tuple(list(v[:a]) + [s] + list(v[a + 1:])) in key]
            ch = sorted(ch, key=lambda q: c[I[q][a]]); seen.update(ch)
            for x, p in enumerate(ch):
                for zz, q in enumerate(ch):
                    if x != zz: D[pos[p], pos[q]] = (-1) ** (x - zz) / (x - zz)
        H += np.kron(1j * D, G[a])
    H = (H + H.conj().T) / 2; e, U = la.eigh(H); Zl = U[:, np.abs(e) < 1e-8]
    Zf = np.zeros((n, d, Zl.shape[1]), complex); Zf[ls] = Zl.reshape(m, d, -1); return Zf.reshape(n * d, -1), m
Zs = {0: (Z0, n)}
for k in range(1, 5): Zs[k] = layer_zeros(k)
print('слои: ' + ', '.join('k = %d — меток %d, нулей %d' % (k, Zs[k][1], Zs[k][0].shape[1]) for k in Zs))
for k in Zs:
    print('  k = %d → ' % k + ' | '.join('k′ = %d: %s' % (j, ' '.join('%.3f' % s for s in la.svdvals(Zs[k][0].conj().T @ Zs[j][0])[:8:3])) for j in Zs if j > k))
print('(показаны сингулярные числа 1, 4, 7 из 8; все 8 — в выводе ниже)')
for k in Zs:
    for j in Zs:
        if j == k + 1: print('  соседи %d → %d: все 8: %s' % (k, j, ' '.join('%.4f' % s for s in la.svdvals(Zs[k][0].conj().T @ Zs[j][0]))))
g7 = np.eye(d, dtype=complex)
for x in G: g7 = g7 @ x
g7 = g7 / np.sqrt((g7 @ g7)[0, 0])
def G7(Z): return (g7 @ Z.reshape(n, d, -1)).reshape(n * d, -1)
for k in Zs:
    Z = Zs[k][0]; print('  Γ₇ на нулях слоя %d: %s' % (k, ' '.join('%+.2f' % x for x in la.eigvalsh(Z.conj().T @ G7(Z)))))
print('перекрытия слоёв: готово')
