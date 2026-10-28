"""Арифметические классы событий по модулю 2 и поколения (журнал `track31-doc` §269; мысль: «что событие может принять при повороте» — его собственные биты).
Координата события — число a + bτ; по модулю 2 остаётся класс из F₄ = {0, 1, τ, τ²} (τ² = 1 + τ). Класс 10D-точки — сумма классов её 4 толстых и 6 тонких координат
(заряд Z₂ × Z₂ дислокаций окна, §56). Главный итератор мира — умножение на τ (инфляция): тень ×(−1/τ) — окно глубже на ступень; класс ×τ — ненулевые классы идут по кругу
1 → τ → τ² → 1 (период 3).
Счёт: пары (толстое событие, тонкая метка) с |x′|² + |y′|² < R²τ^{−2k} (глубина k, правило Джонстона) — по классам; то же с весом семейства мира события на метке.
Если доли классов на глубине 0 различны и поворачиваются с глубиной — классы могут развести сорта счётом; если равны — идея мертва."""
import os, sys, time, numpy as np
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D); T0 = time.time()
from k10_31 import thin_set_r, r_of_rho
TAU = (1 + 5 ** 0.5) / 2; S5 = 5 ** 0.5; R0 = r_of_rho(0.24); R2 = R0 * R0; WK = os.path.join(_D, '..', '..', 'work')
X = float(os.environ.get('XBOX', '12'))
NAMES = ['0', '1', 'τ', 'τ²']                                                              # индекс = (a mod 2) + 2·(b mod 2)
def cls(x, xp):                                                                           # x = a + bτ, x′ = a − b/τ
    b = np.rint((x - xp) / S5).astype(int); a = np.rint(x - b * TAU).astype(int); return (a % 2) + 2 * (b % 2)
# тонкие метки
_, c, cp, I, _ = thin_set_r(R0, k=6, rax=R0); n = len(I); y2 = (cp[I] ** 2).sum(1)
cc = cls(c, cp); ly = np.zeros(n, int)
for a in range(6): ly ^= cc[I[:, a]]
print('тонкие метки: %d; классы по модулю 2 значений c: %s' % (n, ', '.join('%+.3f→%s' % (c[i], NAMES[cc[i]]) for i in range(len(c)))))
print('   доли классов меток: %s' % ', '.join('%s %.4f' % (NAMES[q], (ly == q).mean()) for q in range(4)), flush=True)
# толстые события: Z[τ]⁴, |x_i| ≤ X, тень в шаре R0
aa, bb = np.meshgrid(np.arange(-60, 61), np.arange(-60, 61)); x1 = (aa + bb * TAU).ravel(); xp1 = (aa - bb / TAU).ravel()
ok = (np.abs(x1) <= X) & (np.abs(xp1) <= R0); x1, xp1 = x1[ok], xp1[ok]; c1 = cls(x1, xp1); m1 = len(x1)
J = np.indices((m1,) * 4).reshape(4, -1).T; XP2 = (xp1[J] ** 2).sum(1); keep = XP2 < R2; J = J[keep]; XP2 = XP2[keep]
lx = c1[J[:, 0]] ^ c1[J[:, 1]] ^ c1[J[:, 2]] ^ c1[J[:, 3]]
print('толстые события: %d (по оси %d чисел, |x| ≤ %.0f); доли классов: %s   %.0f с' % (len(J), m1, X, ', '.join('%s %.4f' % (NAMES[q], (lx == q).mean()) for q in range(4)), time.time() - T0), flush=True)
# вес семейства мира события на метке
sh = sorted(set(np.round(y2, 9))); NW = len(sh)
FW = [(np.abs(np.load(os.path.join(WK, 'transport_w%02d_N1.npz' % w))['P']) ** 2).sum((1, 2)) / 8 for w in range(NW)]
def world_of(rb2): return max([i for i in range(NW) if sh[i] < rb2], default=-1)
order = np.argsort(y2); ys = y2[order]
def count(k, weighted):
    rk2 = R2 * TAU ** (-2 * k); out = np.zeros(4)
    ev = np.where(XP2 < rk2)[0]
    if not weighted:                                                                     # по группам одинаковых |x′|² и класса — быстро
        for q in range(4):
            yq = np.sort(y2[ly == q])
            for p in range(4):
                sel = ev[lx[ev] == p]; cnt = np.searchsorted(yq, rk2 - XP2[sel]); out[q ^ p] += cnt.sum()
        return out
    u, inv = np.unique(np.round(XP2[ev], 9), return_inverse=True)
    for gi, x2v in enumerate(u):
        w = world_of(R2 - x2v)
        if w < 0: continue
        lab = y2 < rk2 - x2v; fw = FW[w]
        per = np.array([(fw * lab * (ly == q)).sum() for q in range(4)])
        evc = lx[ev[inv == gi]]
        for p in range(4): out[np.arange(4) ^ p] += (evc == p).sum() * per
    return out
for weighted in (False, True):
    print('%s:' % ('вес семейства мира события' if weighted else 'счёт пар (событие, метка), правило Джонстона'))
    rows = []
    for k in range(4):
        r = count(k, weighted); rows.append(r)
        print('   глубина %d: всего %.4g; доли классов %s   %.0f с' % (k, r.sum(), ', '.join('%s %.4f' % (NAMES[q], r[q] / r.sum()) for q in range(4)), time.time() - T0), flush=True)
    rows = np.array(rows)
    for q in range(4):
        print('   класс %-2s: лестница %s (шаги ×%s)' % (NAMES[q], ' : '.join('%.2e' % (x / rows[0, q]) for x in rows[:, q]), ', '.join('%.0f' % (rows[i, q] / rows[i + 1, q]) if rows[i + 1, q] else '∞' for i in range(3))))
print('только тонкий класс (класс метки, толстая часть не считается):')
lx0 = lx.copy(); lx[:] = 0
for weighted in (False, True):
    rows = np.array([count(k, weighted) for k in range(4)])
    print('   %s: доли по глубинам 0–3: %s' % ('вес семейства' if weighted else 'Джонстон', ' | '.join(', '.join('%s %.3f' % (NAMES[q], rows[k, q] / rows[k].sum()) for q in range(4)) for k in range(4))), flush=True)
lx[:] = lx0
print('классы событий: готово   %.0f с' % (time.time() - T0))
