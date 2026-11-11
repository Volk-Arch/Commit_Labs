"""§333: профиль окна для первой ступени. Настоящий кусок 4 + 6 (как `turnpairs_31`): события — толстая тень S (4-шар, аппроксимант 5/3), метки — 5917 тонких точек окна; пара (событие, метка)
существует, если |y′|² < R² − |S|². Состояние лежит в копии глубины k, если в каждой его пустой плоскости тень < R²τ⁻²ᵏ (цвет — тонкие плоскости метки, слабые — толстые плоскости события).
Поворот через вакуум: две независимые встречи ⇒ скорость = P_до(k)·P_после(k). Ступени по сортам на k = 0 → 1, 1 → 2, 2 → 3 и недостача первой ступени против правила (верх 12, низ и лептоны 8)."""
import os, sys, numpy as np
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
from k10_31 import thin_set_r, r_of_rho
tau = (1 + 5 ** .5) / 2; R0 = r_of_rho(0.24); R2 = R0 ** 2
_, c, cp, I, _ = thin_set_r(R0, k=6, rax=R0); Y = cp[I]; ypl = np.stack([(Y[:, 2 * j:2 * j + 2] ** 2).sum(1) for j in range(3)], 1); y2 = ypl.sum(1)
p, q = 5, 3; Lp = q + p * p / q
ax = sorted(set((round(a + b * p / q, 9), round(a - b * q / p, 9)) for a in range(-6 * int(Lp) - 10, 6 * int(Lp) + 10) for b in range(-6 * int(Lp) - 10, 6 * int(Lp) + 10)
                if 0 <= a + b * p / q < Lp - 1e-9 and abs(a - b * q / p) < R0))
s1 = np.array([v[1] for v in ax]); na = len(ax)
I4 = np.array(np.meshgrid(*[np.arange(na)] * 4, indexing='ij')).reshape(4, -1).T; S = s1[I4]; S2 = (S ** 2).sum(1); keep = S2 < R2; S, S2 = S[keep], S2[keep]
tpl = np.stack([S[:, 0] ** 2 + S[:, 1] ** 2, S[:, 2] ** 2 + S[:, 3] ** 2], 1)
order = np.argsort(y2); ys = y2[order]
print('кусок 4 + 6: событий %d, меток %d' % (len(S), len(y2)))
def P(state, k):
    """доля пар (событие, метка), где состояние лежит в копии глубины k; state = (пустые цветовые, пустые слабые)"""
    rk2 = R2 * tau ** (-2 * k); col, wk = state
    lab = np.all(ypl[:, col] < rk2, 1) if col else np.ones(len(y2), bool)
    ev = np.all(tpl[:, wk] < rk2, 1) if wk else np.ones(len(S), bool)
    labc = np.concatenate([[0], np.cumsum(lab[order])]); n_all = np.searchsorted(ys, R2 - S2)   # метки события: y² < R² − S²
    num = (labc[n_all] * ev).sum(); den = n_all.sum(); return num / den
emp = lambda s: ([j for j in range(3) if s[j] == '0'], [j for j in range(2) if s[4 + j] == '0'])
sorts = {'верх': ('100|10', '011|00', 12), 'низ': ('100|01', '011|11', 8), 'лептоны': ('111|01', '000|11', 8)}
for nm, (b, a, Dr) in sorts.items():
    r = np.array([P(emp(b), k) * P(emp(a), k) for k in range(4)]); st = np.log(r[:-1] / r[1:]) / np.log(tau)
    eb, ea = emp(b), emp(a)
    print('%-8s пустых: до %d, после %d | ступени k 0→1, 1→2, 2→3: %s | недостача первой ступени %.2f (опыт: верх 0.12, низ 1.22, лептоны 0.70)' % (nm, len(eb[0]) + len(eb[1]), len(ea[0]) + len(ea[1]), ' '.join('%.2f' % v for v in st), Dr - st[0]))
print('профиль окна: готово')
