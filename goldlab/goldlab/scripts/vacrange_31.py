"""§329: дальность вакуума и раскол верх − низ (М-б). Тот же кусок, что `turnvac_31` (8/5, 4 толстые оси, тень в 4-шаре; оси кристалла — световые направления, как в 1+1).
Перенос поворота вакуумом на сдвиг: (i) по одной оси (световой), (ii) по двум осям, (iii) по трём, (iv) по всем четырём; |шаг| по каждой задействованной оси — d.
Верх/низ (шаги τ) на глубине k и «цена зрителя на состояние» s = (верх/низ − перевёрнутая плоскость)/2 — правило ждёт 2 (опыт: 2.38, §327)."""
import os, sys, itertools, numpy as np
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
from k10_31 import r_of_rho
tau = (1 + 5 ** .5) / 2; R0 = r_of_rho(0.24); R2 = R0 ** 2
p, q = 8, 5; Lp = q + p * p / q
ax = sorted(set((round(a + b * p / q, 9), round(a - b * q / p, 9)) for a in range(-6 * int(Lp) - 10, 6 * int(Lp) + 10) for b in range(-6 * int(Lp) - 10, 6 * int(Lp) + 10)
                if 0 <= a + b * p / q < Lp - 1e-9 and abs(a - b * q / p) < R0))
s1 = np.array([v[1] for v in ax]); na = len(ax)
I4 = np.array(np.meshgrid(*[np.arange(na)] * 4, indexing='ij')).reshape(4, -1).T; S = s1[I4]; keep = (S ** 2).sum(1) < R2; I4, S = I4[keep], S[keep]
grid = -np.ones((na,) * 4, int); grid[tuple(I4.T)] = np.arange(len(I4)); P = np.stack([S[:, 0] ** 2 + S[:, 1] ** 2, S[:, 2] ** 2 + S[:, 3] ** 2], 1)
def rate(sort, spec, shifts, k):
    rk2 = R2 * tau ** (-2 * k); inn = P < rk2; fl = 1 - spec
    hb = inn[:, spec] if sort == 'верх' else np.ones(len(S), bool); ha = inn[:, fl] & (inn[:, spec] if sort == 'верх' else True)
    tot = cnt = 0
    for sh in shifts:
        j = grid[tuple(((I4 + sh) % na).T)]; ok = j >= 0; tot += (hb[ok] & ha[j[ok]]).sum(); cnt += ok.sum()
    return tot / cnt
def shifts(naxes, d):
    out = []
    for axs in itertools.combinations(range(4), naxes):
        for sg in itertools.product((-1, 1), repeat=naxes):
            v = np.zeros(4, int); v[list(axs)] = d * np.array(sg); out.append(v)
    return out
k = 2
for spec in (0, 1):
    flip = np.log(rate('низ', spec, [np.zeros(4, int)], 0) / rate('низ', spec, [np.zeros(4, int)], k)) / np.log(tau) / k  # цена перевёрнутой плоскости на уровень
    print('зритель — плоскость %d; перевёрнутая плоскость стоит %.2f на уровень (k = %d)' % (spec, flip, k))
    for nax, nm in ((1, 'одна ось (свет)'), (2, 'две оси'), (3, 'три оси'), (4, 'четыре оси')):
        row = []
        for d in (1, 2, 3, 5, 8):
            sh = shifts(nax, d); u_, d_ = rate('верх', spec, sh, k), rate('низ', spec, sh, k)
            r = np.log(d_ / u_) / np.log(tau) / k if u_ > 0 else np.inf; row.append('%.2f' % ((r) / 2))
        print('   %-16s цена зрителя на состояние при d = 1, 2, 3, 5, 8: %s' % (nm, ' '.join(row)))
print('дальность вакуума: готово')
