"""§321: поворот через вакуум счётом событий. Частица отдаёт поворот вакууму на событии e₁ своей копии «до» (h_до(e₁) = 1) и забирает его на событии e₂ копии «после»
(h_после(e₂) = 1); вакуум — сам кристалл, он переносит поворот от e₁ к e₂ на расстояние d. Масса ∝ Σ h_до(e₁)·h_после(e₂) по парам на расстоянии d:
  d = 0 — одно событие (объединение условий, §319–320); при большом d тени e₁ и e₂ не связаны ⇒ произведение долей (правило D = 2Z, §320).
Вопрос прибора: на каком переносе d тени перестают быть связаны, и куда идёт перенос — вдоль своей цепочки (нить оси 0) или в любую сторону 4D.
Кусок — как `twowave_31` (аппроксимант 8/5 по 4 толстым осям, тень в 4-шаре). Сорт — по §318: перевёрнутая плоскость пуста у «после», зритель — у обоих (верх) или ни у кого (низ)."""
import os, sys, numpy as np
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
from k10_31 import r_of_rho
tau = (1 + 5 ** .5) / 2; R0 = r_of_rho(0.24); R2 = R0 ** 2
p, q = [int(v) for v in os.environ.get('PQ', '8/5').split('/')]; Lp = q + p * p / q
ax = sorted(set((round(a + b * p / q, 9), round(a - b * q / p, 9)) for a in range(-6 * int(Lp) - 10, 6 * int(Lp) + 10) for b in range(-6 * int(Lp) - 10, 6 * int(Lp) + 10)
                if 0 <= a + b * p / q < Lp - 1e-9 and abs(a - b * q / p) < R0))
s1 = np.array([v[1] for v in ax]); na = len(ax)
I4 = np.array(np.meshgrid(*[np.arange(na)] * 4, indexing='ij')).reshape(4, -1).T; S = s1[I4]; keep = (S ** 2).sum(1) < R2; I4, S = I4[keep], S[keep]
grid = -np.ones((na,) * 4, int); grid[tuple(I4.T)] = np.arange(len(I4))
P = np.stack([S[:, 0] ** 2 + S[:, 1] ** 2, S[:, 2] ** 2 + S[:, 3] ** 2], 1)
print('кусок 4D (%d/%d): событий %d' % (p, q, len(S)))
K = int(os.environ.get('K', '2')); rk2 = R2 * tau ** (-2 * K)
def h(sort, spec, which):
    inn = P < rk2; fl = 1 - spec
    if which == 'до': return inn[:, spec] if sort == 'верх' else np.ones(len(S), bool)
    return inn[:, fl] & (inn[:, spec] if sort == 'верх' else True)
rng = np.random.default_rng(1)
def mass(sort, spec, shifts):
    hb, ha = h(sort, spec, 'до'), h(sort, spec, 'после'); tot = 0.0; cnt = 0
    for sh in shifts:
        j = grid[tuple(((I4 + sh) % na).T)]; ok = j >= 0
        tot += (hb[ok] & ha[j[ok]]).sum(); cnt += ok.sum()
    return tot / cnt
prod = {sv: h(*sv, 'до').mean() * h(*sv, 'после').mean() for sv in (('верх', 0), ('верх', 1), ('низ', 0), ('низ', 1))}
print('глубина k = %d; «произведение долей» (правило): верх/низ = %.2f шагов τ' % (K, np.log(prod[('низ', 0)] / prod[('верх', 0)]) / np.log(tau)))
def shell(d, n=150):
    out = []
    while len(out) < n:
        v = rng.integers(-d, d + 1, 4)
        if np.abs(v).max() == d: out.append(v)
    return out
un = np.log(mass('низ', 0, [np.zeros(4, int)]) / mass('верх', 0, [np.zeros(4, int)])) / np.log(tau)
print('одно событие (d = 0, объединение): верх/низ = %.2f шагов τ' % un)
for nm, gen in (('вдоль своей нити (ось 0)', lambda d: [np.array([s_, 0, 0, 0]) for s_ in range(d, d + 4)]), ('в любую сторону 4D', shell)):
    for spec in (0, 1):
        row = []
        for d in (1, 2, 4, 8, 12):
            sh = gen(d); mu, md = mass('верх', spec, sh), mass('низ', spec, sh)
            row.append('%s' % ('%.2f' % (np.log(md / mu) / np.log(tau)) if mu > 0 else '∞'))
        print('%-26s зритель %-10s перенос d = 1, 2, 4, 8, 12 (вдоль нити — среднее по d…d+3): верх/низ %s' % (nm, 'зигзага' if spec == 0 else 'поперечный', ' '.join(row)))
for spec in (0, 1):
    sh = [v for d in (4, 8, 12) for v in shell(d, 100)]; mu, md = mass('верх', spec, sh), mass('низ', spec, sh)
    print('перенос в 4D на d = 4…12 (300 сдвигов), зритель %-10s: верх/низ %.2f (произведение долей %.2f, одно событие %.2f)' % ('зигзага' if spec == 0 else 'поперечный', np.log(md / mu) / np.log(tau), np.log(prod[('низ', spec)] / prod[('верх', spec)]) / np.log(tau), un))
print('поворот через вакуум: готово')
