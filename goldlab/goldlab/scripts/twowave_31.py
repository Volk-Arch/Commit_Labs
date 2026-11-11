"""§320: прибор «две волны» — у состояния «до» и у состояния «после» своя волна на своей частичной копии (события, лежащие в копии глубины k в плоскостях, пустых у
этого состояния), нормированная там. Толстый кусок 4D (как `zigzag_31`): сорт решают слабые плоскости — перевёрнутая (пуста у «после») и зритель (пуст у обоих — верх, ни у кого — низ).
Основная волна на копии — постоянная (нулевая мода лапласиана на графе копии), ψ_s = 1/√N_s на событиях копии. Три способа сложить два состояния в массу:
  (1) перекрытие нормированных волн через поворот на одном событии: M = N_∩ / √(N_до · N_после);
  (2) доля событий, годных обоим (объединение условий): M = N_∩;
  (3) независимые состояния (каждое платит за свои плоскости): M = N_до · N_после.
Ступень верх/низ в шагах τ по глубинам; правило D = 2Z (опыт 12.00 / 7.75) ждёт +4 толстых (6 у верха против 2 у низа), объединение — +2."""
import os, sys, numpy as np
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
from k10_31 import r_of_rho
tau = (1 + 5 ** .5) / 2; R0 = r_of_rho(0.24); R2 = R0 ** 2
p, q = [int(v) for v in os.environ.get('PQ', '8/5').split('/')]; Lp = q + p * p / q
ax = sorted(set((round(a + b * p / q, 9), round(a - b * q / p, 9)) for a in range(-6 * int(Lp) - 10, 6 * int(Lp) + 10) for b in range(-6 * int(Lp) - 10, 6 * int(Lp) + 10)
                if 0 <= a + b * p / q < Lp - 1e-9 and abs(a - b * q / p) < R0))
s1 = np.array([v[1] for v in ax]); na = len(ax)
I4 = np.array(np.meshgrid(*[np.arange(na)] * 4, indexing='ij')).reshape(4, -1).T; S = s1[I4]; S = S[(S ** 2).sum(1) < R2]
P = np.stack([S[:, 0] ** 2 + S[:, 1] ** 2, S[:, 2] ** 2 + S[:, 3] ** 2], 1)
print('кусок 4D (аппроксимант %d/%d): точек на оси %d, событий %d' % (p, q, na, len(S)))
def masks(k, sort, spec):
    rk2 = R2 * tau ** (-2 * k); fl = 1 - spec; inn = P < rk2
    before = inn[:, spec] if sort == 'верх' else np.ones(len(S), bool)
    after = inn[:, fl] & (inn[:, spec] if sort == 'верх' else True)
    return before, after
res = {}
for spec in (0, 1):
    for sort in ('верх', 'низ'):
        for k in range(4):
            b, a = masks(k, sort, spec); Nb, Na, Ni = b.mean(), a.mean(), (b & a).mean()
            res[(spec, sort, k)] = (Ni / np.sqrt(Na * Nb), Ni, Na * Nb)
for j, nm in enumerate(('(1) перекрытие нормированных волн', '(2) объединение условий', '(3) независимые состояния')):
    for spec in (0, 1):
        st = [np.log(res[(spec, 'низ', k)][j] / res[(spec, 'верх', k)][j]) / np.log(tau) for k in range(4)]
        inc = np.diff(st)
        print('%-34s зритель — плоскость %d: верх/низ (шаги τ) %s | прирост на ступень %s' % (nm, spec, ' '.join('%.2f' % x for x in st), ' '.join('%.2f' % x for x in inc)))
print('ступени самих сортов (толстая часть, шаги τ на глубину, способ 3): верх %s, низ %s' % (
    ' '.join('%.2f' % (np.log(res[(0, 'верх', k)][2] / res[(0, 'верх', k + 1)][2]) / np.log(tau)) for k in range(3)),
    ' '.join('%.2f' % (np.log(res[(0, 'низ', k)][2] / res[(0, 'низ', k + 1)][2]) / np.log(tau)) for k in range(3))))
print('две волны: готово')
