"""§284: что меняется у копий мира ×τⁿ с глубиной n. Копия глубины n — события с тенью в шаре r/τⁿ (§283: это весь мир ×τⁿ).
(1) Толстое: у событий копии считаем лестницу связей ВНУТРИ копии (связь = ближайшее событие копии в будущем) — шаг по быстроте, длины², число на событие.
(2) Тонкое: сколько меток в тонком окне r/τⁿ и есть ли у них нити (окно тонкой оси — и в мире, и в тени ⇒ увеличение выталкивает метки из мира)."""
import os, sys, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from goldlab.core import crystal, precedes, r_for_density, TAU
r = r_for_density(1.0, 2)
print('(1) толстое 1+1: копия n | событий на площадь | шаг быстроты связей | длины² связей (÷τ²ⁿ) | связей у события')
for n in range(4):
    T = 10 * TAU ** n; X = crystal([(0, T), (-T, T)], r / TAU ** n); C = precedes(X)
    i = np.argmin(X[:, 0] + 10 * np.abs(X[:, 1]))  # событие у начала, в середине
    fut = np.where(C[i])[0]; link = fut[~C[np.ix_(fut, fut)].any(0)]; d = X[link] - X[i]
    eta = np.sort(np.arctanh(d[:, 1] / d[:, 0])); s2 = sorted(set(np.round((d[:, 0] ** 2 - d[:, 1] ** 2) / TAU ** (2 * n), 4)))
    print('  %d | %.4f | %.4f | %s | %d' % (n, len(X) / (2 * T * T), np.diff(eta).mean(), s2, len(link)))
from k10_31 import thin_set_r, r_of_rho
R0 = r_of_rho(0.24)
print('(2) тонкое: глубина n | меток в окне r/τⁿ (тень) | из них с нитью (≥ 2 метки на прямой вдоль оси)')
_, c, cp, I, _ = thin_set_r(R0, k=6, rax=R0); y2 = (cp[I] ** 2).sum(1)
for n in range(5):
    ls = np.where(y2 < (R0 / TAU ** n) ** 2 + 1e-9)[0]; S = set(map(tuple, I[ls])); thr = 0
    for l in ls:
        v = I[l]
        if any(tuple(list(v[:a]) + [s] + list(v[a + 1:])) in S for a in range(6) for s in range(len(c)) if s != v[a]): thr += 1
    print('  %d | %d | %d' % (n, len(ls), thr))
