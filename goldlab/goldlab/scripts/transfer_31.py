"""§409: оператор переноса итератора ×τ на тонком мире (открытая система) и что из него выходит.
L — обратный шаг итератора на метках: (L f)(y) = f(τ⁻¹·y)… удобнее прямо: метка y «переживает шаг назад», если τ⁻¹ … — здесь используется эквивалентная запись через тень: шаг назад сжимает
мир в τ раз и растягивает тень (y′ → −τ y′); метка переживает k шагов, если её тень в шаре R/τᵏ. Слабая плоскость — толстая (окно только в тени, система замкнута): её доля — мера круга (P₁).
Проверки: (1) счёт мест C(k) = ⟨1|Lᵏ|1⟩ на плоскостях частицы (тонкие + слабая плоскость) — тождество; (2) спектр L на тонких метках; (3) переживание вперёд и назад (таблица §408);
(4) пары «метка → её образ при ×τ» — матрица перехода между копиями."""
import os, sys, numpy as np
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..'))
from goldlab.instruments.thin_families import tau, R2, Yw, Yp, R0, Nt, t2, rk
lt = np.log(tau); n = len(Yw); yp = (Yp ** 2).sum(1)
P1 = lambda a, r2: (lambda u: 2 * u - u * u)(np.clip(a / r2, 0, 1))
key = {tuple(np.round(v, 6)): i for i, v in enumerate(Yw)}
img = np.array([key.get(tuple(np.round(v * tau, 6)), -1) for v in Yw])          # ×τ: метка → метка или «вытекла» (−1)
import scipy.sparse as sp
rows = np.nonzero(img >= 0)[0]; U = sp.csr_matrix((np.ones(len(rows)), (img[rows], rows)), shape=(n, n))   # (U f)(τy) = f(y): шаг вперёд
if __name__ == '__main__':
    print('меток %d; при ×τ остаются метками %d (подмир 1), неподвижная точка ×τ: %s' % (n, len(rows), [int(i) for i in range(n) if img[i] == i]))
    v = np.ones(n); surv = []
    for k in range(5): surv.append(int(v.sum())); v = U.T @ v                    # переживших k шагов (функция-индикатор, перенесённая назад)
    print('(3) переживших k шагов итератора: %s — то же, что копии 5917, 245, 13, 1' % surv)
    Uk = sp.identity(n, format='csr'); C = []
    for k in range(3):
        alive = (Uk @ np.ones(n)) > 0                                             # метки — образы k шагов (есть k-я «предыстория») = подмир k
        w = P1(R2 * tau ** (-2 * k), R2 - yp); C.append((alive * w).sum()); Uk = U @ Uk
    C = np.array(C); print('(1) счёт мест через оператор: C = %s (канон 5917, 198.767, 3.9294) ступени ×%.2f ×%.2f' % (np.round(C, 4), C[0] / C[1], C[1] / C[2]))
    ev = np.linalg.eigvals(U.toarray()) if n < 7000 else None
    nz = ev[np.abs(ev) > 1e-9]; print('(2) спектр шага на тонких метках: ненулевых собственных чисел %d — %s; остальные 0 (оператор нильпотентен вне неподвижной точки)' % (len(nz), np.round(nz, 6)))
    print('перенос: готово')
