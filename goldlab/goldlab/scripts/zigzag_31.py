"""§319: прибор «поворот на двух событиях» — зигзаг в толстом куске 4D (сорт решают только толстые, слабые, плоскости; цвет у всех один, §318).
Кусок: периодический аппроксимант 5/3 по каждой из 4 толстых осей, тень в 4-шаре R (как `perstops_31`, `turnpairs_31`). Цепочка идёт зигзагом в плоскости осей (0, 1):
пришла по оси 0 (событие «до» A = T − e₀), ушла по оси 1 (событие «после» B = T + e₁). Плоскости тени: П₁ = (x′₀, x′₁) — плоскость зигзага, П₂ = (x′₂, x′₃) — поперечная.
Пустой бит ⇒ событие этого состояния лежит в копии глубины k в этой плоскости: |тень в плоскости|² < R²τ⁻²ᵏ. Сорта (§318): перевёрнутый слабый бит пуст у одного состояния
(«после»), зритель — пуст у обоих (верх) или ни у кого (низ). Варианты: (а) всё на одном событии T (объединение); (б) «до» на A, «после» на B; зритель — П₁ или П₂.
Частота поворотов p(k) = доля событий T, где условия выполнены; ступень верх/низ в шагах τ — log_τ [p_низ(k)/p_верх(k)] на каждой глубине: правило §318 ждёт 4 (два события,
зритель платит дважды) или 2 (одно событие)."""
import os, sys, numpy as np
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
from k10_31 import r_of_rho
tau = (1 + 5 ** .5) / 2; R0 = r_of_rho(0.24); R2 = R0 ** 2
p, q = [int(v) for v in os.environ.get('PQ', '5/3').split('/')]; Lp = q + p * p / q
ax = sorted(set((round(a + b * p / q, 9), round(a - b * q / p, 9)) for a in range(-6 * int(Lp) - 10, 6 * int(Lp) + 10) for b in range(-6 * int(Lp) - 10, 6 * int(Lp) + 10)
                if 0 <= a + b * p / q < Lp - 1e-9 and abs(a - b * q / p) < R0))
s1 = np.array([v[1] for v in ax]); na = len(ax)                                   # точки оси упорядочены по x; сосед — следующая (периодически)
I4 = np.array(np.meshgrid(*[np.arange(na)] * 4, indexing='ij')).reshape(4, -1).T; S = s1[I4]; keep = (S ** 2).sum(1) < R2; I4, S = I4[keep], S[keep]
key = {tuple(r): n for n, r in enumerate(I4)}
def nb(r, a, d):
    r2 = list(r); r2[a] = (r2[a] + d) % na; return key.get(tuple(r2))
A = np.array([nb(r, 0, -1) if nb(r, 0, -1) is not None else -1 for r in I4]); B = np.array([nb(r, 1, +1) if nb(r, 1, +1) is not None else -1 for r in I4])
ok = (A >= 0) & (B >= 0); T = np.where(ok)[0]; A, B = A[ok], B[ok]
pl = lambda idx, j: S[idx, 2 * j] ** 2 + S[idx, 2 * j + 1] ** 2                  # квадрат тени в плоскости j (0 — зигзаг, 1 — поперечная)
print('кусок 4D: точек на оси %d, событий %d, зигзагов (есть и «до», и «после») %d' % (na, len(S), len(T)))
print('сосед по оси сдвигает тень только по своей оси: |Δx′| = %s' % np.round(sorted(set(np.round(np.abs(np.diff(s1)), 3)))[:4], 3))
def rate(k, sort, spec, two):
    rk2 = R2 * tau ** (-2 * k); fl = 1 - spec
    before, after, turn = (A, B, T) if two else (T, T, T)
    c = pl(after, fl) < rk2                                                         # перевёрнутый слабый бит пуст у «после»
    if sort == 'верх': c &= (pl(before, spec) < rk2) & (pl(after, spec) < rk2)     # зритель пуст у обоих
    return c.mean()
for two, nm in ((False, 'одно событие (объединение)'), (True, 'два события: «до» A, «после» B')):
    for spec in (0, 1):
        st = []
        for k in range(4):
            pu, pd = rate(k, 'верх', spec, two), rate(k, 'низ', spec, two); st.append(np.log(pd / pu) / np.log(tau) if pu > 0 else np.inf)
        print('%-32s зритель в плоскости %s: верх/низ по глубинам k = 0…3 (шаги τ): %s' % (nm, 'зигзага' if spec == 0 else 'поперечной', ' '.join('%.2f' % x for x in st)))
# асимптотика: доля одной плоскости в 4-шаре P(ρ² < r²) = 2u − u², u = r²/R² ⇒ τ¹ на первом шаге, τ² глубже
print('доля одной плоскости в 4-шаре по глубинам (шаги τ): %s' % ' '.join('%.2f' % (np.log((2 * u - u * u) / (2 * u / tau ** 2 - (u / tau ** 2) ** 2)) / np.log(tau)) for u in (tau ** (-2 * k) for k in range(4))))
print('зигзаг: готово')
