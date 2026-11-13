"""§377: «каждый сорт меряет глубину по своим пустым плоскостям» — одно правило сразу для смешивания (CKM) и лептонного сдвига (×1.24), без подбора.
Событие — метка тонкой тени (три цветовые плоскости c₁, c₂, c₃: квадраты радиусов s_c из самих 5917 меток) и толстое событие в 4-шаре радиуса² R² − |y′|² (две слабые плоскости w₁, w₂:
(s_w1, s_w2)/A равномерно в треугольнике x + y ≤ 1 — так устроен равномерный 4-шар). Каждая метка считается один раз, толстые — долей (как C(k) автомата, §338).
Таблица битов (§295, §311): поворот L → R; пустые плоскости — нулевые биты:
  низ   100|01 → 011|11:  L пусты {c₂, c₃, w₁},  R пусты {c₁}
  верх  100|10 → 011|00:  L пусты {c₂, c₃, w₂},  R пусты {c₁, w₁, w₂}
  e     111|01 → 000|11:  L пусты {w₁},          R пусты {c₁, c₂, c₃}
ПРАВИЛО: глубина состояния — сумма квадратов теней по ЕГО пустым плоскостям; копия k — глубина < R²τ⁻²ᵏ; место поворота сорта — событие, глубокое и для L, и для R.
(1) Лептонный сдвиг: C_e(k)/C_низ(k) по поколениям — общий ли множитель и равен ли 1.24 (§354; у автомата C_e = C_низ = C(k)). Заметим: место электрона по правилу — ровно место автомата
    (тонкое — все три цветовые плоскости, толстое — одна слабая), поэтому вопрос — что правило делает с местами низа.
(2) Смешивание: волна L-состояния поколения — оболочка его копии (k без k + 1) по его L-пустым плоскостям; V_ij = ⟨верх_L,i | низ_L,j⟩. У верха и низа общие c₂, c₃, различие — w₂ против w₁."""
import os, sys, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from goldlab.instruments.thin_families import thin_set_r, r_of_rho
tau = (1 + 5 ** .5) / 2; R0 = r_of_rho(0.24); R2 = R0 * R0
_, cw, cp, I, _ = thin_set_r(R0, k=6, rax=R0); Yp = cp[I]; n = len(Yp)
sc = np.stack([(Yp[:, 2 * j:2 * j + 2] ** 2).sum(1) for j in range(3)], 1); A = R2 - sc.sum(1)
M = int(os.environ.get('MC', '3000')); rng = np.random.default_rng(1)
x, y = rng.random((2, n, M)); f = x + y > 1; x[f], y[f] = 1 - x[f], 1 - y[f]                   # равномерно в треугольнике
S = {'c1': np.repeat(sc[:, 0:1], M, 1), 'c2': np.repeat(sc[:, 1:2], M, 1), 'c3': np.repeat(sc[:, 2:3], M, 1), 'w1': x * A[:, None], 'w2': y * A[:, None]}
rk = [R2 * tau ** (-2 * k) for k in range(4)]
SORT = {'низ': (('c2', 'c3', 'w1'), ('c1',)), 'верх': (('c2', 'c3', 'w2'), ('c1', 'w1', 'w2')), 'e': (('w1',), ('c1', 'c2', 'c3'))}
depth = lambda planes: sum(S[p] for p in planes)
def places(sort):
    L, R = SORT[sort]; dL, dR = depth(L), depth(R); return np.array([((dL < r) & (dR < r)).mean(1).sum() for r in rk[:3]])
def shells(planes):
    d = depth(planes); cop = [d < r for r in rk[:4]]
    return [(cop[k] & ~cop[k + 1]).astype(float) for k in range(3)]                  # поколение 3, 2, 1
if __name__ == '__main__':
    import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..'))
    from goldlab.instruments.masses import C
    print('меток %d, толстых проб на метку %d; места автомата C(k) = %s' % (n, M, ', '.join('%.2f' % c for c in C)))
    P = {s: places(s) for s in SORT}
    for s in SORT: print('   места %-5s по правилу: %s;  к C(k) автомата: %s' % (s, ', '.join('%.3f' % c for c in P[s]), ', '.join('%.3f' % r for r in P[s] / C)))
    r = P['e'] / P['низ']; print('(1) лептон/низ C_e/C_низ по поколениям 3, 2, 1: %s — нужно один общий ≈ 1.24 (§354)' % ', '.join('%.3f' % v for v in r))
    U, D = shells(SORT['верх'][0]), shells(SORT['низ'][0])
    nU, nD = [np.sqrt(u.sum()) for u in U], [np.sqrt(d.sum()) for d in D]
    V = np.array([[(U[i] * D[j]).sum() / (nU[i] * nD[j]) for j in range(3)] for i in range(3)])[::-1, ::-1]    # строки u, c, t; столбцы d, s, b
    print('(2) смешивание — перекрытия L-оболочек верха и низа (строки u, c, t; столбцы d, s, b):')
    for row, nm in zip(V, 'uct'): print('      %s: %s' % (nm, '  '.join('%.4f' % v for v in row)))
    print('    опыт: V_ud 0.974, V_us 0.225, V_ub 0.0037; V_cs 0.973, V_cb 0.041; V_tb 0.999; суммы квадратов строк (унитарность): %s' % ', '.join('%.3f' % (row ** 2).sum() for row in V))
    print('глубина по пустым плоскостям: готово')
