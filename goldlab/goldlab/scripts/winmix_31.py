"""§374: решающий опыт гипотезы «частица = малое окно внутри окна мира» — смешивание поколений как перекрытие окон, сдвинутых в тонкой тени.
Гипотеза. Поколение k — окно радиуса R·τ⁻ᵏ (копия кристалла: 5917, 245, 13 меток); состояние поколения — его оболочка (копия k без копии k+1), волна — ровная на метках мира.
Низ: окна с центром в нуле (как в автомате масс). Верх: те же окна, сдвинутые в тонкой тени на вектор s. Если частица — окно, то смешивание (CKM) — перекрытие оболочек верха и низа:
V_ij = ⟨верх_i(s) | низ_j(0)⟩. Свободных чисел нет, кроме сдвига s; он не подбирается непрерывно — перебираются ВСЕ метки мира как возможные центры (сдвиг на событие решётки),
и считается, сколько разных сдвигов дают все три угла сразу (контроль «сколько пробовали»). Два варианта: (А) сдвинуты все три окна; (В) окно мира (поколение 3 — сама копия 0) на месте, сдвинуты меньшие копии.
Честное «по битам»: слабый бит живёт в толстой тени, в тонкой у верха и низа сдвига нет ⇒ s = 0 ⇒ V = 1 (смешивания нет вовсе); перебор сдвигов — щедрая версия.
Проверка: |V_us| = 0.225, |V_cb| = 0.041, |V_ub| = 0.0037 вместе (×1.25), и |V_tb| > 0.95 (почти вся норма — в своих поколениях)."""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from k10_31 import thin_set_r, r_of_rho
tau = (1 + 5 ** .5) / 2; R0 = r_of_rho(0.24); R2 = R0 * R0
_, cw, cp, I, _ = thin_set_r(R0, k=6, rax=R0); Y = cp[I]; n = len(Y)
rk = [R2 * tau ** (-2 * k) for k in range(3)]
EXP = {'us': 0.2250, 'cb': 0.0410, 'ub': 0.00369}
def states(c, mode):
    """оболочки трёх поколений (3, 2, 1); А — сдвинуты все три окна, В — окно мира (поколение 3) на месте, сдвинуты меньшие копии"""
    d2 = ((Y - c) ** 2).sum(1); d0 = (Y ** 2).sum(1)
    cop = [(d0 if mode == 'В' else d2) < rk[0], d2 < rk[1], d2 < rk[2]]
    sh = [cop[0] & ~cop[1], cop[1] & ~cop[2], cop[2]]
    return [x / np.linalg.norm(x) for x in (v.astype(float) for v in sh)]
def ckm(c, mode):
    d, u = states(np.zeros(6), mode), states(c, mode)
    V = np.abs(np.array([[u[i] @ d[j] for j in range(3)] for i in range(3)]))[::-1, ::-1]   # строки u, c, t; столбцы d, s, b
    return V
hit = lambda v, x: 1 / 1.25 <= v / x <= 1.25
if __name__ == '__main__':
    print('метки мира %d; окна поколений (радиус²): %s; меток в копиях: %s' % (n, ', '.join('%.3f' % r for r in rk), ', '.join(str(int((Y ** 2).sum(1).__lt__(r).sum())) for r in rk)))
    for mode in ('А', 'В'):
        seen = {}; good = []
        for l in range(n):
            V = ckm(Y[l], mode); key = tuple(np.round(V.ravel(), 6))
            if key in seen: seen[key][1] += 1; continue
            seen[key] = [l, 1]
            us, cb, ub, tb = V[0, 1], V[1, 2], V[0, 2], V[2, 2]
            if hit(us, EXP['us']) and hit(cb, EXP['cb']) and hit(ub, EXP['ub']) and tb > 0.95: good.append(l)
        rows = sorted(seen.items(), key=lambda kv: ((Y[kv[1][0]] ** 2).sum(), kv[0]))
        print('(%s) %s: различных сдвигов (с точностью до симметрии) — %d; все три угла сразу и |V_tb| > 0.95 — %d' % (mode, 'сдвинуты все три окна' if mode == 'А' else 'окно мира на месте, сдвинуты меньшие копии', len(seen), len(good)))
        print('     |s|²     сколько  |V_us|   |V_cb|   |V_ub|    |V_tb|  |V_ud|')
        for key, (l, cnt) in rows[:40]:
            V = np.array(key).reshape(3, 3); s2 = (Y[l] ** 2).sum()
            print('    %6.3f  %6d   %.4f   %.4f   %.5f   %.4f  %.4f%s' % (s2, cnt, V[0, 1], V[1, 2], V[0, 2], V[2, 2], V[0, 0], '   ← все три' if l in good else ''))
        # лучшие по сумме логарифмических отклонений трёх углов (только для отчёта; не подгонка)
        sc = sorted(((sum(abs(np.log(max(np.array(k).reshape(3, 3)[i, j], 1e-9) / EXP[nm])) for (i, j), nm in (((0, 1), 'us'), ((1, 2), 'cb'), ((0, 2), 'ub'))), k, v[0]) for k, v in seen.items()))[:3]
        for s_, k, l in sc:
            V = np.array(k).reshape(3, 3); print('     ближе всего: |s|² = %.3f — V_us %.4f, V_cb %.4f, V_ub %.5f, V_tb %.4f (сумма |ln отклонений| %.2f)' % ((Y[l] ** 2).sum(), V[0, 1], V[1, 2], V[0, 2], V[2, 2], s_))
        nz = [np.array(k).reshape(3, 3) for k in seen if np.array(k).reshape(3, 3)[0, 0] < 0.999999]
        print('     при любом ненулевом сдвиге: |V_tb| ≤ %.3f, |V_ud| ≤ %.3f (опыт 0.999 и 0.974)' % (max(V[2, 2] for V in nz), max(V[0, 0] for V in nz)))
    print('окна частиц и смешивание: готово')
