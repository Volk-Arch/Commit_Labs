"""Полный Дирак на кристалле — точный no-pair метод (перенос dirac31/levels31/zeeman31, блок G, §653).
Прежний правильный метод (§9/12/19/22): малая компонента исключается ТОЧНО — (E−m−V)φ = σ·p[1/(E+m−V)]σ·p φ, самосогласованно по E
(dirac_pauli); кулон — решёточная функция Грина G (не самопальная регуляризация); точный импульс решётки (синк, без двойников);
кубическая группа поднята в SU(2) (j=3/2 квартет Γ8). Спин не задан отдельно — g=2 и релятивистская поправка выходят сами (dirac_pauli_B).
Кристалл задаёт шаг счёта ā (плотность среза) и a₀/ā (разрешение атома); тонкая структура сходится к Дираку как ā² (§19).
Запуск: python dirac_full_crystal31.py [KAP=0.5] [A0=2] [NG=28]."""
import os, sys, math, time
import numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.world.slice import slice_build, slice_cache
from goldlab.physics.lattice_qm import dirac_pauli, dirac_pauli_B, dirac_ref, g_breit, g_dirac, dirac_2p_split
T0 = time.time()
kap = float(os.environ.get('KAP', '0.5')); a0 = float(os.environ.get('A0', '2')); Ng = int(os.environ.get('NG', '28'))
rho = float(os.environ.get('RHO', '1'))
S = slice_build(rho, 12, 9, 3, cache=slice_cache(os.environ.get('GOLDLAB_WORK', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'work')), rho, 12, 9, 3))
abar = S['g']   # шаг счёта кристалла ā = ρ^{-1/4}
m = 1 / (kap * a0); u = m * kap * kap
print('полный Дирак на кристалле: шаг счёта ā=%.3f (ρ=%g), a₀/ā=%.2f, κ=%.2f, окно %d³' % (abar, rho, a0, kap, Ng), flush=True)
# тонкая структура: точный no-pair
r1 = dirac_ref(1, 0.5, m, kap); r2 = dirac_ref(2, 0.5, m, kap); r3 = dirac_ref(2, 1.5, m, kap)
lev = dirac_pauli(Ng, m, kap, [r1 - 0.02 * u, 0.5 * (r2 + r3), r3 + 0.02 * u], list(range(8)), k=10)
lev = np.sort(lev)
print('  no-pair уровни E−m: %s   %.0f с' % (' '.join('%.5f' % (v - m) for v in lev), time.time() - T0), flush=True)
print('  Дирак-эталон: 1s½ %.5f, 2p½ %.5f, 2p3/2 %.5f' % (r1 - m, r2 - m, r3 - m), flush=True)
print('  1s кристалл/Дирак = %.3f' % ((lev[0] - m) / (r1 - m)), flush=True)
# тонкое 2p3/2−2p½ — ИДЕНТИФИКАЦИЯ мультиплетов (§836, dirac_2p_split): p-состояния по |φ(0)|², 2p½ Γ6-двойка / 2p3/2 Γ8-квартет.
# наивное lev[5]−lev[3] = 2p½−2s½ (контакт s-состояния, §835 баг) — НЕ используется. Box-сходимость (конечный мир):
sp_a, e2ph_a, e2p32_a = dirac_2p_split(Ng, m, kap)
Ng_b = int(round(Ng * 40.0 / 28.0)); sp_b, e2ph_b, e2p32_b = dirac_2p_split(Ng_b, m, kap)
print('  2p тонкое расщепление (идентификация §836): box%d=%.5f box%d=%.5f / Дирак %.5f (box%d/Дирак=%.3f)' % (
    Ng, sp_a, Ng_b, sp_b, r3 - r2, Ng_b, sp_b / (r3 - r2)), flush=True)
print('  2p½ E−m box%d=%.5f box%d=%.5f (Дирак %.5f); 2p3/2 box%d=%.5f box%d=%.5f (Дирак %.5f)' % (
    Ng, e2ph_a, Ng_b, e2ph_b, r2 - m, Ng, e2p32_a, Ng_b, e2p32_b, r3 - m), flush=True)
# g-фактор: точный no-pair в поле B (спин выходит сам)
b = 1e-3; qB = b * m * m
e = dirac_pauli_B(Ng, m, kap, qB, [r1 - 0.02 * u, r1, r1 + 0.02 * u], [0, 1], k=4)
g = (e[1] - e[0]) / (qB / (2 * m))
print('  g-фактор 1s½ = %.4f (Брейт %.4f, %+.2f%%; нерелятивистски 2)   %.0f с' % (g, g_breit(kap), 100 * (g / g_breit(kap) - 1), time.time() - T0), flush=True)
print('полный Дирак: готово', flush=True)