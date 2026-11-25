"""§322: масштаб масс и вакуум. Зерно кристалла задают наведённые вакуумом связи — α и G из одной башни мод (§205, `ad_31`): обрезка M_зерна = 4.8–6.5·10¹⁷ ГэВ (шаг 5.5 ℓ_P).
Масштаб масс — номер копии от зерна: κ′ = M_зерна·τ⁻ⁿ⁰ (общий уровень первого поколения, формула §295 с ободами §316). Вакуумная пара ν^cν^c — все пять плоскостей пусты у обоих
состояний ⇒ Z = 10, D = 20 (§318) — одна полная ступень от зерна: M_R = M_зерна·τ⁻²⁰? Сверка с M_PS из связей (одна ступень Пати — Салама, поле (4,1,2), §306: 10^13.57)
и с качелями нейтрино (дираковская ν₃ = верх × |1 + 1.5·x₁| с x₁ = 0.131, §316)."""
import os, numpy as np
_D = os.path.dirname(os.path.abspath(__file__))
import sys; sys.path.insert(0, os.path.join(_D, '..', '..'))
from goldlab.physics.sm_running import yukawa_masses as masses, UQ as U, DQ as D, EL as E
from goldlab.instruments.unit import grain
tau = (1 + 5 ** .5) / 2; lt = lambda x: np.log(x) / np.log(tau); x = [0.131, 0.905, -0.980]
MG_CANON = grain(); MG_PROBE = 4.8e17   # канон — зерно из кристалла (A9); 4.8e17 — исторический пробник §205 (наведённое зерно, машина убрана §551), только сравнение чувствительности
def kappa(mu):
    m = masses(mu); mod = {}
    for s_, Dk, c in ((U, 12., 0.), (D, 8., -.5), (E, 8., 1.5)):
        for k, q in enumerate(reversed(s_)): mod[q] = tau ** (Dk * (2 - k)) * abs(1 + c * x[k])
    return np.exp(np.mean([np.log(m[q] / mod[q]) for q in U + D + E]))
for Mg in (MG_PROBE, MG_CANON):
    for nm, mu in (('M_PS 10^13.57', 10 ** 13.57), ('зерно', Mg)):
        k = kappa(mu); print('зерно %.1e ГэВ, κ′ при %-13s = %.3f МэВ ⇒ n₀ = log_τ(M_зерна/κ′) = %.2f' % (Mg, nm, k * 1e3, lt(Mg / k)))
for Mg in (MG_PROBE, MG_CANON):
    MR = Mg * tau ** -20; mt = masses(MR)['t']; mD = mt * abs(1 + 1.5 * x[0]); mnu = mD ** 2 / MR * 1e9
    print('зерно %.1e: M_R = M_зерна·τ⁻²⁰ = 10^%.2f ГэВ (связи: 10^13.57) | m_ν₃ = (%.0f ГэВ)²/M_R = %.2f эВ ⇒ майорановская связь для 0.05 эВ: %.1f' % (Mg, np.log10(MR), mD, mnu, mnu / 0.05))
for lm in (13.57, 14.0, 14.5): print('   n_R при M_R = 10^%.2f и зерне %.3e: %.2f' % (lm, MG_CANON, lt(MG_CANON / 10 ** lm)))
print('n₀ − n_R (от зерна не зависит): при M_R = 10^13.57 — %.2f' % (lt(10 ** 13.57 / kappa(10 ** 13.57))))
print('масштаб и вакуум: готово')
