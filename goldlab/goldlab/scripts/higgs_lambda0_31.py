"""§471, §506: бозон 125 — у тени нет потенциала внутри окна (тени событий кристалла распределены в окне равномерно — теорема о равнораспределении для
сечения-проекции; ни одно положение тени не выделено), значит у скаляра на обрезке нет самодействия: λ(Λ) = 0; всё λ ниже обрезки наводят повороты (топ) и
калибровочные поля. Масса бозона — бег СМ вниз (готовая физика): полные две петли и ведущие три (NNLO), входы при μ = M_t — подгонки Buttazzo и др. 2013.
Сверка счёта: λ(M_Pl) при M_h = 125.15, M_t = 173.34, α_s = 0.1184 — литература −0.0143.
Обрезки мира: ступень первой пары 4.2·10¹³ ГэВ (выше неё дираковских поворотов нет, §435, §444) и зерно 6.3·10¹⁷."""
import os, sys, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from scipy.optimize import brentq
from goldlab.physics.sm_running import lam_at, lam_zero_scale, mh_pole, MT_REF, AS_REF
print('сверка: λ(M_Pl) при 125.15 / 173.34 / 0.1184 = %.4f (Buttazzo 2013: −0.0143)' % lam_at(1.22e19, 125.15, 173.34, 0.1184))
for lp in (1, 2, 3): print('петель %d: λ проходит ноль на %.2e ГэВ при M_h = 125.20, M_t = %.2f' % (lp, lam_zero_scale(loops=lp), MT_REF))
print('M_h, если λ(Λ) = 0 (полюсная, ГэВ; M_t = %.2f ± 0.29, α_s = %.4f ± 0.0009):' % (MT_REF, AS_REF))
for L in (1e10, 4.2e13, 6.3e17, 1.22e19):
    m0 = mh_pole(L); dt = abs(mh_pole(L, MT_REF + 0.29) - m0); da = abs(mh_pole(L, a_s=AS_REF + 0.0009) - m0); th = np.hypot(0.0003 / 0.00206, 0.09 * dt / 0.29)
    print('   Λ = %.1e: M_h = %.2f ± %.2f (M_t) ± %.2f (α_s) ± %.2f (теор.) = %.2f ± %.2f' % (L, m0, dt, da, th, m0, np.sqrt(dt * dt + da * da + th * th)))
L = 4.2e13
print('на ступени пары (чистый СМ) при опытной M_h = 125.20: λ(Λ) = %.4f; для 125.20 нужно M_t = %.2f или обрезка 10^%.2f ГэВ'
      % (lam_at(L), brentq(lambda mt: mh_pole(L, mt) - 125.20, 165, 175), brentq(lambda lg: mh_pole(10 ** lg) - 125.20, 9, 13.6)))
# G15 §906: полный бег с Пати–Саламом PS-D выше M_R = 4.4e13 до шага кристалла M_UV (где λ(M_UV) = 0 — окно плоское!)
from goldlab.physics.sm_running import mh_pole_ps, MP, ps_chain, PS_SETS
import math
_, Mst_ps, _ = ps_chain(PS_SETS['D'])
for lbl, muv in (('зерно M_P/(π√2)', MP / (math.pi * math.sqrt(2))), ('шаг PS-D', Mst_ps)):
    mh_p, lam_mr, mr_ps, _ = mh_pole_ps(muv)
    dt_p = abs(mh_pole_ps(muv, Mt=MT_REF + 0.29)[0] - mh_p)
    da_p = abs(mh_pole_ps(muv, a_s=AS_REF + 0.0009)[0] - mh_p)
    err_p = math.hypot(dt_p, da_p)
    print('PS-D выше M_R=%.2e, λ(%s = %.2e)=0: M_h = %.2f ± %.2f ГэВ (опыт 125.20, λ(M_R)=%+.4f)' % (
        mr_ps, lbl, muv, mh_p, err_p, lam_mr))
