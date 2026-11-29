"""МАСШТАБ КОНФАЙНМЕНТА ИЗ ВЫВЕДЕННОЙ СВЯЗИ — бег RG вниз и экспоненциальная чувствительность (§872, трубка YM / A4).
Вывод Λ_КХД из связи кристалла: α₃⁻¹ на шаге (геометрия тени, §97/§746) бежит ВНИЗ (КХД 2 петли, пороги nf=6→5→4→3)
до ИР-полюса α⁻¹=0 = Λ. Контроль: опыт α_s(M_Z)=0.118 бежит вниз → Λ≈0.4 ГэВ; опыт M_Z→M_P вверх → α₃⁻¹ на шаге (§747).
СУТЬ: Λ ~ μ·exp(−2π·α⁻¹/b₀) — размерная трансмутация, связь входит в ЭКСПОНЕНТУ. Недобор связи ~15% (геометрия 45.1 против
бега 52.9) даёт ~2 порядка ошибки Λ (кристалл Λ≈33 ГэВ против 0.39). Масштаб струны/трубки НЕ выводится, пока связь не точна:
для Λ в пределах ×2 нужна точность связи δα⁻¹≈b₀·ln2/2π≈0.8 (~1.5%), не ~15%. Запуск: python ym_lambda31.py [RHOS=0.24]."""
import os as _os, sys as _sys, math, time
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from goldlab.physics import sm_running as SM
from goldlab.instruments import unit as U
T0 = time.time()
RHOS = float(_os.environ.get('RHOS', '0.24'))
s = U.stats(RHOS); conv = (U.X_UNIT / s['a4']) ** 2
ai3_step = s['y2'] * conv / 4                                   # выведенная α₃⁻¹ на шаге (геометрия тени)
up = SM.run(SM.A0, 0, math.log(SM.MP / SM.MZ), SM.bSM, SM.BSM)  # контроль вверх: опыт M_Z→M_P (§747)
ai_step_exp = float(up[2]); gap = 100 * abs(ai_step_exp - ai3_step) / ai_step_exp
print('ym_lambda31 связь на шаге: геометрия α₃⁻¹=%.2f, бег опыта M_Z→M_P α₃⁻¹=%.2f (расхождение %.1f%%); опыт при M_Z α_s=%.4f   %.0f с'
      % (ai3_step, ai_step_exp, gap, 1 / SM.A0[2], time.time() - T0), flush=True)

def qcd_sol(mu0, mu1, ai0, nf):
    b0 = 11 - 2 * nf / 3.0; b1 = 102 - 38 * nf / 3.0
    b = np.array([-b0]); B = np.array([[-b1]])
    f = lambda t, ai: -(b + B @ (1 / ai) / (4 * math.pi)) / (2 * math.pi)
    return solve_ivp(f, (math.log(mu0), math.log(mu1)), [ai0], rtol=1e-11, atol=1e-13, dense_output=True, max_step=0.05)

def ai_at(sol, mu): return float(sol.sol(math.log(mu))[0])

def lambda_from(ai_MZ):
    mb, mc = 4.18, 1.27; ai = ai_MZ
    for mu_a, mu_b, nf in [(SM.MZ, mb, 5), (mb, mc, 4), (mc, 0.03, 3)]:
        sol = qcd_sol(mu_a, mu_b, ai, nf); lo = ai_at(sol, mu_b)
        if lo <= 0: return brentq(lambda m: ai_at(sol, m), mu_b, mu_a, xtol=1e-6)
        ai = lo
    return float('nan')

Lam_exp = lambda_from(SM.A0[2])
mu_step = SM.MP / (math.pi * math.sqrt(2))                    # шаг ā₄=π√2·ℓ_P ⇒ обрезка 1/ā₄
sol = qcd_sol(mu_step, SM.MZ, ai3_step, 6); ai_MZ = ai_at(sol, SM.MZ)
if ai_MZ <= 0:
    Lam_cr = brentq(lambda m: ai_at(sol, m), SM.MZ, mu_step, xtol=1e-6); pole_above_MZ = True
else:
    Lam_cr = lambda_from(ai_MZ); pole_above_MZ = False
ratio = Lam_cr / Lam_exp
b0_step = 7.0; dlnL_dai = 2 * math.pi / b0_step               # |dlnΛ/dα⁻¹| на шаге (1 петля)
prec_factor2 = b0_step * math.log(2) / (2 * math.pi)          # δα⁻¹ для Λ в пределах ×2
print('ym_lambda31 Λ_КХД (ИР-полюс α⁻¹=0, пороги nf 6→5→4→3): опыт α_s(M_Z)=0.118 → Λ=%.3f ГэВ; связь кристалла (шаг=1/ā₄) → Λ=%.2f ГэВ (×%.0f к опыту%s)   %.0f с'
      % (Lam_exp, Lam_cr, ratio, ', полюс выше M_Z' if pole_above_MZ else '', time.time() - T0), flush=True)
print('ym_lambda31 чувствительность: |dlnΛ/dα₃⁻¹|=2π/b₀=%.2f на единицу связи; расхождение %.1f%% (Δα⁻¹=%.2f) → Λ ×%.0f; для Λ в пределах ×2 нужна точность связи δα₃⁻¹≈%.2f (~%.1f%%), не %.0f%% — масштаб струны/трубки заблокирован точностью связи (§97 → A4)   %.0f с'
      % (dlnL_dai, gap, ai_step_exp - ai3_step, ratio, prec_factor2, 100 * prec_factor2 / ai_step_exp, gap, time.time() - T0), flush=True)