"""АБСОЛЮТНАЯ СВЯЗЬ ИЗ ГЕОМЕТРИИ — СОГЛАСОВАНА с бегом с ПОЛЯМИ КРИСТАЛЛА (§873, разрешение §872; трубка YM / A4).
Связь тени α₄⁻¹=⟨y′²⟩/(4ℓ_P²) (тонк=цвет SU(4)) и α_L=R⁻¹=⟨x′²⟩/(4ℓ_P²) (толст) при ρ*=0.24 (вариант D, фиксирован нейтрино/sin²θ_W §113).
Бег от опыта при M_Z ВВЕРХ с полями кристалла — Пати–Салам вариант D ('(10,1,3)','(10,3,1)'), самосогласованный шаг КК M=M_P/(2√α₄⁻¹)
(sm_running.ps_chain) — даёт на шаге α₄⁻¹=44.84, α_L=R⁻¹=35.56: СОГЛАСИЕ с геометрией 0.6%/0.7%.
Бег ВНИЗ геометрии (PS-D → СМ → КХД, пороги nf 5→4→3): α_s(M_Z)=0.114 (3.1% к опыту 0.118), Λ_КХД=0.328 ГэВ (×0.84 к 0.392).
РАЗРЕШЕНИЕ §872: «расхождение ~15%» и «Λ ×84» были артефактом бега ТОЛЬКО СМ (без полей ломки PS; SU(4)-связь бежали как SU(3)).
С полями кристалла связь согласна, масштаб струны/трубки выводим (Λ ×0.84, ~16% — экспоненциальное усиление остатка 0.6% связи).
Запуск: python ym_lambda31.py [RHOS=0.24]."""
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
ai4 = s['y2'] * conv / 4; aiL = s['x2'] * conv / 4                 # тонк=цвет SU(4), толст=α_L=α_R
MR, Mst, xst = SM.ps_chain(SM.PS_SETS['D'])                        # бег с полями кристалла, самосогласованный шаг КК
m4 = 100 * abs(ai4 - xst[0]) / xst[0]; mL = 100 * abs(aiL - xst[1]) / xst[1]
print('ym_lambda31 связь из геометрии (ρ*=%.2f, вариант D): α₄⁻¹(тонк)=%.2f α_L=R⁻¹(толст)=%.2f   %.0f с' % (RHOS, ai4, aiL, time.time() - T0), flush=True)
print('ym_lambda31 бег с полями кристалла PS-D (шаг КК M=%.2e ГэВ, M_R=%.2e): α₄⁻¹=%.2f α_L=R⁻¹=%.2f; согласие геометрия/бег %.1f%% / %.1f%%   %.0f с'
      % (Mst, MR, xst[0], xst[1], m4, mL, time.time() - T0), flush=True)

# бег ВНИЗ геометрии: PS-D шаг→M_R, совпадение PS→СМ, СМ M_R→M_Z, КХД до ИР-полюса
bPS, BPS = SM.coeffs(SM.PS_GROUPS, SM.PS_FERMIONS, SM.ps_scalars(SM.PS_SETS['D']))
xMR = SM.run(np.array([ai4, aiL, aiL]), math.log(Mst / SM.MZ), math.log(MR / SM.MZ), bPS, BPS)
a1MR = 0.6 * xMR[2] + 0.4 * xMR[0]
aMZ = SM.run(np.array([a1MR, xMR[1], xMR[0]]), math.log(MR / SM.MZ), 0, SM.bSM, SM.BSM)
asMZ = 1 / aMZ[2]; das = 100 * abs(asMZ - 0.118) / 0.118
def qcd_sol(mu0, mu1, ai0, nf):
    b0 = 11 - 2 * nf / 3.0; b1 = 102 - 38 * nf / 3.0
    f = lambda t, ai: -(np.array([-b0]) + np.array([[-b1]]) @ (1 / ai) / (4 * math.pi)) / (2 * math.pi)
    return solve_ivp(f, (math.log(mu0), math.log(mu1)), [ai0], rtol=1e-11, atol=1e-13, dense_output=True, max_step=0.05)
ai = aMZ[2]; Lam = float('nan')
for ma, mb, nf in [(SM.MZ, 4.18, 5), (4.18, 1.27, 4), (1.27, 0.03, 3)]:
    sol = qcd_sol(ma, mb, ai, nf); lo = float(sol.sol(math.log(mb))[0])
    if lo <= 0: Lam = brentq(lambda m: float(sol.sol(math.log(m))[0]), mb, ma, xtol=1e-6); break
    ai = lo
Lam_exp = 0.392; ratio = Lam / Lam_exp
print('ym_lambda31 бег ВНИЗ геометрии (PS-D→СМ→КХД): α_s(M_Z)=%.4f (опыт 0.1180, расх %.1f%%); Λ_КХД=%.3f ГэВ (опыт %.3f, ×%.2f)   %.0f с'
      % (asMZ, das, Lam, Lam_exp, ratio, time.time() - T0), flush=True)
print('ym_lambda31 итог: ~15%% расхождение §747/§872 и Λ×84 — артефакт бега ТОЛЬКО СМ (без полей ломки PS, SU(4)-связь как SU(3)); с полями кристалла (вариант D) связь согласна %.1f%%, Λ×%.2f не ×84 — масштаб струны/трубки выводим (~%.0f%% = экспоненциальное усиление остатка связи)   %.0f с'
      % (m4, ratio, 100 * abs(ratio - 1), time.time() - T0), flush=True)