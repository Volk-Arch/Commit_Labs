"""А2-нейтрино: состав поля ломки B (одна пара (10,1,3)), при котором связи сходятся ниже обрезки и выше границы распада протона (§149): M_R из схождения, дираковская масса
ν₃ = m_t, поднятая бегом СМ (одна петля, как `b7_31`) к M_R, майорановская масса f·M_R (f = 1) ⇒ m_ν₃ (журнал `track31-doc` §149)."""
import os, sys, math, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy.integrate import solve_ivp
from ytop31 import gauge_at, rge
import b2_31 as B2
for MR in [float(x) for x in os.environ.get('MRS', '9.11e10,1.4e11').split(',')]:
    g0 = gauge_at(172.7); sol = solve_ivp(rge, (math.log(172.7 / B2.MZ), math.log(MR / B2.MZ)), [*g0, 0.94, 0.0], rtol=1e-9); yt = sol.y[3, -1]
    mD = yt * 246.22 / math.sqrt(2); mnu = mD ** 2 / MR * 1e9
    print('M_R = %.2e ГэВ: y_t(M_R) = %.3f ⇒ m_D(ν₃) = %.0f ГэВ ⇒ m_ν₃ = %.3f эВ (f = 1; опыт √Δm²_атм ≈ 0.050)' % (MR, yt, mD, mnu), flush=True)
