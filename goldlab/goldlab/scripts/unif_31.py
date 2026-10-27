"""А2: где сходятся все три связи Пати — Салама (α₄ = α_L = α_R) для составов поля ломки A–D, две петли от опыта при M_Z (журнал `track31-doc` §149). Башня полных поколений
наводит одинаковые связи на своей обрезке (одинаковый индекс), поэтому связи должны сойтись не выше обрезки 5.5·10¹⁷ ГэВ (§148), а выше точки схождения — единая группа."""
import sys, math, numpy as np
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b7_31 as B7, b2_31 as B2
from fractions import Fraction as Fr
from k5b_31 import coeffs
from scipy.optimize import fsolve
for setname in ('D','B','A','C'):
    G_=[('SU',4),('SU',2),('SU',2)]; F_=[(3,['F','F','1']),(3,['F','1','F'])]; S_=[(Fr(1,2),['1','F','F'])]+[(1,B7.R[f]) for f in B7.SETS[setname]]
    b,Bm=coeffs(G_,F_,S_)
    def up(tR,tU):
        a=B2.run(B2.A0,0,tR,B2.bSM,B2.BSM); a4=a[2]; aL=a[1]; aR=(a[0]-0.4*a4)/0.6
        return B2.run(np.array([a4,aL,aR]),tR,tU,b,Bm)
    def eqs(v):
        x=up(v[0],v[1]); return [x[0]-x[1], x[1]-x[2]]
    best=None
    for tR0 in np.linspace(15,38,10):
        for tU0 in (33,36,39,41):
            try:
                sol,info,ier,msg=fsolve(eqs,[tR0,tU0],full_output=True)
            except Exception: continue
            if ier==1 and 0<sol[0]<sol[1]<45 and max(abs(e) for e in eqs(sol))<1e-6:
                best=sol; break
        if best is not None: break
    if best is None: print(setname,': единой точки α₄ = α_L = α_R нет'); continue
    x=up(*best); print('состав %s: M_R = %.2e ГэВ, единая точка M_U = %.2e ГэВ, α_U⁻¹ = %.2f'%(setname,B2.MZ*math.exp(best[0]),B2.MZ*math.exp(best[1]),x[0]))
print('А2-итог. готово')
