"""Тождество Уорда как опыт: свободная частица + постоянная вставка b на каждом событии. Если пропагатор кристалла «складывается» правильно,
(I − G·b/ρ)⁻¹G — это частица с m² − b: частота покоя ω² = ω0² − b·w, w = 1 (вес частицы). Мерим w (в 1+1 это pair_physical, «вес частицы»)."""
import sys, os, math, numpy as np
sys.path.insert(0,'/home/claude/goldlab'); sys.path.insert(0,'/home/claude/code/algebra')
os.environ['AE']='0.0'
src=open('he_lin.py').read(); exec(src.split("def phi_of(E):")[0]); exec('def binned'+src.split('def binned')[1].split('def lev_hinv')[0])
f=np.where(minimal,np.exp(-0.3*r),0.0); Gf=G@f
def lev(b):
    A=np.eye(n)-G*(b/rho); ph=solve_triangular(A,Gf,lower=True,unit_diagonal=True,check_finite=False)
    Y=np.array([binned(t[sel&(kk==k)],ph[sel&(kk==k)].astype(complex)) for k in range(6)])
    om_,ga_,w_=Hv.pencil(Y,0.25,10); msk=(om_>0.3*m)&(om_<2*m)&(np.abs(ga_)<0.2); return om_[np.nonzero(msk)[0][0]], om_[:5],w_[:5]/w_[0]
o0,a,b_=lev(0.0); print('m=%.3f: свободная мода ω0 = %.4f (моды %s)'%(m,o0,np.round(a,3)),flush=True)
for b in (-0.2,-0.1,0.1,0.2):
    o,_,_=lev(b); print('   b = %+.2f: ω = %.4f, ω² − ω0² = %+.4f → вес w = %.3f'%(b,o,o*o-o0*o0,-(o*o-o0*o0)/b),flush=True)
