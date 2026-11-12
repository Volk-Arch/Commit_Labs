"""§454: дрожь теневых фаз в настоящем мире 10D (ρ* = 0.24, 5917 тонких меток): события всех меток в ромбе Александрова (T в единицах решётки, η = 0.8), σ² = толстая + тонкая
теневая часть разности, k = π и 2π (при них скрытая фаза совпадает с видимой, `noise-shadow-doc`). Ожидаемое значение — точно (среднее по 4-шару через J₁, по меткам — точная сумма).
Запуск: python phasejitter10_31.py RHO T1,T2,... NOBS."""
import sys, math, numpy as np
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from divergence_31 import crystal_sh
from goldlab.world.iterate import thin_labels
RHO=float(sys.argv[1]) if len(sys.argv)>1 else 0.24; TS=[float(x) for x in sys.argv[2].split(',')] if len(sys.argv)>2 else [2,4,6]; NOBS=int(sys.argv[3]) if len(sys.argv)>3 else 40
Yw,Yp,r=thin_labels(RHO); y2=(Yp**2).sum(1); o=np.argsort(y2); Yp=Yp[o]; y2=y2[o]; L=len(y2)
rng=np.random.default_rng(5); ETA=0.8
# средняя фаза по шару 4D радиуса R вокруг центра, смещённого на oq: A(R) на сетке R
from scipy.special import j1
Rg=np.linspace(0,r,121); rho_=np.linspace(0,r,20001)[1:]; dr=rho_[1]-rho_[0]
def Agrid(oq,k):
    a=np.sqrt((oq**2).sum()); z=2*k*rho_*a; ang=np.where(z>1e-9,2*j1(z)/np.maximum(z,1e-30),1.0)
    f=rho_**3*np.exp(1j*k*(rho_**2+a*a))*ang; F=np.concatenate([[0],np.cumsum(f)*dr])          # ∫₀^R
    idx=np.minimum((Rg/dr).astype(int),len(F)-1); out=4*F[idx]/np.maximum(Rg,1e-12)**4; out[0]=np.exp(1j*k*a*a); return out
print('ρ = %.2f, r = %.3f, меток %d' % (RHO,r,L))
for T in TS:
    dt,dx=T*math.cosh(ETA),T*math.sinh(ETA); hw=T/2*math.exp(ETA)+0.5; res={math.pi:[],2*math.pi:[]}; Ns=[]
    for _ in range(NOBS):
        c=rng.uniform(-1e4,1e4,4); P,Q=crystal_sh([(c[k]-0.6,c[k]+0.6) for k in range(4)],r)
        if not len(P): continue
        i=np.argmin(((P-c)**2).sum(1)); po,oq=P[i],Q[i]
        okl=np.nonzero(y2 < r*r-(oq**2).sum())[0]; yo=Yp[rng.choice(okl)]       # метка наблюдателя (его событие должно быть в окне)
        P,Q=crystal_sh([(po[0]-dt-0.2,po[0]+0.2),(po[1]-dx-hw,po[1]+hw),(po[2]-T/2-0.5,po[2]+T/2+0.5),(po[3]-T/2-0.5,po[3]+T/2+0.5)],r)
        d=P-po; e=d+np.array([dt,dx,0,0])
        m=(d[:,0]<0)&(d[:,0]**2-(d[:,1:]**2).sum(1)>1e-12)&(e[:,0]>0)&(e[:,0]**2-(e[:,1:]**2).sum(1)>1e-12)
        Q=Q[m]; R2=r*r-(Q**2).sum(1); cnt=np.searchsorted(y2,R2,side='left')         # меток, у которых это толстое место — событие
        N=cnt.sum(); Ns.append(N)
        for k in res:
            th=np.exp(1j*k*((Yp-yo)**2).sum(1)); G=np.concatenate([[0],np.cumsum(th)])     # сумма тонких фаз по меткам с |y′|² < R²
            S=(np.exp(1j*k*((Q-oq)**2).sum(1))*G[cnt]).sum()
            A=Agrid(oq,k); Ry=np.sqrt(np.clip(r*r-y2,0,None)); w=Ry**4            # ожидаемое: метка y — 4-шар радиуса R_y, вес ∝ R_y⁴
            Ey=np.interp(Ry,Rg,A.real)+1j*np.interp(Ry,Rg,A.imag); E=(w*Ey*th).sum()/w.sum()
            res[k].append(abs(S-N*E)**2/N)
    Ns=np.array(Ns,float)
    print('T = %.1f: N = %.0f ± %.0f (ν счёта %.3f); дрожь фаз k = π: %.3f (медиана %.3f); k = 2π: %.3f (медиана %.3f)' % (T,Ns.mean(),Ns.std(),Ns.var()/Ns.mean(),np.mean(res[math.pi]),np.median(res[math.pi]),np.mean(res[2*math.pi]),np.median(res[2*math.pi])),flush=True)
