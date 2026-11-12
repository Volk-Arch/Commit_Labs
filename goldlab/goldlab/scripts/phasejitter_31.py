"""§453: незнание тени как фаза — дрожь счёта против дрожи фаз. Наблюдатель — событие (разбросаны по миру, окно в центре); ромб Александрова T (в шагах ā), η = 0.8.
Сравниваются: дисперсия числа событий (гиперравномерна, §448) и |Σ(e^{iπσ²} − ⟨e^{iπσ²}⟩)|²/N, σ² — теневая часть разности (евклидова), среднее — по равномерному шару тени.
Запуск: python phasejitter_31.py RHO T1,T2,... (T — в единицах ā)."""
import sys, os, math, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from divergence_31 import crystal_sh, r_for_density
RHO=float(sys.argv[1]); r=r_for_density(RHO,4); A=RHO**-0.25; rng=np.random.default_rng(3); ETA=0.8
for T in [float(x)*A for x in sys.argv[2].split(',')]:
    dt,dx=T*math.cosh(ETA),T*math.sinh(ETA); hw=T/2*math.exp(ETA)+0.5; N=[];S=[];C=[]
    for _ in range(80):
        c=rng.uniform(-1e4,1e4,4); P,Q=crystal_sh([(c[k]-1,c[k]+1) for k in range(4)],r)
        if not len(P): continue
        i=np.argmin(((P-c)**2).sum(1)); o=P[i]; oq=Q[i]
        P,Q=crystal_sh([(o[0]-dt-0.2,o[0]+0.2),(o[1]-dx-hw,o[1]+hw),(o[2]-T/2-0.5,o[2]+T/2+0.5),(o[3]-T/2-0.5,o[3]+T/2+0.5)],r)
        d=P-o; e=d+np.array([dt,dx,0,0])
        m=(d[:,0]<0)&(d[:,0]**2-(d[:,1:]**2).sum(1)>1e-12)&(e[:,0]>0)&(e[:,0]**2-(e[:,1:]**2).sum(1)>1e-12)
        s2=((Q[m]-oq)**2).sum(1)                                  # σ² — теневая часть разности (евклидова)
        U=rng.normal(size=(400000,4)); U*=(r*rng.random(400000)**0.25/np.linalg.norm(U,axis=1))[:,None]   # равномерно в шаре тени
        Ex=np.exp(1j*np.pi*((U-oq)**2).sum(1)).mean()
        z=np.exp(1j*np.pi*s2); N.append(m.sum()); w=z.sum()-m.sum()*Ex; S.append(abs(w)**2); C.append(w.real**2)
    N=np.array(N,float); S=np.array(S); C=np.array(C)
    print('T=%4.1f N=%8.1f ± %5.1f (ν счёта %.3f) | |Σ(e^{iπσ²} − ⟨⟩)|²/N = %.3f (медиана %.3f) | вещественная часть: %.3f' % (T,N.mean(),N.std(),N.var()/N.mean(),(S/N).mean(),np.median(S/N),(C/N).mean()), flush=True)
