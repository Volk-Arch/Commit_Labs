"""§452: монетка по родословной, где единственная нелинейность — окно. Наблюдатели разбросаны по миру (окно в центре), ромб Александрова, η = 0.8.
Монетки: чётность глубины родословной; дробная часть глубины·τ; «полоски» — дробная часть 10·τ^a·|x′| (тень корня родословной, множитель 10 — произвольный, мелкость полосок).
Вопрос: держится ли ν (дисперсия/N) при росте N — или гиперравномерность её гасит (§448, §451)."""
import sys, os, math, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from goldlab.instruments.jitter import crystal_sh, diamond
from goldlab.world.core import r_for_density, TAU
r=r_for_density(1.0,4); rng=np.random.default_rng(2); ETA=0.8
def depth(Q):                 # сколько предков подряд (родословная назад до выхода из окна)
    a=np.zeros(len(Q),int); y2=(Q**2).sum(1)
    for k in range(1,40): a+= y2 <= r*r*TAU**(-2*k)
    return a
coins={'чётность глубины родословной':lambda Q: depth(Q)%2==0,
       'глубина · золотое (дробная часть < ½)':lambda Q: ((depth(Q)*TAU)%1)<0.5,
       'кошка по родословной: дробная часть τ^a·|x′|·10 < ½':lambda Q: ((np.sqrt((Q**2).sum(1))*TAU**depth(Q)*10)%1)<0.5}
for T in (8.0,16.0,24.0):
    dt,dx=T*math.cosh(ETA),T*math.sinh(ETA); hw=T/2*math.exp(ETA)+0.5; R={k:[] for k in coins}
    for _ in range(100):
        c=rng.uniform(-1e4,1e4,4); P,Q=crystal_sh([(c[k]-1,c[k]+1) for k in range(4)],r)
        if not len(P): continue
        o=P[np.argmin(((P-c)**2).sum(1))]
        P, Q, m, d = diamond(o, T, ETA, r)
        for k,f in coins.items(): R[k].append((m&f(Q)).sum())
    print('T=%.0f:'%T, '; '.join('%s: N=%.0f ν=%.3f'%(k,np.mean(v),np.var(v)/np.mean(v)) for k,v in R.items()), flush=True)
