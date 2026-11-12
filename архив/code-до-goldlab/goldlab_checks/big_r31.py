"""Большой мир (R = 11, H = 20, ~10⁵ событий), лёгкий атом m = 1/τ², α = 0.6, a = 0.5: единые правила (rules31). Сравнение с непрерывной
теорией (§29: с обрезкой 0.3079 / спин +0.0123; без обрезки 0.2984 / +0.0108; истинный 0.2978) и с S1 (0.3027 / +0.0114)."""
import sys, time, math, json, numpy as np
sys.path.insert(0,'/home/claude/goldlab')
from goldlab import atom31f as Af, rules31 as Ru
Af.AL=0.6; Af.A=0.5; M=1/((1+5**0.5)/2)**2; R=float(sys.argv[1]) if len(sys.argv)>1 else 11.0; H=20.0; T0=time.time(); out={}
X=Af.make_world(1.0,H,R); W=Ru.World(X,1.0,M,H,R); N=len(W.X); print('N=%d, связей %.1f на событие, %.0f с'%(N,len(W.lk)/N,time.time()-T0),flush=True)
rr=np.linalg.norm(W.X[:,1:],axis=1); Un=-Af.AL/np.sqrt(rr**2+Af.A**2)
g=3*Af.A**2/(4*math.pi)*(rr**2+Af.A**2)**-2.5          # плотность Пламмера: её потенциал ровно −α/√(r²+a²)
UL=W.field_links(g,Af.AL); late=W.X[:,0]>8
for a,b in ((0,0.5),(0.5,1),(1,2),(2,4),(4,7),(7,10)):
    k=late&(rr>=a)&(rr<b); print('  поле из связей / аналитическое при r∈[%g,%g): %.3f'%(a,b,np.mean(UL[k]/Un[k])),flush=True)
t1=time.time(); W.run(np.zeros(N)); print('один марш %.0f с'%(time.time()-t1),flush=True)
E=W.level(Un); out['E']=E; print('правила 1–4, аналитическое поле: 1s = %.4f   (%.0f с)'%(E,time.time()-T0),flush=True)
Es=W.level(Un,pauli=1.0,E0=E)-E; out['spin']=Es; print('   спиновый сдвиг %+.5f   (%.0f с)'%(Es,time.time()-T0),flush=True)
E5=W.level(UL); out['E5']=E5; print('правила 1–5, поле из связей: 1s = %.4f   (%.0f с)'%(E5,time.time()-T0),flush=True)
Es5=W.level(UL,pauli=1.0,E0=E5)-E5; out['spin5']=Es5; print('   спиновый сдвиг %+.5f   (%.0f с)'%(Es5,time.time()-T0),flush=True)
json.dump(out,open('/home/claude/code/goldlab_checks/big_r31_R%g.json'%R,'w'))
