"""Тождество Уорда на кристалле: калибровочная инвариантность (δE = δU) ⇔ (1/ρ)·Σ_z K(x,z)K(z,y) = −∂K/∂m² = J0(mτ)/(8π) для каждой пары.
При m = 0 это ровно «свет в квадрате = счёт»: N2·c²/ρ·8π = N2/(3π) → 1 (§40). Мерим отношение W по размеру интервала n (число событий внутри)."""
import sys, math, numpy as np
sys.path.insert(0,'/home/claude/goldlab')
from goldlab import worlds as Wd
from scipy.special import j0, j1
rho=float(sys.argv[1]) if len(sys.argv)>1 else 1.0; H=float(sys.argv[2]) if len(sys.argv)>2 else 12.0
X=Wd.gold31(rho,'diamond',H=H).X; X=X[np.argsort(X[:,0],kind='stable')]; n=len(X); c=math.sqrt(rho)/(2*math.pi*math.sqrt(6))
d=X[:,None,:]-X[None,:,:]; u=d[...,0]**2-(d[...,1:]**2).sum(-1); C=((d[...,0]>0)&(u>1e-12)); tau=np.sqrt(np.maximum(u,0)); del d
Cf=C.astype(np.float64); Nn=Cf@Cf; L=C&(Nn==0)
print('N=%d, ρ=%g'%(n,rho))
for m in (0.0,0.5,1.0):
    K=np.where(C,-m*j1(m*tau)/(4*np.pi*np.maximum(tau,1e-12)),0.0); K[L]+=c
    KK=(K@K)/rho; ref=j0(m*tau)/(8*np.pi); W=np.where(C,KK/ref,np.nan)
    edges=[0,1,2,4,8,16,32,64,128,256,512,1e9]; out=[]
    for a,b in zip(edges[:-1],edges[1:]):
        s=C&(Nn>=a)&(Nn<b)&(np.abs(ref)>0.02/(8*np.pi))
        if s.sum()>20: out.append('n∈[%g,%g): %.3f (%d)'%(a,b,np.median(W[s]),s.sum()))
    print('m=%.1f:'%m,'; '.join(out),flush=True)
