"""Ф4 в 1+1: масса как сумма по цепочкам (Джонстон: K = ½C, вставка −m²/ρ — сумма по всем цепочкам с весом (−m²/ρ)^k/2^{k+1}) против
закрытой формы ½J0(mτ) с τ из счёта интервала (τ² = 2n/ρ) и против непрерывной формулы."""
import sys, math, numpy as np
from scipy.special import j0
sys.path.insert(0,'/home/claude/goldlab')
from goldlab import worlds as Wd
for kind in ('gold','poisson'):
    for rho in (4.0,16.0):
        w=Wd.gold11(rho,10.0) if kind=='gold' else Wd.poisson11(rho,10.0); X=w.X[np.argsort(w.X[:,0])]; N=len(X); m=1.0
        dt=X[:,0][None,:]-X[:,0][:,None]; dx=X[:,1][None,:]-X[:,1][:,None]; C=((dt>np.abs(dx))).astype(float)   # C[y,x]: y ≺ x
        n=C@C*0; n=(C.T@C.T).T   # n[y,x] = #{k: y≺k≺x}
        n=C@C   # (C@C)[y,x] = Σ_k C[y,k]C[k,x]
        tau_n=np.sqrt(2*n/rho); tau_c=np.sqrt(np.clip(dt*dt-dx*dx,0,None))
        f=np.exp(-((X[:,0]+10)**2+X[:,1]**2)); f[X[:,0]>-8]=0          # пинок внизу ромба
        # (а) цепочки: φ = ½C(f + Bφ)
        B=-m*m/rho; phi_a=np.zeros(N); s=f.copy()
        for x in range(N):
            phi_a[x]=0.5*(C[:x,x]@s[:x]); s[x]+=B*phi_a[x]
        # (б) закрытая форма по счёту; (в) по координатам
        phi_b=(0.5*j0(m*tau_n)*C).T@f; phi_c=(0.5*j0(m*tau_c)*C).T@f
        top=X[:,0]>5
        sys.path.insert(0,'/home/claude/goldlab'); from goldlab import hinv as Hv
        def freq(phi):
            ed=np.arange(-6,9,0.5); k=np.digitize(X[:,0],ed)-1; mm=(np.abs(X[:,1])<1.5)&(k>=0)&(k<len(ed)-1); y=np.bincount(k[mm],phi[mm],len(ed)-1)/np.maximum(np.bincount(k[mm],minlength=len(ed)-1),1)
            om,ga,w=Hv.pencil(y.astype(complex)[None,:],0.5,4); kk=(om>0.3)&(om<3); return om[np.nonzero(kk)[0][0]] if kk.any() else np.nan
        print('   частота (m = 1): цепочки %.4f, Бессель по счёту %.4f, Бессель по координатам %.4f'%(freq(phi_a),freq(phi_b),freq(phi_c)))
        print('%-8s ρ=%4.0f N=%5d: |цепочки − Бессель(счёт)|/|φ| = %.3f,  |цепочки − Бессель(коорд.)| = %.3f,  |счёт − коорд.| = %.3f'%(kind,rho,N,
              np.linalg.norm((phi_a-phi_b)[top])/np.linalg.norm(phi_a[top]),np.linalg.norm((phi_a-phi_c)[top])/np.linalg.norm(phi_a[top]),np.linalg.norm((phi_b-phi_c)[top])/np.linalg.norm(phi_c[top])),flush=True)
