"""Ф8, второй шаг (вариант без срезов; пинок положительной частоты — источник на окне t < 4 с фазой e^{−i(m1t1+m2t2)}, чтобы не будить смешанные ветви (+,−)): две частицы на порядке P×P, свободно — G1⊗G2 (у каждой своя масса), взаимодействие — вставка на парах
почти одновременных событий |t1 − t2| < Δ/2 (окно по часам центра масс), B = κ·4·m1·m2·V(r12)/(ρ²Δ). Марш по x1 (внешний), строка ψ(x1,·) =
Σ G1(x1,y1)·V(y1,·), V(y1,·) = S(y1,·)G2ᵀ; S живёт в полосе одновременности — стоимость ~N³/2 в BLAS, а не N⁴.
Проверка: связь пары против одной частицы приведённой массы μ в том же поле, тем же прибором (малый мир, плотные матрицы)."""
import sys, math, time, numpy as np
sys.path.insert(0,'/home/claude/goldlab')
from goldlab import worlds as Wd, hinv as Hv
from scipy.special import j1
PF=True; Tk=4.0; rho=1.0; al=float(__import__('os').environ.get('ALPHA','0.8')); a=0.5; H=12.0; R=5.0; Dl=0.4; T0=time.time(); c=math.sqrt(rho)/(2*math.pi*math.sqrt(6))
X=Wd.gold31(rho,'cylinder',H=H,Rc=R,Rs=50.0).X; X=np.ascontiguousarray(X[np.argsort(X[:,0],kind='stable')]); n=len(X); t=X[:,0]-X[:,0].min()
Cb=np.zeros((n,n),bool)
for i0 in range(0,n,2000):
    d=X[i0:i0+2000,None,:]-X[None,:,:]; Cb[i0:i0+2000]=((d[...,0]>0)&(d[...,0]**2-(d[...,1:]**2).sum(-1)>1e-12))
Cf=Cb.astype(np.float32); L=Cb&((Cf@Cf)==0); del Cf
TAU=np.zeros((n,n),np.float32)
for i0 in range(0,n,2000):
    d=X[i0:i0+2000,None,:]-X[None,:,:]; TAU[i0:i0+2000]=np.sqrt(np.maximum(d[...,0]**2-(d[...,1:]**2).sum(-1),0))
r=np.linalg.norm(X[:,1:],axis=1)
def Gm(m):
    G=np.where(Cb,-m*j1(m*TAU)/(4*np.pi*np.maximum(TAU,1e-12)),0.0); G[L]+=c; return G       # G[x,y], y ≺ x
print('N=%d   %.0f с'%(n,time.time()-T0),flush=True)
def read(Y,dtb,target,tag,lo=0.7,hi=2.0):
    k0=int((Tk+0.5 if PF else 1.5)/dtb); om,ga,w=Hv.pencil(Y[:,k0:-1],dtb,10); ok=(np.abs(om)>lo*target)&(np.abs(om)<hi*target)&(np.abs(ga)<0.3)&(np.abs(w)>0.05*np.abs(w).max())
    print('      %s моды: '%tag+' '.join('%+.3f/%+.2f/%.2g'%(o,g,a_) for o,g,a_ in zip(om,ga,w)),flush=True)
    return abs(om[np.nonzero(ok)[0][0]]) if ok.any() else np.nan
def chan(vals,dist,tim,nsh=5,Rmax=5.0,dtb=0.5):
    sh=np.linspace(0,Rmax,nsh+1); nb=int(tim.max()/dtb)+1; kb=np.minimum((tim/dtb).astype(int),nb-1); b=np.digitize(dist,sh)-1; ok=(b>=0)&(b<nsh)
    Y=np.zeros((nsh,nb),complex); C_=np.zeros((nsh,nb)); np.add.at(Y,(b[ok],kb[ok]),vals[ok]); np.add.at(C_,(b[ok],kb[ok]),1)
    return Y/np.maximum(C_,1)*(4/3*np.pi*(sh[1:]**3-sh[:-1]**3))[:,None], dtb
def single(m,coupled,ref=None):
    G=Gm(m); V=-al/np.sqrt(r*r+a*a); B=-2*m*V/rho if coupled else np.zeros(n)
    src=(np.where(t<Tk,np.exp(-((t-Tk/2)/(Tk/4))**2)*np.exp(-1j*m*t),0)*np.exp(-al*m*r)).astype(complex) if PF else np.where(t<0.45,np.exp(-al*m*r),0).astype(complex); phi=np.zeros(n,complex)
    for x in range(n): phi[x]=G[x,:x]@src[:x]; src[x]+=B[x]*phi[x]
    Y,dtb=chan(phi,r,t); return read(Y,dtb,ref or m,'одна μ=%.3f%s'%(m,' +поле' if coupled else ''),*((0.6,0.999) if ref else (0.7,2.0)))
def pair(m1,m2,coupled,kap=1j,blk=256,ref=None):
    G1=Gm(m1); G2T=Gm(m2).T.copy(); Vm=np.zeros((n,n),complex)          # Vm[y1,:] = S(y1,·)G2ᵀ
    vals=[]; dists=[]; tims=[]
    for b0 in range(0,n,blk):
        b1=min(n,b0+blk); Pblk=G1[b0:b1,:b0]@Vm[:b0,:] if b0>0 else np.zeros((b1-b0,n),complex)
        for x1 in range(b0,b1):
            psi=Pblk[x1-b0]+(G1[x1,b0:x1]@Vm[b0:x1,:] if x1>b0 else 0)
            band=np.nonzero(np.abs(t-t[x1])<Dl/2)[0]
            r12=np.linalg.norm(X[band,1:]-X[x1,1:],axis=1)
            S=np.zeros(len(band),complex)
            if t[x1]<Tk:
                env1=np.exp(-((t[x1]-Tk/2)/(Tk/4))**2)*np.exp(-1j*m1*t[x1]); env2=np.where(t[band]<Tk,np.exp(-((t[band]-Tk/2)/(Tk/4))**2)*np.exp(-1j*m2*t[band]),0)
                S+=np.exp(-al*m1*r[x1])*env1*np.exp(-al*m2*r[band])*env2*(Dl if PF else 1)
            if coupled: S+=kap*4*m1*m2*(-al/np.sqrt(r12**2+a*a))/(rho**2*Dl)*psi[band]
            Vm[x1,:]=S@G2T[band,:]
            vals.append(psi[band]); dists.append(r12); tims.append(0.5*(t[x1]+t[band]))
    Y,dtb=chan(np.concatenate(vals),np.concatenate(dists),np.concatenate(tims)); return read(Y,dtb,ref or (m1+m2),'пара %.3f+%.3f%s'%(m1,m2,' +поле' if coupled else ''),*((0.6,0.999) if ref else (0.7,2.0)))
m1=1.0; out={}
for m2 in (float(a_) for a_ in (sys.argv[1:] or ['1.0','1.618'])):
    mu=m1*m2/(m1+m2)
    ws0=single(mu,False); ws1=single(mu,True,ref=ws0); wp0=pair(m1,m2,False); wp1=pair(m1,m2,True,ref=wp0)
    out[m2]=(mu,ws0-ws1,wp0-wp1)
    print('α=%.2f, m1=%.3f, m2=%.3f, μ=%.3f: одна частица μ: B = %.4f (%.4f → %.4f); пара: B = %.4f (%.4f → %.4f)   %.0f с'%(al,m1,m2,mu,ws0-ws1,ws0,ws1,wp0-wp1,wp0,wp1,time.time()-T0),flush=True)
k=sorted(out)
if len(k)>=2:
    a_,b_=out[k[0]],out[k[-1]]
    print('ИТОГ: отношение связей при μ %.3f → %.3f: одна частица %.3f, пара %.3f (если пара = частица приведённой массы, числа равны)'%(a_[0],b_[0],b_[1]/a_[1],b_[2]/a_[2]),flush=True)
