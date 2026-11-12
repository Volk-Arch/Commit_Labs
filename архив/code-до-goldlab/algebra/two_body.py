"""Ф8, второй шаг: ядро — частица со своей амплитудой. Две частицы на порядке P×P (пары событий), свободно — тензорное произведение пропагаторов
канона G1⊗G2 (у каждой своя масса); взаимодействие — на парах «одновременных» событий (один срез по часам центра масс), вставка в паре.
Свободная часть сворачивается: ψ_t = Σ_s G1[t,s]·S_s·G2[t,s]ᵀ — стоимость N³/S, а не N⁴ (малый мир: числа те же, §40).
Нормировка вставки из нерелятивистского предела: B_пары = 4i·m1·m2·V/(ρ²Δ) (два пропагатора КГ = −i·(двухчастичный Шрёдингер)/(4m1m2)).
Проверка: энергия связи пары (m1, m2) против одной частицы с приведённой массой μ = m1m2/(m1+m2) в том же поле, тем же прибором, на том же мире."""
import sys, math, time, numpy as np
sys.path.insert(0,'/home/claude/goldlab')
from goldlab import worlds as Wd, hinv as Hv
from scipy.special import j1
rho=1.0; al=0.6; a=0.5; H=14.0; R=5.5; Dl=float(sys.argv[1]) if len(sys.argv)>1 else 0.1; T0=time.time(); c=math.sqrt(rho)/(2*math.pi*math.sqrt(6))
X=Wd.gold31(rho,'cylinder',H=H,Rc=R,Rs=50.0).X; X=np.ascontiguousarray(X[np.argsort(X[:,0],kind='stable')]); n=len(X); t=X[:,0]-X[:,0].min()
Cm=np.zeros((n,n),np.float32)
for i0 in range(0,n,2000):
    d=X[i0:i0+2000,None,:]-X[None,:,:]; Cm[i0:i0+2000]=((d[...,0]>0)&(d[...,0]**2-(d[...,1:]**2).sum(-1)>1e-12))
Nn=Cm@Cm; L=(Cm>0)&(Nn==0); del Nn
sl=np.floor(t/Dl).astype(int); S=sl.max()+1; idx=[np.nonzero(sl==k)[0] for k in range(S)]; tc=np.array([t[i].mean() if len(i) else k*Dl for k,i in enumerate(idx)])
r=np.linalg.norm(X[:,1:],axis=1)
print('N=%d, срезов %d по %.0f событий   %.0f с'%(n,S,n/S,time.time()-T0),flush=True)
def block(m,ti,si):
    A=X[ti][:,None,:]-X[si][None,:,:]; u=A[...,0]**2-(A[...,1:]**2).sum(-1); comp=(A[...,0]>0)&(u>1e-12)
    tau=np.sqrt(np.maximum(u,0)); G=np.where(comp,-m*j1(m*tau)/(4*np.pi*np.maximum(tau,1e-12)),0.0); G[L[np.ix_(ti,si)]]+=c; return G
def channels(vals,dist,nsh=5,Rmax=5.0,dtb=0.5):
    """слои по расстоянию; бины времени dtb; в ячейке — СРЕДНЕЕ × объём слоя (как shell_channels: без гребёнки по числу событий)."""
    sh=np.linspace(0,Rmax,nsh+1); ed=np.arange(0,tc.max()+1e-9,dtb); nb=len(ed)-1; Ys=np.zeros((nsh,nb),complex); Cn=np.zeros((nsh,nb))
    for k in range(S):
        if vals[k] is None: continue
        kb=min(int(tc[k]/dtb),nb-1); b=np.digitize(dist[k],sh)-1
        for ch in range(nsh): m_=b==ch; Ys[ch,kb]+=vals[k][m_].sum(); Cn[ch,kb]+=m_.sum()
    vol=4/3*np.pi*(sh[1:]**3-sh[:-1]**3)
    return Ys/np.maximum(Cn,1)*vol[:,None], dtb
def read(Yd,target):
    Y,dtb=Yd; k0=int(1.5/dtb); om,ga,w=Hv.pencil(Y[:,k0:-1],dtb,10); ok=(np.abs(om)>0.6*target)&(np.abs(om)<1.25*target)&(np.abs(ga)<0.3)
    print('      моды: '+' '.join('%+.3f/%+.2f/%.2g'%(o,g,a_) for o,g,a_ in zip(om,ga,w)),flush=True)
    return (abs(om[np.nonzero(ok)[0][0]]) if ok.any() else np.nan), om, ga
def one(m,coupled):          # одна частица в поле ядра в нуле: вставка −2mV/ρ в каждом событии (нерелятивистски, как у пары)
    V=-al/np.sqrt(r*r+a*a); Gb={}
    phi=[None]*S; src=[None]*S
    for k in range(S):
        ti=idx[k]; acc=np.zeros(len(ti),complex)
        for s in range(k):
            if src[s] is None: continue
            acc+=block(m,ti,idx[s])@src[s]
        phi[k]=acc; f=np.exp(-al*m*r[ti]) if k==0 else 0.0
        src[k]=f+(-2*m*V[ti]/rho*acc if coupled else 0)
        if np.isscalar(src[k]): src[k]=None
    return read(channels(phi,[r[i] for i in idx]),m)[0]
def pair(m1,m2,coupled,kap=1j):
    phi=[None]*S; src=[None]*S; rel=[None]*S
    for k in range(S):
        ti=idx[k]; P=np.zeros((len(ti),len(ti)),complex)
        for s in range(k):
            if src[s] is None: continue
            si=idx[s]; P+=block(m1,ti,si)@src[s]@block(m2,ti,si).T
        r12=np.linalg.norm(X[ti][:,None,1:]-X[ti][None,:,1:],axis=-1); rel[k]=r12.ravel(); phi[k]=P.ravel()
        V=-al/np.sqrt(r12**2+a*a)
        f=np.outer(np.exp(-al*m1*r[ti]),np.exp(-al*m2*r[ti])) if k==0 else 0.0
        src[k]=f+(kap*4*m1*m2*V/(rho**2*Dl)*P if coupled else 0)
        if np.isscalar(src[k]): src[k]=None
    return read(channels(phi,rel),m1+m2)[0]
m1=0.618
res=[]
for m2 in (1.0,):
    mu=m1*m2/(m1+m2)
    w0p=pair(m1,m2,False); w1p=pair(m1,m2,True); w1m=pair(m1,m2,True,kap=-1j)
    w0s=one(mu,False); w1s=one(mu,True)
    print('m2=%.3f (μ=%.3f): пара — свободно %.4f, связано %.4f (знак −i: %.4f) ⇒ B_пары = %.4f | одна частица массы μ: свободно %.4f, связано %.4f ⇒ B_μ = %.4f | B_пары/B_μ = %.3f   %.0f с'%(m2,mu,w0p,w1p,w1m,w0p-w1p,w0s,w1s,w0s-w1s,(w0p-w1p)/(w0s-w1s),time.time()-T0),flush=True)
