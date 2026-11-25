"""Ф5: дешёвый счёт интервалов. Огрубление: события группируются в ячейки (индекс для счёта, как журнал event sourcing), у ячейки —
представитель (настоящее событие) и число событий occ. Счёт интервала (y, x) ≈ Σ_k occ(k)·[rep(y) ≺ rep(k) ≺ rep(x)] — только порядок между
представителями и счёт событий. Таблица по парам ячеек считается один раз. Сверка с точным счётом на случайных сравнимых парах."""
import sys, time, math, numpy as np, numba
sys.path.insert(0,'/home/claude/goldlab')
from goldlab import atom31f as Af, rules31 as Ru
H=float(sys.argv[1]) if len(sys.argv)>1 else 12.0; R=8.0; hc=float(sys.argv[2]) if len(sys.argv)>2 else 2.0; T0=time.time()
X=Af.make_world(1.0,H,R); X=X[np.argsort(X[:,0],kind='stable')]; N=len(X)
def cellize(X,hc):
    k=np.floor((X-X.min(0))/hc).astype(np.int64); dims=k.max(0)+1; cid=((k[:,0]*dims[1]+k[:,1])*dims[2]+k[:,2])*dims[3]+k[:,3]
    u,inv,occ=np.unique(cid,return_inverse=True,return_counts=True); cen=np.zeros((len(u),4))
    np.add.at(cen,inv,X); cen/=occ[:,None]
    rep=np.zeros(len(u),np.int64); best=np.full(len(u),1e9); d=((X-cen[inv])**2).sum(1)
    for i in range(N):
        c=inv[i]
        if d[i]<best[c]: best[c]=d[i]; rep[c]=i
    return inv,occ,rep
@numba.njit(parallel=True)
def table(XR,occ):
    m=len(XR); C=np.zeros((m,m),np.bool_)
    for a in numba.prange(m):
        for b in range(m):
            dt=XR[b,0]-XR[a,0]
            C[a,b]= dt>0 and dt*dt-((XR[b,1:]-XR[a,1:])**2).sum()>1e-12
    T=np.zeros((m,m),np.float32)
    for a in numba.prange(m):
        for b in range(m):
            if not C[a,b]: continue
            s=0.0
            for k in range(m):
                if C[a,k] and C[k,b]: s+=occ[k]
            T[a,b]=s
    return C,T
inv,occ,rep=cellize(X,hc); XR=X[rep]
print('N=%d, ячеек %d (в среднем %.1f событий), ячейка %.1f   %.0f с'%(N,len(occ),occ.mean(),hc,time.time()-T0),flush=True)
C,T=table(XR,occ.astype(np.float64)); print('таблица пар ячеек %.0f с'%(time.time()-T0),flush=True)
tab=np.load('/home/claude/goldlab/goldlab/data/nv_table_gold31.npy')
rng=np.random.default_rng(1); out=[]
while len(out)<3000:
    i,j=rng.integers(0,N,2)
    if X[i,0]>X[j,0]: i,j=j,i
    e=X[j]-X[i]
    if not(e[0]>0 and e[0]**2-(e[1:]**2).sum()>1e-12): continue
    a=X-X[i]; b=X[j]-X
    n=int(((a[:,0]>0)&(a[:,0]**2-(a[:,1:]**2).sum(1)>1e-12)&(b[:,0]>0)&(b[:,0]**2-(b[:,1:]**2).sum(1)>1e-12)).sum())
    ci,cj=inv[i],inv[j]; nc=T[ci,cj] if ci!=cj else 0.0
    out.append((e[0]**2-(e[1:]**2).sum(),n,nc,C[ci,cj] or ci==cj))
o=np.array(out); u,n,nc,cc=o.T
tau=lambda n: (24*np.array([Ru.nv_of(int(k),tab) for k in n])/math.pi)**0.25
te=tau(n); tc=tau(np.round(nc))
M=1/((1+5**0.5)/2)**2; from scipy.special import j1
w=lambda t: -M*j1(M*t+1e-12)/(4*np.pi*(t+1e-12))
for lo,hi in ((0,10),(10,100),(100,1000),(1000,1e9)):
    m=(n>=lo)&(n<hi)
    if m.sum()<10: continue
    print('n∈[%g,%g): пар %d; представители несравнимы у %.0f%%; τ_огр/τ_точн медиана %.3f (16–84%%: %.3f–%.3f); вес Бесселя: ошибка %.1f%% от среднего'%(lo,hi,m.sum(),100*(1-cc[m].mean()),np.median(tc[m]/te[m]),*np.percentile(tc[m]/te[m],[16,84]),100*np.mean(np.abs(w(tc[m])-w(te[m])))/np.mean(np.abs(w(te[m])))),flush=True)
print('всего: ошибка веса (взвешенная) %.2f%%   %.0f с'%(100*np.sum(np.abs(w(tc)-w(te)))/np.sum(np.abs(w(te))),time.time()-T0))
