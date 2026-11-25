"""Алгебра порядка, замер 1: «свет в квадрате = счёт». В непрерывном 3+1: □⁻¹∗□⁻¹ = □⁻² = θ/8π — свёртка двух световых пропагаторов есть
постоянная на всех сравнимых парах. В инцидентной алгебре порядка: (L∗L)(y,x) = число путей из двух связей y ⋖ z ⋖ x. Если правило света
(вес связи c = √ρ/(2π√6), остановка −m²/ρ) верно, то первый порядок по массе через связи, c²/ρ·N2, равен первому члену внутреннего веса канона
m²/(8π): N2 = 3π ≈ 9.42 для ЛЮБОЙ сравнимой пары и при любой плотности (счёт путей — инвариант порядка), независимо от n = |I(y,x)|.
Отклонение N2(n) от постоянной — это и есть «дефект света» (у вершины — пустая вершина, §34; в средней теории — поправка δ′, §23)."""
import sys, math, time, numpy as np
sys.path.insert(0,'/home/claude/goldlab')
from goldlab import atom31f as Af, rules31 as Ru
rho=float(sys.argv[1]) if len(sys.argv)>1 else 1.0; T0=time.time()
X=Af.make_world(rho,16.0,8.0); X=X[np.argsort(X[:,0],kind='stable')]; N=len(X)
ptr,lk=Ru.links(X,rho); deg=np.diff(ptr)
print('ρ=%g: N=%d, связей в прошлое у события (центр) медиана %d   %.0f с'%(rho,N,np.median(deg[(np.linalg.norm(X[:,1:],axis=1)<3)&(X[:,0]>8)]),time.time()-T0),flush=True)
r=np.linalg.norm(X[:,1:],axis=1); cand=np.nonzero((r<1.5)&(X[:,0]>11)&(X[:,0]<13))[0]
rng=np.random.default_rng(2); xs=rng.choice(cand,min(25,len(cand)),replace=False); rows=[]
for x in xs:
    N2={}
    for z in lk[ptr[x]:ptr[x+1]]:
        for y in lk[ptr[z]:ptr[z+1]]: N2[y]=N2.get(y,0)+1
    e=X[x]-X; past=(e[:,0]>0)&(e[:,0]**2-(e[:,1:]**2).sum(1)>1e-12)&(e[:,0]<6.5)
    P=np.nonzero(past)[0]; W=np.nonzero((X[:,0]>X[x,0]-6.6)&(X[:,0]<X[x,0]))[0]; XW=X[W]
    for y in P:
        a=XW-X[y]; inb=(a[:,0]>0)&(a[:,0]**2-(a[:,1:]**2).sum(1)>1e-12)&past[W]
        n=int(inb.sum()); f=X[x]-X[y]; rows.append((n,N2.get(y,0),f[0]**2-(f[1:]**2).sum(),f[0]))
R_=np.array(rows); n,n2,u,dt=R_.T; tgt=3*math.pi
print('пар %d (25 событий x, все сравнимые y с Δt < 6.5)   %.0f с'%(len(R_),time.time()-T0),flush=True)
print('цель (свет верен): N2 = 3π = %.2f на каждой сравнимой паре'%tgt)
for lo,hi in ((0,1),(1,3),(3,10),(10,30),(30,100),(100,300),(300,1000),(1000,1e9)):
    m=(n>=lo)&(n<hi)
    if m.sum()>5: print('  n∈[%g,%g): пар %5d; N2 среднее %.2f (%.2f цели), доля N2=0: %.2f'%(lo,hi,m.sum(),n2[m].mean(),n2[m].mean()/tgt,(n2[m]==0).mean()),flush=True)
np.save('/home/claude/code/algebra/light_squared_rho%g.npy'%rho,R_)
