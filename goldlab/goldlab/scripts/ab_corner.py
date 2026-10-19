"""Эффект Ааронова — Бома на световом уголке 1+1 (новость: Оксфорд, Nature Physics). Пара событий (y, x) соединяется путями из двух связей
y ⋖ z ⋖ x — это «уголки» ромба: у левого и у правого края. Поле — только на отрезке линии x = x_c ВНУТРИ ромба (потенциал U0 справа от линии
при t1 < t < t2): по ногам поле не проходит, но фаза правых путей сдвигается на Φ = U0·(t2 − t1) — поток поля сквозь ромб. Амплитуда пары
A(Φ) = Σ_z e^{−iΦ_z}: при Φ = π левые и правые пути гасят друг друга (подавление «туннелирования» y → x). Фаза путей — точный интеграл U по ногам."""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import sys, math, numpy as np
sys.path.insert(0,_ROOT)
from goldlab import worlds as Wd
w=Wd.gold11(4.0,10.0); X=np.c_[w.t,w.x]; X=X[np.argsort(X[:,0])]; n=len(X)
dt=X[None,:,0]-X[:,None,0]; dx=X[None,:,1]-X[:,None,1]; C=(dt>0)&(dt*dt-dx*dx>1e-12)
Cf=C.astype(np.float32); L=C&((Cf@Cf)==0)
def leg_time_right(a,b,xc,t1,t2,ns=400):
    s=np.linspace(0,1,ns); P=a[None,:]+s[:,None]*(b-a)[None,:]; inside=(P[:,1]>xc)&(P[:,0]>t1)&(P[:,0]<t2)
    return inside.mean()*(b[0]-a[0])               # время, проведённое на отрезке в области поля
rng=np.random.default_rng(1); rows=[]
ys,xs=np.nonzero(C&~L)
for k in rng.permutation(len(ys)):
    y,x=ys[k],xs[k]; Z=np.nonzero(L[y]&L[:,x])[0]
    if len(Z)<2: continue
    a,b=X[y],X[x]; xc=0.5*(a[1]+b[1]); tm=0.5*(a[0]+b[0]); half=0.5*(b[0]-a[0])-abs(b[1]-a[1])/2
    if half<0.4: continue
    t1,t2=tm-0.6*half,tm+0.6*half                 # отрезок поля строго внутри ромба (ноги его не касаются)
    T=np.array([leg_time_right(a,X[z],xc,t1,t2)+leg_time_right(X[z],b,xc,t1,t2) for z in Z])
    nR=int((X[Z,1]>xc).sum()); nL=len(Z)-nR
    if nL==0 or nR==0: continue
    rows.append((len(Z),nL,nR,T/(t2-t1)))
    if len(rows)>=300: break
print('пар %d, уголков на пару в среднем %.1f; доля пути в поле у «правых» путей (должна быть 1 у правых, 0 у левых): правые %.2f, левые %.2f'%(
    len(rows),np.mean([r_[0] for r_ in rows]),np.mean(np.concatenate([r_[3][r_[3]>0.5] for r_ in rows])),np.mean(np.concatenate([r_[3][r_[3]<0.5] for r_ in rows]))))
for Phi in (0,math.pi/2,math.pi,3*math.pi/2,2*math.pi):
    tr=[abs(np.exp(-1j*Phi*r_[3]).sum())**2/r_[0]**2 for r_ in rows]
    print('Φ = %.2fπ: пропускание пары |A(Φ)|²/|A(0)|² — среднее %.3f, у симметричных пар (n_L = n_R) %.3f'%(Phi/math.pi,np.mean(tr),np.mean([t_ for t_,r_ in zip(tr,rows) if r_[1]==r_[2]] or [np.nan])))
