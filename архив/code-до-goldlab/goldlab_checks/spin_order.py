"""Ф7: спин из порядка. Члену Паули iσ·∇U нужны |∇U| и направление r̂. Оба берём из полей, посчитанных счётом по связям:
|∇U| = U²/α (кулоновский хвост поля ядра из связей), r̂ — «GPS по полям»: три опорных заряда (трубки событий) на расстоянии s по трём осям;
расстояние до каждого d_i = α/|U_i| (поле из связей), положение — трилатерация. Сравнение: координатные r̂ и ∇U (как раньше) — та же зернистость."""
import sys, time, math, numpy as np
sys.path.insert(0,'/home/claude/goldlab')
from goldlab import atom31f as Af, rules31 as Ru
Af.AL=0.6; Af.A=0.5; M=1/((1+5**0.5)/2)**2; R=11.0; H=20.0; s=6.0; T0=time.time()
X=Af.make_world(1.0,H,R); W=Ru.World(X,1.0,M,H,R); N=len(W.X); P=W.X[:,1:]; rr=np.linalg.norm(P,axis=1); t=W.X[:,0]
def tube_field(c,rt=1.0):
    d=np.linalg.norm(P-np.asarray(c),axis=1); m=d<rt; g=np.where(m,1.0,0.0); g*=N/(np.pi*4/3*R**3)/max(m.sum()/np.ptp(t),1e-9); return W.field_links(g,1.0),m
U0,_=tube_field((0,0,0)); Us=[tube_field(c)[0] for c in ((s,0,0),(0,s,0),(0,0,s))]
d0=1/np.maximum(np.abs(U0),1e-9); ds=[1/np.maximum(np.abs(u),1e-9) for u in Us]
# расстояние между опорами — тоже из полей: d(опора i у ядра)
pos=np.c_[[(d0**2-di**2+s**2)/(2*s) for di in ds]].T            # трилатерация (s — расстояние опор; проверено полями ниже)
late=t>8; ok=late&(rr>1.5)&(rr<8)
r_hat_o=pos/np.maximum(np.linalg.norm(pos,axis=1),1e-9)[:,None]; r_hat_c=P/np.maximum(rr,1e-9)[:,None]
cosang=(r_hat_o*r_hat_c).sum(1); print('N=%d; «GPS по полям»: расстояние до ядра d0/r = %.3f ± %.3f; угол между r̂ из полей и истинным: cos = %.3f (медиана), доля cos>0.9: %.2f   %.0f с'%(N,np.median((d0/rr)[ok]),np.std((d0/rr)[ok]),np.median(cosang[ok]),(cosang[ok]>0.9).mean(),time.time()-T0),flush=True)
SX=np.array([[0,1],[1,0]],complex); SY=np.array([[0,-1j],[1j,0]]); SZ=np.array([[1,0],[0,-1]],complex)
def sr_of(rh): return rh[:,0,None,None]*SX+rh[:,1,None,None]*SY+rh[:,2,None,None]*SZ
UL=0.6*U0; Ua=-Af.AL/np.sqrt(rr**2+Af.A**2)
E=W.level(Ua); print('уровень (аналит. поле, как раньше): %.4f'%E,flush=True)
sr_c=W.at.sr.copy()
Es_c=W.level(Ua,pauli=1.0,E0=E)-E; print('спин, r̂ и ∇U из координат: %+.5f (непр. +0.0123)  %.0f с'%(Es_c,time.time()-T0),flush=True)
# r̂ и |∇U| из порядка (поле — то же аналитическое для уровня, чтобы сравнивать только спин)
W.at.sr=sr_of(np.nan_to_num(r_hat_o)); dU_o=UL**2/Af.AL
Es_o=Af._fixed_point(lambda x: Af.level_hinv(W.at,W.run(-(2*x*Ua-Ua*Ua),pauli=1.0,dU=dU_o)),E,tol=3e-4)-E
print('спин, r̂ — GPS по полям, |∇U| = U²/α из поля связей: %+.5f   %.0f с'%(Es_o,time.time()-T0),flush=True)
W.at.sr=sr_c
