"""Атом из порядка, вторая попытка: пинок — горстка событий, выбранная порядком (радар по цепочке ядра: T ≤ 1.5 тика, D ≤ Dk тиков)."""
import sys, time, math, json, numpy as np
sys.path.insert(0,'/home/claude/goldlab'); sys.path.insert(0,'/home/claude/code/goldlab_checks')
from goldlab import atom31f as Af, rules31 as Ru, hinv as Hv
Af.AL=0.6; M=1/((1+5**0.5)/2)**2; R=11.0; H=20.0; rho=1.0; r_n=1.0; T0=time.time(); out={}
ref=0.3026; reff=0.4656; refs=0.01426     # непрерывная с полем шара r_n = 1 (atom_order.py)
X=Af.make_world(rho,H,R); W=Ru.World(X,rho,M,H,R); N=len(W.X); rr=np.linalg.norm(W.X[:,1:],axis=1); t=W.X[:,0]
g,nuc=Ru.nucleus(W.X,r_n); UL=W.field_links(g,Af.AL)
ch=Ru.axis_chain(W.X); Tr,Dr=Ru.radar(W.X,ch); print('N=%d, цепочка ядра %d тиков, %.0f с'%(N,len(ch),time.time()-T0),flush=True)
def show(phi,lab):
    Y,dtb=Af.shell_channels(W.at,phi); om,ga,w=Hv.pencil(Y,dtb,10)
    print('   %s: %s'%(lab,' '.join('%.3f/%+.3f'%(a,b) for a,b,cw in zip(om,ga,w) if cw>0.03*w[0])[:110]),flush=True)
def lev(phi): return Af.level_hinv(W.at,phi) if np.all(np.isfinite(phi)) else np.nan
fs={}
fk=Ru.kick(W.X); fs['малый (r<2, t<1)']=fk
npast=np.diff(W.ptr)                 # число связей в прошлое: 0 — у события нет прошлого в мире (минимальный элемент)
m=npast==0; f=np.zeros((N,2),complex); f[m,0]=1.0; fs['минимальные события (нет прошлого; %d шт.)'%m.sum()]=f
for nm,f in fs.items():
    show(W.run(-(2*0.3*UL-UL*UL),f=f),'пинок '+nm+', E=0.30')
best=list(fs)[-1]; f=fs[best]
E2=Af._fixed_point(lambda E: lev(W.run(-(2*E*UL-UL*UL),f=f)),0.85*M,tol=3e-4); out['E2']=E2
print('[Ф1+Ф2] поле из связей + пинок «%s»: 1s = %.4f (%+.1f%%)  %.0f с'%(best,E2,100*(E2/ref-1),time.time()-T0),flush=True)
# Ф3: прибор из порядка
def lev_o(phi,lo,hi,lab):
    Y,dtb=Ru.order_channels(phi,Tr,Dr); om,ga,w=Hv.pencil(Y,dtb,10)
    print('   радар-прибор %s: %s'%(lab,' '.join('%.3f/%+.3f'%(a,b) for a,b,cw in zip(om,ga,w) if cw>0.03*w[0])[:100]),flush=True)
    k=(np.abs(om)>lo)&(np.abs(om)<hi)&(np.abs(ga)<0.15); return abs(om[np.nonzero(k)[0][0]]) if k.any() else np.nan
wf=lev_o(W.run(np.zeros(N),f=f),0.1,2.0,'свободно'); Eb=E2 if np.isfinite(E2) else 0.33
wb=lev_o(W.run(-(2*Eb*UL-UL*UL),f=f),0.05,0.98*wf if np.isfinite(wf) else 2.0,'связанный')
out.update(wf_tick=wf,wb_tick=wb); print('[Ф3] прибор из порядка: свободно %.4f, связанный %.4f на тик; E/ω_своб = %.4f (непрерывная %.4f; тем же координатным прибором — %.4f)  %.0f с'%(wf,wb,wb/wf,ref/reff,Eb/0.455,time.time()-T0),flush=True)
# Ф6: связь без E
phi=Ru.run_dyn(W,UL,f=f[:,0]); show(phi,'Ф6 без E')
Y,dtb=Af.shell_channels(W.at,phi); om,ga,w=Hv.pencil(Y,dtb,10); k=(np.abs(om)>0.05)&(np.abs(om)<M)&(np.abs(ga)<0.15); E6=abs(om[np.nonzero(k)[0][0]]) if k.any() else np.nan
out['E6']=E6; print('[Ф6] связь без энергии E: 1s = %.4f (%+.1f%%; со вставкой при E было %.4f)  %.0f с'%(E6,100*(E6/ref-1),E2,time.time()-T0),flush=True)
json.dump({k:float(v) for k,v in out.items()},open('/home/claude/code/goldlab_checks/atom_order2.json','w'))
