"""Атом из порядка, шаги Ф1–Ф3 и Ф6 (dirac-doc §36). Лёгкий атом m = 1/τ², α = 0.6. Ядро — трубка событий r < r_n (заряд — их число), поле — счёт по связям.
Эталон — непрерывная теория с полем однородного шара радиуса r_n (тем же прибором)."""
import sys, time, math, json, numpy as np
sys.path.insert(0,'/home/claude/goldlab')
from goldlab import atom31f as Af, rules31 as Ru, hinv as Hv
Af.AL=0.6; M=1/((1+5**0.5)/2)**2; R=float(sys.argv[1]); H=20.0; rho=float(sys.argv[2]); r_n=float(sys.argv[3]); steps=sys.argv[4].split(','); T0=time.time(); out={}
def Uball(r): return np.where(r<r_n,-Af.AL*(3*r_n**2-r*r)/(2*r_n**3),-Af.AL/np.maximum(r,1e-9))
def dUball(r): return np.where(r<r_n,Af.AL*r/r_n**3,Af.AL/np.maximum(r,1e-9)**2)
def cont(pauli=0.0,free=False):
    hh=0.04; rr=hh*np.arange(1,int(max(4*R,40)/hh)+1); th=(rr<R).astype(float); U=(0 if free else 1)*Uball(rr)*th; prof=np.exp(-Af.AL*M*rr); m2=M*M*th; fp=pauli*1j*dUball(rr)*th
    def lap(u,l): d=np.empty_like(u); d[1:-1]=(u[2:]-2*u[1:-1]+u[:-2])/hh**2; d[0]=(u[1]-2*u[0])/hh**2; d[-1]=(-2*u[-1]+u[-2])/hh**2; return d-l*(l+1)/rr**2*u
    def F(y):
        us,up,vs,vp=y; return np.array([vs,vp,2j*U*vs+U*U*us+lap(us,0)-m2*us+fp*up,2j*U*vp+U*U*up+lap(up,1)-m2*up+fp*us])
    y=np.array([np.zeros(len(rr),complex),np.zeros(len(rr),complex),(rr*prof*th).astype(complex),np.zeros(len(rr),complex)]); t=0.0; dt=0.01; sh=np.linspace(0,R,7); o=[]; ts=[]
    while t<H-0.2:
        k1=F(y); k2=F(y+dt/2*k1); k3=F(y+dt/2*k2); k4=F(y+dt*k3); y=y+dt/6*(k1+2*k2+2*k3+k4); t+=dt
        if abs(t/0.5-round(t/0.5))<1e-6: ts.append(t); o.append([np.sum((rr*y[0])[(rr>=a)&(rr<b)])*hh for a,b in zip(sh[:-1],sh[1:])])
    ts=np.array(ts); Y=np.array(o).T; s=ts>1.5
    if free:
        om,ga,w=Hv.pencil(Y[:,s],0.5,8); k=(om>0.2)&(om<1.5)&(np.abs(ga)<0.3); return om[np.nonzero(k)[0][0]] if k.any() else np.nan
    return Hv.level(Y[:,s],0.5,0.05,M)[0]
ref=cont(); refs=cont(1.0)-ref; reff=cont(free=True); out.update(ref=ref,refs=refs,reff=reff)
print('R=%g ρ=%g ядро r_n=%g: непрерывная 1s %.4f, спин %+.5f, свободно %.4f (E/ω_своб = %.4f)'%(R,rho,r_n,ref,refs,reff,ref/reff),flush=True)
X=Af.make_world(rho,H,R); W=Ru.World(X,rho,M,H,R); N=len(W.X); rr=np.linalg.norm(W.X[:,1:],axis=1); t=W.X[:,0]
g,nuc=Ru.nucleus(W.X,r_n); UL=W.field_links(g,Af.AL); Ua=Uball(rr)
late=t>8; print('  N=%d, событий ядра %d; поле из связей / шар: %s   %.0f с'%(N,nuc.sum(),' '.join('r∈[%g,%g): %.2f'%(a,b,np.mean(UL[late&(rr>=a)&(rr<b)]/Ua[late&(rr>=a)&(rr<b)])) for a,b in ((0,1),(1,2),(2,4),(4,8))),time.time()-T0),flush=True)
def lev(phi):
    return Af.level_hinv(W.at,phi) if np.all(np.isfinite(phi)) else np.nan
fk=Ru.kick(W.X)
if 'f0' in steps:   # поле — формула шара, пинок — профиль (база)
    E=Af._fixed_point(lambda E: lev(W.run(-(2*E*Ua-Ua*Ua))),0.85*M,tol=3e-4); out['E_formula']=E; print('  [база] поле шара формулой: 1s = %.4f (%+.1f%%)  %.0f с'%(E,100*(E/ref-1),time.time()-T0),flush=True)
if 'f1' in steps:   # Ф1: поле из порядка
    E1=Af._fixed_point(lambda E: lev(W.run(-(2*E*UL-UL*UL))),0.85*M,tol=3e-4); out['E1']=E1; print('  [Ф1] поле из связей: 1s = %.4f (%+.1f%%)  %.0f с'%(E1,100*(E1/ref-1),time.time()-T0),flush=True)
if 'f2' in steps:   # Ф1+Ф2: и пинок из событий
    E2=Af._fixed_point(lambda E: lev(W.run(-(2*E*UL-UL*UL),f=fk)),0.85*M,tol=3e-4); out['E2']=E2; print('  [Ф1+Ф2] + пинок из событий: 1s = %.4f (%+.1f%%)  %.0f с'%(E2,100*(E2/ref-1),time.time()-T0),flush=True)
if 'f3' in steps:   # Ф3: прибор из порядка — радар по цепочке ядра, отношение «связанный / свободный»
    ch=Ru.axis_chain(W.X); Tr,Dr=Ru.radar(W.X,ch); print('  цепочка ядра: %d тиков на %.1f единиц времени'%(len(ch),np.ptp(t[ch])),flush=True)
    def lev_o(phi,lo,hi):
        Y,dtb=Ru.order_channels(phi,Tr,Dr); om,ga,w=Hv.pencil(Y,dtb,8); k=(np.abs(om)>lo)&(np.abs(om)<hi)&(np.abs(ga)<0.15)
        return abs(om[np.nonzero(k)[0][0]]) if k.any() else np.nan
    wf=lev_o(W.run(np.zeros(N),f=fk),0.1,2.0)
    Eo=out.get('E2',out.get('E1')); wb=lev_o(W.run(-(2*Eo*UL-UL*UL),f=fk),0.05,0.98*wf if np.isfinite(wf) else 2.0)
    out.update(wf_tick=wf,wb_tick=wb); print('  [Ф3] прибор из порядка (тики ядра, радар): свободно %.4f, связанный %.4f на тик; отношение %.4f (непрерывная %.4f)  %.0f с'%(wf,wb,wb/wf,ref/reff,time.time()-T0),flush=True)
if 'f6' in steps:   # Ф6: связь без E (живое правило), поле из связей, пинок из событий
    phi=Ru.run_dyn(W,UL,f=fk[:,0]); Y,dtb=Af.shell_channels(W.at,phi); om,ga,w=Hv.pencil(Y,dtb,8)
    k=(np.abs(om)>0.05)&(np.abs(om)<M)&(np.abs(ga)<0.15); E6=abs(om[np.nonzero(k)[0][0]]) if k.any() else np.nan; out['E6']=E6
    print('  [Ф6] без E (∂t по прошлым соседям): моды %s → 1s = %.4f (%+.1f%%)  %.0f с'%(' '.join('%.3f/%+.3f'%(a,b) for a,b,cw in zip(om,ga,w) if cw>0.03*w[0])[:90],E6,100*(E6/ref-1),time.time()-T0),flush=True)
json.dump({k:float(v) for k,v in out.items()},open('/home/claude/code/goldlab_checks/atom_order_R%g_rho%g_rn%g.json'%(R,rho,r_n),'w'))
