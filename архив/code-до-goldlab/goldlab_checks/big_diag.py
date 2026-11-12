import sys, time, math, numpy as np
sys.path.insert(0,'/home/claude/goldlab')
from goldlab import atom31f as Af, rules31 as Ru, hinv as Hv
Af.AL=0.6; Af.A=0.5; M=1/((1+5**0.5)/2)**2; R=11.0; H=20.0; T0=time.time()
X=Af.make_world(1.0,H,R); W=Ru.World(X,1.0,M,H,R); N=len(W.X); rr=np.linalg.norm(W.X[:,1:],axis=1); Un=-Af.AL/np.sqrt(rr**2+Af.A**2)
print('N=%d %.0f с'%(N,time.time()-T0),flush=True)
def modes(phi):
    Y,_=Af.shell_channels(W.at,phi.astype(complex)); o,g,w=Hv.pencil(Y,0.5,8); return ' '.join('%.3f/%+.3f'%(a,b) for a,b,cw in zip(o,g,w) if a>=0 and cw>0.03*w[0])[:100]
# непрерывная: свободная в шаре (масса только внутри), тот же прибор
def cont_free():
    hh=0.04; r=hh*np.arange(1,int(max(4*R,40)/hh)+1); th=(r<R).astype(float); prof=np.exp(-Af.AL*M*r); m2=M*M*th
    def lap(u): d=np.empty_like(u); d[1:-1]=(u[2:]-2*u[1:-1]+u[:-2])/hh**2; d[0]=(u[1]-2*u[0])/hh**2; d[-1]=(-2*u[-1]+u[-2])/hh**2; return d
    y=np.array([np.zeros(len(r)),(r*prof*th)]); tt=0.0; dt=0.01; sh=np.linspace(0,R,7); out=[]; ts=[]
    while tt<H-0.2:
        F=lambda y: np.array([y[1],lap(y[0])-m2*y[0]]); k1=F(y); k2=F(y+dt/2*k1); k3=F(y+dt/2*k2); k4=F(y+dt*k3); y=y+dt/6*(k1+2*k2+2*k3+k4); tt+=dt
        if abs(tt/0.5-round(tt/0.5))<1e-6: ts.append(tt); out.append([np.sum((r*y[0])[(r>=a)&(r<b)])*hh for a,b in zip(sh[:-1],sh[1:])])
    ts=np.array(ts); Y=np.array(out).T; o,g,w=Hv.pencil(Y[:,ts>1.5].astype(complex),0.5,8); return ' '.join('%.3f/%+.3f'%(a,b) for a,b,cw in zip(o,g,w) if a>=0 and cw>0.03*w[0])[:100]
print('непрерывная свободно:',cont_free(),flush=True)
c0=W.c
for f in (1.0,0.9,1.1):
    W.c=c0*f; print('край ×%.1f свободно:'%f,modes(W.run(np.zeros(N))),flush=True)
for f in (0.9,1.1):
    W.c=c0*f; print('край ×%.1f: 1s = %.4f'%(f,W.level(Un)),flush=True)
W.c=c0
# внутренность: масса в Бесселе m′ = m·κ
from scipy.special import j1
for kap in (0.9,1.1):
    tau=np.sqrt(W.ug)+1e-9; mm=M*kap; W.wg=-mm*j1(mm*tau)/(4*np.pi*tau); print('масса в весе ×%.1f свободно:'%kap,modes(W.run(np.zeros(N))),flush=True)
