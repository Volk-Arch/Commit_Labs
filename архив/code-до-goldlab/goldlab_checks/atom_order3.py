import sys, time, numpy as np
sys.path.insert(0,'/home/claude/goldlab')
from goldlab import atom31f as Af, rules31 as Ru
Af.AL=0.6; M=1/((1+5**0.5)/2)**2; R=11.0; H=20.0; T0=time.time()
X=Af.make_world(1.0,H,R); W=Ru.World(X,1.0,M,H,R); N=len(W.X)
g,nuc=Ru.nucleus(W.X,1.0); UL=W.field_links(g,Af.AL); f=np.zeros((N,2),complex); f[np.diff(W.ptr)==0,0]=1.0
ch=Ru.axis_chain(W.X); Tr,Dr=Ru.radar(W.X,ch)
pf=W.run(np.zeros(N),f=f); pb=W.run(-(2*0.3247*UL-UL*UL),f=f)
np.savez('/home/claude/code/goldlab_checks/atom_order3.npz',X=W.X,Tr=Tr,Dr=Dr,pf=pf,pb=pb,UL=UL,ch=ch)
print('сохранено %.0f с'%(time.time()-T0))
