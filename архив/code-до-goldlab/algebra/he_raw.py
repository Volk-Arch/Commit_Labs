import sys, os, math, numpy as np
sys.path.insert(0,'/home/claude/goldlab'); sys.path.insert(0,'/home/claude/code/algebra')
from slices import *
exec(open('he_lin.py').read().split("E1=0.9*m; w1=lev_hinv")[0])
E=0.9147; phi=phi_of(E)
# аналитический сигнал невозможен на 24 срезах; смотрим проекцию на e^{∓iEt} по срезам: z(t) = Σ_shell φ·|h|… просто по слою 3 и 4

ts,inv=slice_index(t)
for k in (0,2,3,4,5):
    out=[]
    for j,tt in enumerate(ts):
        mm=(inv==j)&(kk==k)&(r<4.5)
        if mm.any(): out.append('%.1f:%+.3f'%(tt,phi[mm].mean()))
    print('слой',k,' '.join(out))
