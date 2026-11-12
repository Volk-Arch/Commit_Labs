"""Развилка 3+1, проверка 3: атом канона на мире R = 7.5 (36 тыс. событий) без E — по массам и полям."""
import sys, time
sys.path.insert(0,'/home/claude/goldlab')
from goldlab import algebra as Al
T0=time.time()
for M in (1.0,0.618,0.382):
    for fld in ('formula','links'):
        Ec,EA,Ep,Ea=Al.phase_vs_E(M,fld)
        print('M=%.3f, поле %s: непрерывная %.4f | канон+E %.4f | БЕЗ E частица %.4f, античастица %.4f   %.0f с'%(M,fld,Ec,EA,Ep,Ea,time.time()-T0),flush=True)
