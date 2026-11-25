import sys, math, numpy as np
sys.path.insert(0,'/home/claude/code'); sys.argv=sys.argv[:1]
import chiral as CH
from checker import Checker, packet_report
w=CH.sym_world(4.0,24.0); X=w.X
spin=np.array([1,1],complex)/math.sqrt(2)
for turn in (True, False):
    print('правило', 'поворот R/L' if turn else 'контроль R=L')
    for eps in (0.0, 0.3, 1.0, 3.0):
        W=Checker(X,0.3,eps,turn); packet_report(W, f'ε = {eps}', spin); sys.stdout.flush()
