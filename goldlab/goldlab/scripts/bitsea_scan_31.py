"""§286: жёсткость верх/низ при паре ν^cν^c (R ≫ импульсов) в зависимости от доли тонких импульсов моря (толстые ×1, тонкие ×s)."""
import os, numpy as np
os.environ['NP']='2000'
os.chdir(os.path.dirname(os.path.abspath(__file__)))
src=open('bitsea_31.py').read(); head=src[:src.index("R = float(os.environ.get('R'")]
g={'__file__': os.path.abspath('bitsea_31.py'), '__name__': 'x'}; exec(head, g)
E, sample, MR, X = g['E'], g['sample'], g['MR'], g['X']; ks=list(X)
for st in (0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0):
    P = sample(1.0, st); sc = np.sqrt((P**2).sum(1)).mean(); R = 1e4 * sc; F = 0.05 * sc; ER = E(P, R * MR)
    a = [(E(P, R * MR + F * X[k]) - ER) / F ** 2 for k in ks[2:]]
    print('тонкие/толстые = %4.1f: верх/низ = %.3f' % (st, a[1] / a[0]), flush=True)
