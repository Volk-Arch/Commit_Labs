"""§288: зависит ли наведённое парой ν^cν^c смешивание частей 10·15 от знака/фазы пары (R, −R, iR)."""
import os, numpy as np
os.environ['NP']='800'; os.chdir(os.path.dirname(os.path.abspath(__file__)))
src=open('mix15_31.py').read(); head=src[:src.index("P = sample(1.0, 1.0)")]
g={'__file__': os.path.abspath('mix15_31.py'), '__name__':'x'}; exec(head, g)
E, sample, MR, C, b, J = g['E'], g['sample'], g['MR'], g['C'], g['b'], g['J']
P = sample(1.0, 1.0)
for nm, b5 in (('верх', b[4].T), ('низ', b[4])):
    M10 = C @ b5; M15 = C @ b5 @ J; M15 = (M15 + M15.T) / 2; M15 *= np.linalg.norm(M10) / np.linalg.norm(M15)
    for ph in (1, -1, 1j):
        R = 30 * ph; f = 0.05; ER = E(P, R * MR)
        e10 = E(P, R*MR + f*M10) - ER; e15 = E(P, R*MR + f*M15) - ER; c = E(P, R*MR + f*(M10+M15)) - ER - e10 - e15
        print('%s: пара ×%s  смешивание 10·15 %+.3f' % (nm, ph, c/np.sqrt(e10*e15)), flush=True)
