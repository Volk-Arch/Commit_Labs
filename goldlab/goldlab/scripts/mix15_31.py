"""§286: наводит ли пара ν^cν^c смешивание частей 10 и 15 бидублета (клебш −3: часть 15 в 126 — Γ⁴ по тонким битам, лептоны 3, кварки −1) — в верхнем и нижнем каналах."""
import os, numpy as np
os.environ.setdefault('NP','1500')
os.chdir(os.path.dirname(os.path.abspath(__file__)))
src=open('bitsea_31.py').read(); head=src[:src.index("R = float(os.environ.get('R'")]
g={'__file__': os.path.abspath('bitsea_31.py'), '__name__': 'x'}; exec(head, g)
E, sample, MR, C, b, X = g['E'], g['sample'], g['MR'], g['C'], g['b'], g['X']
n = [b[j].T @ b[j] for j in range(5)]
sg = [np.eye(32) - 2 * n[j] for j in range(3)]; J = sg[0] @ sg[1] + sg[0] @ sg[2] + sg[1] @ sg[2]   # часть 15 в 126: Γ⁴ по тонким; лептоны 3, кварки −1 (клебш −3)
print('собств. J:', sorted(set(np.round(np.diag(J), 3))))
P = sample(1.0, 1.0)
for nm, b5 in (('верх (C·b₅†)', b[4].T), ('низ (C·b₅)', b[4])):
    M10 = C @ b5; M15 = C @ b5 @ J; print('   симметрична:', np.allclose(M15, M15.T)); M15 = (M15 + M15.T) / 2; M15 *= np.linalg.norm(M10) / np.linalg.norm(M15)
    print(nm, ' |M15| =', round(np.linalg.norm(M15), 3), ' перекрытие tr(M10†M15) =', round(abs(np.trace(M10.conj().T @ M15)), 4))
    for R in (0.0, 3.0, 30.0):
        f = 0.05; ER = E(P, R * MR)
        e10 = E(P, R * MR + f * M10) - ER; e15 = E(P, R * MR + f * M15) - ER; e1015 = E(P, R * MR + f * (M10 + M15)) - ER
        cross = e1015 - e10 - e15
        print('   R = %4.0f: E10 %.4e  E15 %.4e  перекрёстный 10·15 %+.3e (доля от √(E10·E15): %+.3f)' % (R, e10, e15, cross, cross / np.sqrt(e10 * e15)), flush=True)
