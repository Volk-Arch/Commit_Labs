import numpy as np
import nonab as NB
h = NB.make_h('nonabelian')
def lasso(c, r=0.6, base=(0.0, 0.0), n=24):
    ring = [(c[0] + r * np.cos(2 * np.pi * k / n), c[1] + r * np.sin(2 * np.pi * k / n)) for k in range(n + 1)]
    return [base, ring[0]] + ring[1:] + [base]
pts = [(T, x) for T in (-1.5, 0.0, 1.5) for x in (-1.5, 0.0, 1.5)]
Fs = {p: NB.curvature(h, *p) for p in pts}; nrm = max(np.abs(F).max() for F in Fs.values())
best = max(((p, q, np.abs(Fs[p] @ Fs[q] - Fs[q] @ Fs[p]).max() / nrm ** 2) for i, p in enumerate(pts) for q in pts[i + 1:]), key=lambda z: z[2])
print(f'наибольший [F(p), F(q)]/|F|²: {best[2]:.3f} между {best[0]} и {best[1]}')
UA = NB.holonomy(h, lasso(best[0], r=0.6), nsteps=60); UB = NB.holonomy(h, lasso(best[1], r=0.6), nsteps=60)
c = np.abs(UA @ UB - UB @ UA).max(); ra, rb = np.abs(UA - np.eye(4)).max(), np.abs(UB - np.eye(4)).max()
print(f'лассо вокруг них: повороты {ra:.3f}, {rb:.3f}; |U_A U_B − U_B U_A| = {c:.2e} (порядок ожидания ~ поворот² × {best[2]:.2f} = {ra * rb * best[2]:.1e})')
