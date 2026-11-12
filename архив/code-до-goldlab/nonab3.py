import numpy as np
from scipy.linalg import logm
import nonab as NB, nonab2 as N2
h = NB.make_h('nonabelian')
for c in ((-1.5, -1.5), (1.5, 1.5)):
    U = NB.holonomy(h, N2.lasso(c, r=0.6), nsteps=60); L = np.real(logm(U)); F = NB.curvature(h, *c)
    print(f'центр {c}: log U (верх. треуг.) ' + ' '.join(f'{L[a, b]:+.4f}' for a in range(4) for b in range(a + 1, 4)) + ' | F·π r² ' + ' '.join(f'{F[a, b] * np.pi * 0.36:+.4f}' for a in range(4) for b in range(a + 1, 4)))
