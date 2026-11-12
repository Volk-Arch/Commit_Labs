import numpy as np, time, os
from fci import fci, eri_from
exec(open('h2_ci.py').read().split("EH = orbitals")[0].replace("e2 = float(os.environ.get('E2', '0.2'))", "e2 = 0.2"))
T0=time.time()
for Z, N, nb in ((2, 2, 12), (3, 3, 8), (3, 3, 12)):
    E, u, v = orbitals(Z * Fn * np.abs(xg), nb); P = [(u[:, k], v[:, k]) for k in range(len(E))]
    eri = eri_from(P, np.ones(N_), -be * np.abs(xg[:, None] - xg[None, :]))
    w, _, dets = fci(E, eri, N, nroots=2); wt, _, _ = fci(E, eri, N, Sz2=(2 if N == 2 else 3), nroots=1)
    print('Z=%d N=%d nb=%d: детерминантов %d; основное %.4f (следующее %.4f); макс. спин %.4f   %.0f с' % (Z, N, nb, len(dets), w[0], w[1], wt[0], time.time() - T0), flush=True)
_, ref = ci(2 * Fn * np.abs(xg)); print('эталон pair_vector-КВ для Z=2: синглет %.4f, триплет %.4f' % (ref[1], ref[-1]))
