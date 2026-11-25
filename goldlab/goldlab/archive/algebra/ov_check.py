import sys, math, numpy as np
sys.path.insert(0, '/home/claude/goldlab'); sys.path.insert(0, '/home/claude/code/algebra')
from goldlab import worlds as Wd
from order_vacuum import counts
rho = 8.0; L = 16.0
X = Wd.gold11(rho, L).X; o = np.argsort(X[:, 0], kind='stable'); X = X[o]; t, x = X[:, 0], X[:, 1]; n = len(X)
dt_ = t[None, :] - t[:, None]; dx_ = x[None, :] - x[:, None]; C = (dt_ > 1e-12) & (dt_ ** 2 - dx_ ** 2 > 1e-12)
N, D, P, Pij = counts(C); s2 = dx_ ** 2 - dt_ ** 2
inc = ~(C | C.T); np.fill_diagonal(inc, False)
tl = C; r1 = (2 * N[tl] / rho) / (-s2[tl]); r2 = (2 * D[inc] / rho) / s2[inc]
for nm, r, sz in (('сравнимые: 2N/ρ ÷ τ²', r1, -s2[tl]), ('несравнимые: 2|D|/ρ ÷ σ²', r2, s2[inc])):
    for lo, hi in ((0, 0.5), (0.5, 2), (2, 8), (8, 50), (50, 1e9)):
        sel = (sz >= lo) & (sz < hi)
        if sel.sum(): print('%s, |s²| ∈ [%g, %g): пар %d, среднее %.3f, разброс %.3f' % (nm, lo, hi, sel.sum(), r[sel].mean(), r[sel].std()))
