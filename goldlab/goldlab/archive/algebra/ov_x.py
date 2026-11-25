import sys, math, numpy as np, os
sys.path.insert(0, '/home/claude/goldlab'); sys.path.insert(0, '/home/claude/code/algebra')
from goldlab import worlds as Wd
from order_vacuum import coords_from_counts, embed_from_counts
rho, L = 8.0, 16.0
X = Wd.gold11(rho, L).X; t, x = X[:, 0], X[:, 1]
dt_ = t[None, :] - t[:, None]; dx_ = x[None, :] - x[:, None]; C = (dt_ > 1e-12) & (dt_ ** 2 - dx_ ** 2 > 1e-12)
th, xa = coords_from_counts(C, rho); _, xs, _, _ = embed_from_counts(C, rho)
if np.corrcoef(xs, x)[0, 1] < 0: xs = -xs
for lo, hi in ((0, 0.5), (0.5, 1), (1, 2), (2, 4), (4, 8), (8, 16)):
    s = (np.abs(x) >= lo) & (np.abs(x) < hi)
    print('|x| ∈ [%g,%g): события %d; ошибка |x| из корней %.4f; x шкалированием %.4f; знак шкалирования верен %.3f' % (lo, hi, s.sum(), np.sqrt(np.mean((xa[s] - np.abs(x[s])) ** 2)), np.sqrt(np.mean((xs[s] - x[s]) ** 2)), np.mean(np.sign(xs[s]) == np.sign(x[s]))))
