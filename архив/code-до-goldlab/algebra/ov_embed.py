import sys, math, numpy as np
sys.path.insert(0, '/home/claude/goldlab'); sys.path.insert(0, '/home/claude/code/algebra')
from goldlab import worlds as Wd
from order_vacuum import embed_from_counts
rho, L = 8.0, 16.0
X = Wd.gold11(rho, L).X; t, x = X[:, 0], X[:, 1]
dt_ = t[None, :] - t[:, None]; dx_ = x[None, :] - x[:, None]; C = (dt_ > 1e-12) & (dt_ ** 2 - dx_ ** 2 > 1e-12)
th, xs, l1, l2 = embed_from_counts(C, rho)
if np.corrcoef(xs, x)[0, 1] < 0: xs = -xs
print('t: ошибка %.4f; x (шкалирование): ошибка %.4f, ведущее/второе собств. %.1f / %.1f' % (np.sqrt(np.mean((th - t) ** 2)), np.sqrt(np.mean((xs - x) ** 2)), l1, l2))
s2 = (xs[None, :] - xs[:, None]) ** 2 - (th[None, :] - th[:, None]) ** 2; s2t = dx_ ** 2 - dt_ ** 2
for lo, hi in ((0, 0.5), (0.5, 2), (2, 8), (8, 50), (50, 1e9)):
    sel = C & (-s2t >= lo) & (-s2t < hi); r = (-s2[sel]) / (-s2t[sel]); print('сравнимые τ² ∈ [%g,%g): из координат/истинный: ср %.3f разброс %.3f, отрицательных %.3f' % (lo, hi, r.mean(), r.std(), (s2[sel] > 0).mean()))
