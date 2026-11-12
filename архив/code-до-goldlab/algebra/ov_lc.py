import sys, math, numpy as np, os
sys.path.insert(0, '/home/claude/goldlab'); sys.path.insert(0, '/home/claude/code/algebra')
from goldlab import worlds as Wd
from order_vacuum import lightcone_coords
rho, L = 8.0, 16.0
X = Wd.gold11(rho, L).X; t, x = X[:, 0], X[:, 1]
dt_ = t[None, :] - t[:, None]; dx_ = x[None, :] - x[:, None]; C = (dt_ > 1e-12) & (dt_ ** 2 - dx_ ** 2 > 1e-12)
for it in (0, 3, 12, 30):
    th, xs = lightcone_coords(C, rho, iters=it)
    sgn = 1 if np.corrcoef(xs, x)[0, 1] > 0 else -1; xs = sgn * xs
    cen = (np.abs(t) < L - 3) & (np.abs(x) < L - 3)
    print('итераций %d: t ошибка %.4f, x ошибка %.4f (внутри: t %.4f, x %.4f)' % (it, np.sqrt(np.mean((th - t) ** 2)), np.sqrt(np.mean((xs - x) ** 2)), np.sqrt(np.mean((th - t)[cen] ** 2)), np.sqrt(np.mean((xs - x)[cen] ** 2))), flush=True)
