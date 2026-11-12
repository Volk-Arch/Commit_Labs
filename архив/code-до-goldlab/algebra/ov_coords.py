"""Координаты из порядка в ромбовом мире 1+1: по счётам прошлого P и будущего F каждого события. Площади: 2P/ρ = (L + u)(L + v), 2F/ρ = (L − u)(L − v)
→ t = (u + v)/2 = (A − B)/(4L), |x| = |u − v|/2 = √(p² − 4q)/2. L — из полного счёта: n = ρ·2L². Знак x — неразличим одним событием (зеркало)."""
import sys, math, numpy as np
sys.path.insert(0, '/home/claude/goldlab')
from goldlab import worlds as Wd
rho, L = 8.0, 16.0
X = Wd.gold11(rho, L).X; t, x = X[:, 0], X[:, 1]; n = len(X)
dt_ = t[None, :] - t[:, None]; dx_ = x[None, :] - x[:, None]; C = (dt_ > 1e-12) & (dt_ ** 2 - dx_ ** 2 > 1e-12)
P = C.sum(0).astype(float); F = C.sum(1).astype(float); Lh = math.sqrt(n / (2 * rho))
A = 2 * (P + 0.5) / rho; B = 2 * (F + 0.5) / rho; p = (A - B) / (2 * Lh); q = (A + B) / 2 - Lh ** 2
th = p / 2; xh = np.sqrt(np.maximum(p * p - 4 * q, 0)) / 2
print('L из счёта %.3f (истинное %g); t: ошибка ср.кв. %.3f; |x|: ошибка ср.кв. %.3f; в центре |t|,|x| < 8: t %.3f, |x| %.3f' % (Lh, L, np.sqrt(np.mean((th - t) ** 2)), np.sqrt(np.mean((xh - np.abs(x)) ** 2)),
      np.sqrt(np.mean(((th - t) ** 2)[(np.abs(t) < 8) & (np.abs(x) < 8)])), np.sqrt(np.mean(((xh - np.abs(x)) ** 2)[(np.abs(t) < 8) & (np.abs(x) < 8)]))))
