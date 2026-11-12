"""Выбор сдвига счёта a из самого порядка: мнимая часть вакуума обязана совпасть с коммутатором порядка (2·Im W₊ = K Джонстона на сравнимых парах)."""
import sys, math, numpy as np
sys.path.insert(0, '/home/claude/goldlab'); sys.path.insert(0, '/home/claude/code/algebra')
from goldlab import worlds as Wd
from scipy.linalg import solve_triangular
from scipy.special import j0
from order_vacuum import counts
rho = float(sys.argv[1]) if len(sys.argv) > 1 else 8.0; L = float(sys.argv[2]) if len(sys.argv) > 2 else 16.0; m = math.sqrt(0.25 * rho)
X = Wd.gold11(rho, L).X; o = np.argsort(X[:, 0], kind='stable'); X = X[o]; t, x = X[:, 0], X[:, 1]; n = len(X)
dt_ = t[None, :] - t[:, None]; dx_ = x[None, :] - x[:, None]; C = (dt_ > 1e-12) & (dt_ ** 2 - dx_ ** 2 > 1e-12); s2 = dx_ ** 2 - dt_ ** 2
K = solve_triangular(np.eye(n) + (m * m / rho) * (0.5 * C), 0.5 * C, lower=False, unit_diagonal=True)
N, D, P, Pij = counts(C); Nf = N[C]; Kf = K[C]; tf = np.sqrt(-s2[C])
print('ρ=%g L=%g m=%.3f; коммутатор порядка K против ½J0(mτ): по координатам %.4f' % (rho, L, m, np.linalg.norm(0.5 * j0(m * tf) - Kf) / np.linalg.norm(Kf)))
for a in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0):
    r = np.linalg.norm(0.5 * j0(m * np.sqrt(2 * (Nf + a) / rho)) - Kf) / np.linalg.norm(Kf)
    near = Nf < 3; rn = np.linalg.norm((0.5 * j0(m * np.sqrt(2 * (Nf + a) / rho)) - Kf)[near]) / np.linalg.norm(Kf[near])
    print('  a = %.2f: невязка %.4f (ближние N < 3: %.4f)' % (a, r, rn))
