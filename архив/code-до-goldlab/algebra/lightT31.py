"""Диагностика: амплитуда света по связям (c Пуассона) против длины окна T — недобор только у вершины или везде?"""
import sys, math, numpy as np; sys.path[:0] = ['/home/claude/goldlab/goldlab/scripts', '/home/claude/goldlab']
import same31 as S, ward31 as WR
from goldlab import worlds as Wd
rho, h = float(sys.argv[1]), float(sys.argv[2]); Ts = [float(v) for v in sys.argv[3].split(',')]
X = (Wd.poisson31(rho, H=2 * h, seed=5).X if len(sys.argv) > 4 else Wd.gold31(rho, 'diamond', H=2 * h).X); X = X[np.argsort(X[:, 0], kind='stable')]; n = len(X); C = S.order_matrix(X); d = round(S.mm_dim(C)[0]); rho_e = n / S.vol(d, 2 * h)
cP = math.sqrt(rho_e) / (2 * math.pi * math.sqrt(6)); r = np.linalg.norm(X[:, 1:], axis=1); Tm = max(Ts)
src = np.nonzero(np.abs(X[:, 0]) + r < h - Tm - 0.3)[0]; Cf = C.astype(np.float32); Ns = Cf[src] @ Cf; del Cf
ii, jj = np.nonzero(C[src] & (Ns == 0)); Tp = X[jj, 0] - X[src[ii], 0]; DX = X[jj, 1:] - X[src[ii], 1:]
print('мир ρ = %g, h = %g: %d событий, ρ %.3f, источников %d, связей от источника в окне %.1f' % (rho, h, n, rho_e, len(src), (Tp < Tm).sum() / len(src)), flush=True)
z = S.zgrid()
for T in Ts:
    ok = Tp < T; EZ = np.exp(-np.outer(Tp[ok], z)); out = []
    for u in [(1, 0, 0), (1, 1, 1), (1, S.TAU, 0)]:
        u = np.array(u, float); u /= np.linalg.norm(u); pr = DX[ok] @ u
        for k in (0.6, 1.0, 1.4):
            A, w, res = WR.fit1(z, (cP * np.cos(k * pr)) @ EZ / (rho_e * len(src)), k, 0.0, T); out.append((A, w / k))
    out = np.array(out); print('  окно T = %.1f: амплитуда A = %.3f ± %.3f; ω/|k| = %.3f ± %.3f' % (T, out[:, 0].mean(), out[:, 0].std(), out[:, 1].mean(), out[:, 1].std()), flush=True)
