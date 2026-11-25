"""А2, проверка K₊ = −i·W₊·θ на согласованность «по Дайсону»: вставка −δ(m²)/ρ в K₊(m) против положительной части K(m′) с той же новой массой.
Если вставка даёт сдвиг больше, чем честная новая масса, — у K₊ на кристалле лишний вес (норма шага), и вершина пары завышена в квадрате."""
import sys, os, math, numpy as np
sys.path.insert(0, '/home/claude/goldlab')
from goldlab import worlds as Wd
from scipy.linalg import solve_triangular
L = float(os.environ.get('LL', '20')); rho = float(os.environ.get('RHO', '4')); m = float(os.environ.get('MM', '0.382')); mp = float(os.environ.get('MP', '0.42'))
w = Wd.gold11(rho, L); X = w.X; o = np.argsort(X[:, 0], kind='stable'); X = X[o]; t, x = X[:, 0], X[:, 1]; n = len(X)
dt_ = t[None, :] - t[:, None]; dx_ = x[None, :] - x[:, None]; Phi = 0.5 * ((dt_ > 1e-12) & (dt_ ** 2 - dx_ ** 2 > 1e-12)); del dt_, dx_
fwd = t[None, :] > t[:, None] + 1e-12
def Kplus(mm):
    K = solve_triangular(np.eye(n) + (mm * mm / rho) * Phi, Phi, lower=False, unit_diagonal=True)
    lam, V = np.linalg.eigh(1j * (K - K.T)); s = lam > 0; return -1j * ((V[:, s] * lam[s]) @ V[:, s].conj().T) * fwd
ts = -L + 6; g = np.exp(-(x / 3.0) ** 2); f = np.where(np.abs(t - ts) < 0.45, g, 0.0); rd = (t > ts + 2) & (t < L - 5) & (np.abs(x) < L - 8)
lv, inv = np.unique(np.round(t, 9), return_inverse=True)
def read(phi, lo, hi):
    tt, ss = [], []
    for j in range(len(lv)):
        Z = (inv == j) & rd
        if Z.any(): tt.append(lv[j]); ss.append((g[Z] * phi[Z]).sum() / g[Z].sum())
    tt, ss = np.array(tt), np.array(ss); best = None
    for Om in np.linspace(lo, hi, 2001):
        A_ = np.c_[np.exp(1j * np.outer(tt, [Om])), np.ones_like(tt)]; cf = np.linalg.lstsq(A_, ss, rcond=None)[0]; rr = np.linalg.norm(A_ @ cf - ss) / np.linalg.norm(ss)
        if best is None or rr < best[0]: best = (rr, Om)
    return best[1]
K1 = Kplus(m); K2 = Kplus(mp); B = -(mp * mp - m * m) / rho * np.ones(n)
a = read(K1.T @ f, 0.5 * m, 1.6 * m); b = read(K2.T @ f, 0.5 * m, 1.6 * m); c = read(np.linalg.solve(np.eye(n) - K1.T * B[None, :], K1.T @ f), 0.5 * m, 1.6 * m)
print('ρ = %g, L = %g: K₊(m = %.3f) читается %.4f; K₊(m′ = %.3f) — %.4f (сдвиг %+.4f); вставка δm² в K₊(m) — %.4f (сдвиг %+.4f); отношение %.3f' % (
    rho, L, m, a, mp, b, b - a, c, c - a, (c - a) / (b - a)), flush=True)
