"""Швингер, шаг 6: плотность моря δn(x) = ρL·δP₊(i, i) (первый порядок, только «настоящие» моды |λ| > cf·√n/4π) против V(x) на среднем срезе.
Эталон: δn = ∓V/π (обе киральности в одной компоненте). LAT=1 — световая решётка (u, v целые), иначе золотой кристалл."""
import sys, os, math, time, numpy as np
sys.path.insert(0, '/home/claude/goldlab')
from goldlab import worlds as Wd
from goldlab.causal import causal
from goldlab.propagate import GridField, corner_phase_general
rho = float(os.environ.get('RHO', '4')); v0 = float(os.environ.get('V0', '0.02')); WID = float(os.environ.get('WID', '2'))
L = float(os.environ.get('LL', '10')); CUTF = [float(s) for s in os.environ.get('CUTS', '0.5,1,2').split(',')]; TW = float(os.environ.get('TW', '0.3'))
Vf = lambda xx: v0 * np.exp(-xx * xx / (2 * WID * WID))
if os.environ.get('LAT'):
    h = math.sqrt(2 / rho); g = np.arange(-math.floor(L / h), math.floor(L / h) + 1) * h
    UU, VV = np.meshgrid(g, g, indexing='ij'); UU, VV = UU.ravel(), VV.ravel(); t, x = (UU + VV) / 2, (VV - UU) / 2; n = len(t)
    C = ((UU[:, None] > UU[None, :] + 1e-9) & (VV[:, None] > VV[None, :] + 1e-9))
else:
    w = Wd.gold11(rho, L); t, x, n = w.t, w.x, w.n; C = causal(w.X)
I, J = np.nonzero(C)
tg = np.arange(-L - 0.5, L + 0.51, 0.05); xg = np.arange(-L - 0.5, L + 0.51, 0.05); Tm, Xm = np.meshgrid(tg, xg, indexing='ij')
def H(vv, side=1):
    Uf = GridField(tg, xg, vv * Vf(Xm)); Phi = np.zeros((n, n), complex)
    Phi[I, J] = 0.5 * np.exp(1j * corner_phase_general(Uf, t[I], x[I], t[J], x[J], side)); return 1j * (Phi - Phi.conj().T)
H0 = H(0.0); lam, V = np.linalg.eigh(H0); lc = math.sqrt(n) / (4 * math.pi)
print('n = %d, λc = %.2f, мод |λ| > λc: %d' % (n, lc, (np.abs(lam) > lc).sum()))
sel = np.abs(t) < TW + 1e-9
for side in (1, -1):
    dH = V.conj().T @ (H(1.0, side) - H0) @ V
    for cf in CUTF:
        a = lam > cf * lc; b = lam < -cf * lc; M = dH[np.ix_(a, b)] / (lam[a][:, None] - lam[b][None, :])
        d = 2 * np.einsum('ia,ab,ib->i', V[:, a], M, V[:, b].conj()).real * rho * L
        xs = x[sel]; ys = d[sel]; A = Vf(xs); k = (A @ ys) / (A @ A); r = np.corrcoef(A, ys)[0, 1]
        order = np.argsort(xs)
        print('сторона %+d отсечка %g: δn = %.3f·V/π (эталон ∓1), форма %.3f; профиль x: δn·π/v0 %s' % (side, cf, k * math.pi, r,
              ' '.join('%.1f:%.2f' % (xs[o], ys[o] * math.pi / v0) for o in order[::max(1, len(order) // 14)])), flush=True)
