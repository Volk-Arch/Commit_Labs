"""А2, корень множителя 1.3: «переизлучение слоя». Для свободного поля φ = K₊ᵀf положительной частоты непрерывная теория даёт
  Σ_{i ∈ слой l} K₊(i, i′)·φ(i) = ρ·dt_l·(−i/2ω)·φ(i′)   (для всех i′ позже слоя).
Вершина пары — произведение двух таких переизлучений, поэтому её вес ∝ R_l², R_l — отношение левой части к правой. Меряем R_l по слоям."""
import sys, os, math, numpy as np
sys.path.insert(0, '/home/claude/goldlab')
from goldlab import worlds as Wd
from scipy.linalg import solve_triangular
L = float(os.environ.get('LL', '20')); rho = 4.0; m = float(os.environ.get('MM', '1.0'))
if os.environ.get('WORLD') == 'grid':
    DT0 = float(os.environ.get('DT0', '0.3')); DX0 = 1 / (rho * DT0); tg_ = np.arange(-L, L + 1e-9, DT0); xg_ = np.arange(-L, L + 1e-9, DX0)
    TT, XX = np.meshgrid(tg_, xg_, indexing='ij'); X = np.c_[TT.ravel(), XX.ravel()]; X = X[np.abs(X[:, 0]) + np.abs(X[:, 1]) <= L]
else: X = Wd.gold11(rho, L).X
o = np.argsort(X[:, 0], kind='stable'); X = X[o]; t, x = X[:, 0], X[:, 1]; n = len(X)
dt_ = t[None, :] - t[:, None]; dx_ = x[None, :] - x[:, None]; Phi = 0.5 * ((dt_ > 1e-12) & (dt_ ** 2 - dx_ ** 2 > 1e-12)); del dt_, dx_
K = solve_triangular(np.eye(n) + (m * m / rho) * Phi, Phi, lower=False, unit_diagonal=True)
lam, V = np.linalg.eigh(1j * (K - K.T)); s = lam > 0; Kp = -1j * ((V[:, s] * lam[s]) @ V[:, s].conj().T) * (t[None, :] > t[:, None] + 1e-12); del V
ts = -L + 6; f = np.where(np.abs(t - ts) < 0.45, np.exp(-(x / 4.0) ** 2), 0.0); phi = Kp.T @ f
lv, inv = np.unique(np.round(t, 9), return_inverse=True); dtl = np.gradient(lv)
# частота свободного поля — из самого поля (фаза в центре), ω берём из массы с поправкой на пакет: ω ≈ √(m² + ⟨p²⟩), ⟨p²⟩ = 1/σ² для e^{−(x/4)²}... берём m (широкий пакет)
om = m
tgt = (t > 0) & (t < L - 6) & (np.abs(x) < 4)
rows = []
for j in range(len(lv)):
    if not (ts + 2 < lv[j] < -2): continue
    Z = inv == j; Zc = Z & (np.abs(x) < L - abs(lv[j]) - 1)
    lhs = (Kp[Zc][:, tgt] * phi[Zc][:, None]).sum(0); rhs = rho * dtl[j] * (-1j / (2 * om)) * phi[tgt]
    R = (rhs.conj() @ lhs) / (rhs.conj() @ rhs); dens = Z.sum() / (2 * (L - abs(lv[j]))); rows.append((lv[j], dtl[j], dens / (rho * dtl[j]), R.real, R.imag))
R = np.array(rows)
print('мир %s L=%g m=%g: слоёв %d; R (переизлучение/непрерывное): среднее %.3f (мнимая %.3f), разброс %.3f; ⟨R²⟩ = %.3f; R при плотности слоя/ρdt: корреляция %.2f' % (
    os.environ.get('WORLD', 'gold'), L, m, len(R), R[:, 3].mean(), R[:, 4].mean(), R[:, 3].std(), (R[:, 3] ** 2).mean(), np.corrcoef(R[:, 2], R[:, 3])[0, 1]))
for dtv in np.unique(np.round(R[:, 1], 3)): sel = np.abs(R[:, 1] - dtv) < 2e-3; print('   dt = %.3f: слоёв %d, R = %.3f, плотность/ρdt = %.3f' % (dtv, sel.sum(), R[sel, 3].mean(), R[sel, 2].mean()))
