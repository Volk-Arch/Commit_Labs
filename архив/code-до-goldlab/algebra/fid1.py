"""Одна частица: поле K₊ᵀf на событиях против непрерывной эволюции того же источника (вес 1/2ω) — верность по слоям; с отсечкой мелких мод SJ и без."""
import sys, os, math, numpy as np
sys.path.insert(0, '/home/claude/goldlab')
from goldlab import worlds as Wd
from scipy.linalg import solve_triangular
rho = float(os.environ.get('RHO', '8')); L = float(os.environ.get('LL', '16')); m = math.sqrt(0.25 * rho)
if os.environ.get('WORLD') == 'grid':
    DT0 = float(os.environ.get('DT0', '0.25')); DX0 = 1 / (rho * DT0); TT, XX = np.meshgrid(np.arange(-L, L + 1e-9, DT0), np.arange(-L, L + 1e-9, DX0) + 0.5 * DX0, indexing='ij')
    X = np.c_[TT.ravel(), XX.ravel()]; X = X[np.abs(X[:, 0]) + np.abs(X[:, 1]) <= L]
else: X = Wd.gold11(rho, L).X
o = np.argsort(X[:, 0], kind='stable'); X = X[o]; t, x = X[:, 0], X[:, 1]; n = len(X)
dt_ = t[None, :] - t[:, None]; dx_ = x[None, :] - x[:, None]; Phi = 0.5 * ((dt_ > 1e-12) & (dt_ ** 2 - dx_ ** 2 > 1e-12)); del dt_, dx_
K = solve_triangular(np.eye(n) + 0.25 * Phi, Phi, lower=False, unit_diagonal=True); lam, V = np.linalg.eigh(1j * (K - K.T)); lc = math.sqrt(n) / (4 * math.pi)
ts = -L + 6; gs = lambda xx: np.exp(-(xx / 3.0) ** 2); f = np.where(np.abs(t - ts) < 0.45, gs(x), 0.0)
fwd = t[None, :] > t[:, None] + 1e-12
NG = 1024; B = 80.0; xg = (np.arange(NG) - NG // 2) * B / NG; p = 2 * np.pi * np.fft.fftfreq(NG, B / NG); w = np.sqrt(p * p + m * m)
lv, inv = np.unique(np.round(t, 9), return_inverse=True)
for cf in [float(v) for v in os.environ.get("CUTS", "0").split(",")]:
    s = lam > cf * lc; Kp = -1j * ((V[:, s] * lam[s]) @ V[:, s].conj().T) * fwd; phi = Kp.T @ f
    fids = []
    for j in range(len(lv)):
        if not (ts + 2 < lv[j] < L - 5): continue
        Z = (inv == j) & (np.abs(x) < L - abs(lv[j]) - 0.5)
        # непрерывное: свёртка источника-слэба с e^{−iω(t − t_s)}/2ω, источник — сумма по событиям слэба (как на кристалле)
        src = np.nonzero(np.abs(t - ts) < 0.45)[0]; amp = np.zeros(NG, complex)
        for tsrc in np.unique(np.round(t[src], 9)):
            sel = src[np.abs(t[src] - tsrc) < 1e-9]; fk = np.zeros(NG, complex)
            fk = (gs(x[sel])[:, None] * np.exp(-1j * np.outer(x[sel], p))).sum(0)
            amp += fk * np.exp(-1j * w * (lv[j] - tsrc)) / (2 * w)
        psi = np.fft.ifft(amp * np.exp(1j * p * xg[0])) * NG / B   # ψ(x) на сетке
        psi_e = np.interp(x[Z], xg, psi.real) + 1j * np.interp(x[Z], xg, psi.imag)
        psi_e = psi_e.conj() if os.environ.get("CONJ") else psi_e; ov = np.vdot(psi_e, phi[Z]); fids.append(abs(ov) ** 2 / (np.vdot(psi_e, psi_e).real * np.vdot(phi[Z], phi[Z]).real))
    print('отсечка %g·λc (мод %d): верность одной частицы по слоям: средняя %.3f, мин %.3f' % (cf, s.sum(), np.mean(fids), np.min(fids)), flush=True)
    print('   по слоям:', ' '.join('%.2f' % v for v in fids))
