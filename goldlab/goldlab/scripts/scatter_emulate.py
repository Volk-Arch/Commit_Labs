"""В7, эталон тем же «прибором»: две частицы в непрерывной среде, √(p₁² + m²) + √(p₂² + m²) + g²e^{−μ|x₁ − x₂|}/2μ; источники — те же гауссы с импульсами ±p
(вес 1/2ω), чтение — та же доля прошедших T = Σ_{x₁ > x₂}|ψ|²/Σ|ψ|² в окне |x| < L − |t| − 1, усреднение по t ∈ [TR0, TR1].
Использование: python scatter_emulate.py m mu g2 D0 L p [p …]"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import sys, os, math, numpy as np
m, mu, g2, D0, L = map(float, sys.argv[1:6]); PS = [float(v) for v in sys.argv[6:]]; WID = float(os.environ.get('WID', '2'))
NG = 256; B = 60.0; dx = B / NG; xg = (np.arange(NG) - NG // 2) * dx; p_ = 2 * np.pi * np.fft.fftfreq(NG, dx); w = np.sqrt(p_ ** 2 + m * m)
X1, X2 = np.meshgrid(xg, xg, indexing='ij'); W2 = w[:, None] + w[None, :]; V = g2 * np.exp(-mu * np.abs(X1 - X2)) / (2 * mu)
ts = -L + 6; TR0, TR1 = float(os.environ.get('TR0', '0')), float(os.environ.get('TR1', '4')); dt = 0.05
for p in PS:
    out = {}
    for on in (0, 1):
        a = np.fft.ifft(np.fft.fft(np.exp(-((xg + D0) / WID) ** 2 + 1j * p * xg)) / (2 * w)); b = np.fft.ifft(np.fft.fft(np.exp(-((xg - D0) / WID) ** 2 - 1j * p * xg)) / (2 * w))
        psi = np.outer(a, b); eV = np.exp(-0.5j * dt * V * on); eT = np.exp(-1j * W2 * dt); Ts = []
        for k in range(int(round((TR1 - ts) / dt)) + 1):
            tk = ts + k * dt
            if tk >= TR0 and k % 4 == 0:
                ok = np.abs(xg) < L - abs(tk) - 1; Bm = np.abs(psi[np.ix_(ok, ok)]) ** 2; A1, A2 = np.meshgrid(xg[ok], xg[ok], indexing='ij'); Ts.append(Bm[A1 > A2].sum() / Bm.sum())
            psi = eV * np.fft.ifft2(eT * np.fft.fft2(eV * psi))
        out[on] = np.mean(Ts)
    print('эмуляция p = %.2f: прошедших T = %.3f; без взаимодействия %.3f' % (p, out[1], out[0]), flush=True)
