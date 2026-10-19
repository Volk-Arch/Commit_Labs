"""А2, проверка прибора: непрерывная пара тем же «прибором», что на кристалле. Две частицы на плоскости (x₁, x₂): H = ω₁(p₁) + ω₂(p₂) + F|x₁ − x₂|
(без пар; Солпитер), расщепление по шагам. Источник и чтение — те же гауссы, что в pair_nopair11.py (ядро e^{−(x/2.5)²}, электрон e^{−(x/3)²}, импульсный вес 1/2ω
от источника K₊), то же окно времени и та же одномодовая подгонка scanfit. Если «кристалл выше эталона» — свойство прибора, эмуляция покажет то же.
Использование: python pair_emulate.py m1 m2 F L"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import sys, math, numpy as np
m1, m2, F, L = map(float, sys.argv[1:5]); import os; CLEAN = bool(os.environ.get('CLEAN'))
N = int(sys.argv[5]) if len(sys.argv) > 5 else 256; B = 70.0; dx = B / N
x = (np.arange(N) - N // 2) * dx; p = 2 * np.pi * np.fft.fftfreq(N, dx); X1, X2 = np.meshgrid(x, x, indexing='ij'); P1, P2 = np.meshgrid(p, p, indexing='ij')
w1, w2 = np.sqrt(P1 ** 2 + m1 ** 2), np.sqrt(P2 ** 2 + m2 ** 2)
gN = np.exp(-(x / 2.5) ** 2); gE = np.exp(-(x / 3.0) ** 2)
ts = -L + 6; t0, t1 = ts + 2, L - 5; dt = 0.05; nst = int(round((t1 - ts) / dt))
def run(F_, which):
    """which: 'pair' — обе частицы; 'N' / 'E' — одна частица (другая — безмассовый наблюдатель не нужен: считаем одномерно)."""
    if which == 'pair':
        f = np.outer(gN, gE); psi = np.fft.ifft2(np.fft.fft2(f) / (2 * w1 * 2 * w2)); V = F_ * np.abs(X1 - X2); T = w1 + w2; g = np.outer(gN, gE)
    else:
        m_, gg = (m1, gN) if which == 'N' else (m2, gE); w = np.sqrt(p ** 2 + m_ ** 2)
        psi = np.fft.ifft(np.fft.fft(gg) / (2 * w)); V = 0 * x; T = w; g = gg
    eV = np.exp(-0.5j * V * dt); eT = np.exp(-1j * T * dt); tt, ss = [], []
    ft = np.fft.fft2 if which == 'pair' else np.fft.fft; ift = np.fft.ifft2 if which == 'pair' else np.fft.ifft
    for k in range(nst + 1):
        tk = ts + k * dt
        if tk >= t0 and k % 4 == 0: tt.append(tk); ss.append((g * psi).sum())
        psi = eV * ift(eT * ft(eV * psi))
    return np.array(tt), np.array(ss)
def scanfit(tt, s, lo, hi):
    best = None
    for Om in np.linspace(lo, hi, 1401):
        A_ = np.c_[np.exp(-1j * np.outer(tt, [Om])), np.ones_like(tt)] if CLEAN else np.c_[np.exp(-1j * np.outer(tt, [Om, -Om])), tt]; cf = np.linalg.lstsq(A_, s, rcond=None)[0]; rr = np.linalg.norm(A_ @ cf - s) / np.linalg.norm(s)
        if best is None or rr < best[0]: best = (rr, Om)
    return best[1]
wN = scanfit(*run(0, 'N'), 0.5 * m1, 1.6 * m1); wE = scanfit(*run(0, 'E'), 0.5 * m2, 1.6 * m2)
M0 = wN + wE; r0 = run(0.0, 'pair'); r1 = run(F, 'pair'); f0 = scanfit(*r0, M0 - 0.25, M0 + 0.6); f1 = scanfit(*r1, M0 - 0.25, M0 + 0.6)
np.save('pemu_free.npy', np.c_[r0[0], r0[1].real, r0[1].imag]); np.save('pemu_int.npy', np.c_[r1[0], r1[1].real, r1[1].imag])
sys.path.insert(0, _HERE); from salpeter_ref import levels
ref = levels(F, [m1, m2], N=1024, Lb=80.0)[0] - m1 - m2
print('m₁ = %g, m₂ = %g, F = %g, L = %g: прибор на непрерывной паре — свободные %.4f / %.4f, свободная пара %+.4f, пара с F %+.4f; истинный уровень (Солпитер) %+.4f' % (
    m1, m2, F, L, wN, wE, f0 - M0, f1 - M0, ref), flush=True)
