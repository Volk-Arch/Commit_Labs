"""Г9: сверка волновых функций. Непрерывная тройка (тот же источник, точная эволюция) в моменты и в точках событий слоёв кристалла; для каждого слоя
c(t) = ⟨ψ, A⟩/⟨ψ, ψ⟩ (комплексный масштаб) и верность F = |⟨ψ, A⟩|²/(|ψ|²|A|²). Использование: python fid_emulate.py m g L mode (dump_<mode>.npz)."""
import sys, os, math, numpy as np
from scipy.interpolate import RegularGridInterpolator as RGI
m, g, L = map(float, sys.argv[1:4]); md = sys.argv[4]; NG = 64; B = 40.0
sig = math.pi / 2 * g * g; dx = B / NG; x = (np.arange(NG) - NG // 2) * dx; p = 2 * np.pi * np.fft.fftfreq(NG, dx); w = np.sqrt(p * p + m * m)
X1, X2, X3 = np.meshgrid(x, x, x, indexing='ij'); W = sum(np.meshgrid(w, w, w, indexing='ij'))
VV = {'free': 0 * X1, 'meson2': sig * np.abs(X1 - X2), 'baryon': 0.5 * sig * (np.abs(X1 - X2) + np.abs(X2 - X3) + np.abs(X1 - X3))}[md]
gs = np.exp(-(x / 3.0) ** 2); ph1 = np.fft.ifft(np.fft.fft(gs) / (2 * w)); psi = np.einsum('i,j,k->ijk', ph1, ph1, ph1)
D = np.load('dump_%s.npz' % md); T = D['ts']; ts = -L + 6; dt = 0.05; eV = np.exp(-0.5j * VV * dt); eT = np.exp(-1j * W * dt); tc = ts; out = []
for k, tk in enumerate(T):
    while tc + dt / 2 < tk: psi = eV * np.fft.ifftn(eT * np.fft.fftn(eV * psi)); tc += dt
    xs = D['x%d' % k]; A = D['a%d' % k]; a, b, c = np.meshgrid(xs, xs, xs, indexing='ij'); pts = np.c_[a.ravel(), b.ravel(), c.ravel()]
    ip = RGI((x, x, x), psi.real, bounds_error=False, fill_value=0)(pts) + 1j * RGI((x, x, x), psi.imag, bounds_error=False, fill_value=0)(pts)
    Ar = A.ravel(); ov = np.vdot(ip, Ar); out.append((tk, ov / np.vdot(ip, ip), abs(ov) ** 2 / (np.vdot(ip, ip).real * np.vdot(Ar, Ar).real)))
np.save('fid_%s.npy' % md, np.array([(a, c.real, c.imag, f) for a, c, f in out]))
for a, c, f in out: print('t = %5.1f: верность %.3f, |c| %.4g, фаза c %+.3f' % (a, f, abs(c), np.angle(c)))
