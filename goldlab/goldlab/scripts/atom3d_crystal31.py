"""Перенос atom3d31 (водород 3D-показ, решётка счёта) на кристалл — блок G/D3 (§651).
Кристалл-версия: орбитали атома на срезе из порядка (slice_build: моды «общее будущее», k(λ) по символу, расстояние σ̂ из порядка,
ядро — юкава-счёт), |ψ|² на событиях среза → интерполяция на регулярную сетку → 3D-объём (show3d). 1s/2s/2p_z — нижние состояния,
2p_z — наибольшее ⟨z²⟩ в тройке (поворот внутри вырожденного подпространства, не подгонка). Показ формы; уровни со сходимостью — levels_crystal31.
Запуск: python atom3d_crystal31.py [RHO=1] [NG=40]; VOLSAVE=<npz> — сохранить объёмы для показа."""
import os, sys, math, time
import numpy as np
from scipy.interpolate import griddata
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.world.slice import slice_build
T0 = time.time()
rho = float(os.environ.get('RHO', '1')); h = 12; R = 9; T = 3; alpha = float(os.environ.get('AL', '1.5')); lamg = float(os.environ.get('LAMG', '0.75')); m = float(os.environ.get('MM', '1.0'))   # α=1.5: резольвента связывает 1s+2p (показ формы)
Ng = int(os.environ.get('NG', '40')); g = rho ** -0.25; lam = lamg / g; Rw = R - 1.0; WW = 5.0
cache = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'work', 'levels_crystal31_rho%g.npz' % rho)
os.makedirs(os.path.dirname(cache), exist_ok=True)
S = slice_build(rho, h, R, T, cache=cache if os.path.exists(cache) else None)
V = S['V']; kk = S['kk']; inb = kk <= S['Kres']; V = V[:, inb]; kk = kk[inb]
ic = S['ic']; rhA = S['rhA']; XA = S['XA']; xc = S['xc']; rho_s = S['rho_s']
rA = np.linalg.norm(XA[:, 1:] - xc[1:], axis=1)
wall = np.where(rhA > Rw, WW, 0.0); E = np.sqrt(kk ** 2 + m * m)
nz = kk > 0.05; G1 = (V[:, nz] / kk[nz] ** 2) @ V[:, nz].T          # K⁻² резольвента лапласиана порядка (без расстояния, §662)
U = -4 * math.pi * alpha * rho_s * G1[:, ic]
Hb = V.T @ (np.diag(U + wall) @ V) + np.diag(E); ev, EVb = np.linalg.eigh(Hb)
nb = int((ev < m).sum()); Orb = V @ EVb[:, :nb]
print('водород на кристалле ρ=%g: срез %d событий, мод %d, связанных %d; E−m = %s   %.0f с' % (rho, S['nA'], inb.sum(), nb, ' '.join('%.4f' % (v - m) for v in ev[:min(nb, 6)]), time.time() - T0), flush=True)
# 1s — нижнее; 2s — следующее s-подобное (ненулевое у ядра); 2p — тройка, 2p_z по ⟨z²⟩
psi = Orb.astype(complex); zc = XA[:, 3] - xc[3]
s1 = psi[:, 0]
if nb >= 2:
    rest = psi[:, 1:min(6, nb)]
    core_amp = np.abs(rest) ** 2 * np.exp(-rA[:, None] / 1.0)
    s2 = rest[:, int(np.argmax(core_amp.sum(0)))]
    Q = np.linalg.svd(np.eye(rest.shape[1]) - np.outer(rest[ic].conj(), rest[ic]) / max(float(np.sum(np.abs(rest[ic]) ** 2)), 1e-12))[0][:, :3]
    P = rest @ Q; Z2 = zc ** 2; evp, Vp = np.linalg.eigh(P.T.conj() @ (Z2[:, None] * P)); pz = P @ Vp[:, -1]
else:
    s2 = s1; pz = s1
nrm = lambda f: np.abs(f) ** 2 / max((np.abs(f) ** 2).sum(), 1e-12)
rm = [float((nrm(f) * rA).sum()) for f in (s1, s2, pz)]
print('   ⟨r⟩: 1s %.3f, 2s %.3f, 2p %.3f (в единицах среза; a₀=1/(mα)=%.2f)   %.0f с' % (*rm, 1 / (m * alpha), time.time() - T0), flush=True)
# интерполяция |ψ|² на регулярную сетку Ng³ (окно ±R)
ax = np.linspace(-R, R, Ng); G = np.stack(np.meshgrid(ax, ax, ax, indexing='ij'), -1).reshape(-1, 3) + xc[1:]
def grid(f):
    return griddata(XA[:, 1:], nrm(f), G, method='linear', fill_value=0.0).reshape(Ng, Ng, Ng).astype(np.float32)
s1g, s2g, pzg = grid(s1), grid(s2), grid(pz)
print('   сетка %d³ готова   %.0f с' % (Ng, time.time() - T0), flush=True)
if os.environ.get('VOLSAVE'):
    np.savez_compressed(os.environ['VOLSAVE'], s1=s1g, s2=s2g, pz=pzg, E=(ev[:min(nb, 6)] - m), A=1 / (m * alpha), Ng=Ng)
    print('   объёмы сохранены: %s' % os.environ['VOLSAVE'], flush=True)
print('перенос atom3d31: готово', flush=True)