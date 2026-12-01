"""Показ: орбитали водорода НА КРИСТАЛЛЕ в 3D — ЧИТАЕТ ИЗ ПРИБОРА-РЕЗОЛЬВЕНТЫ (§869, G28, перенос со slice-inline).
Физика (уровни/орбитали) — instruments/resolvent.field + levels (тот же прибор, что атом на движке, один читатель);
здесь только визуализация: |ψ|² на событиях окна → интерполяция на регулярную сетку → 3D-объём (show3d).
1s/2s/2p_z — нижние состояния, 2p_z — наибольшее ⟨z²⟩ в тройке (поворот внутри вырожденного подпространства, не подгонка).
Показ формы; энергии со сходимостью — mf_single31/bindconv31. Запуск: python atom3d_crystal31.py [RHO=1] [NG=40]; VOLSAVE=<npz>."""
import os, sys, math, time
import numpy as np
from scipy.interpolate import griddata
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.world.slice import slice_build, slice_cache
from goldlab.instruments import resolvent
T0 = time.time()
rho = float(os.environ.get('RHO', '1')); h = 12; R = 9; T = 3; alpha = float(os.environ.get('AL', '0.8')); m = float(os.environ.get('MM', '1.0'))   # α=0.8 канон; 2p связывается при достаточном разрешении (ρ/полоса), НЕ подгонкой α
Ng = int(os.environ.get('NG', '40')); Rw = R - 1.0
cache = slice_cache(os.environ.get('GOLDLAB_WORK', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'work')), rho, h, R, T)
os.makedirs(os.path.dirname(cache), exist_ok=True)
W = slice_build(rho, h, R, T, cache=cache if os.path.exists(cache) else None, dist=False)
XA = W['XA']; xc = W['xc']; ic = int(W['ic'])
rA = np.linalg.norm(XA[:, 1:] - xc[1:], axis=1)
# орбитали — из прибора (резольвента K⁻² без расстояния, §662); бит-в-бит та же задача, что прежний slice-inline
ev, rmean, EV = resolvent.levels(W, m, U=resolvent.field(W, alpha), nlev=6)
nb = int((ev < 0).sum())                                   # связанные (E−m<0); при полосе K≤1.8 обычно только 1s
psi = EV[:, :max(nb, 1)].astype(complex)
print('водород на кристалле ρ=%g: срез %d событий, мод %d, связанных %d; E−m = %s   %.0f с' % (rho, W['nA'], int((W['kk'] <= W['Kres']).sum()), nb, ' '.join('%.4f' % v for v in ev[:min(max(nb, 1), 6)]), time.time() - T0), flush=True)
# 1s — нижнее; 2p_z — наибольшее ⟨z²⟩ в тройке (поворот внутри вырожденного подпространства, не подгонка).
# ЧЕСТНО: 2p показывается только если связан (nb≥4); при недостаточном разрешении полосы K 2p не связан — показываем 1s и отмечаем это (НЕ подгоняем α).
zc = XA[:, 3] - xc[3]
s1 = psi[:, 0]; has2p = nb >= 4
if has2p:
    rest = psi[:, 1:min(6, nb)]
    Q = np.linalg.svd(np.eye(rest.shape[1]) - np.outer(rest[ic].conj(), rest[ic]) / max(float(np.sum(np.abs(rest[ic]) ** 2)), 1e-12))[0][:, :3]
    P = rest @ Q; Z2 = zc ** 2; evp, Vp = np.linalg.eigh(P.T.conj() @ (Z2[:, None] * P)); pz = P @ Vp[:, -1]
else:
    pz = None
nrm = lambda f: np.abs(f) ** 2 / max((np.abs(f) ** 2).sum(), 1e-12)
print('   ⟨r⟩ 1s %.3f (a₀=1/(mα)=%.2f); 2p связан: %s' % (float(rmean[0]), 1 / (m * alpha), 'да' if has2p else 'НЕТ — разрешение полосы K≤%.2f (открыто; α не подгоняем)' % W['Kres']), flush=True)
# интерполяция |ψ|² на регулярную сетку Ng³ (окно ±R)
ax = np.linspace(-R, R, Ng); G = np.stack(np.meshgrid(ax, ax, ax, indexing='ij'), -1).reshape(-1, 3) + xc[1:]
def grid(f):
    return griddata(XA[:, 1:], nrm(f), G, method='linear', fill_value=0.0).reshape(Ng, Ng, Ng).astype(np.float32)
s1g = grid(s1); pzg = grid(pz) if has2p else None
print('   сетка %d³ готова   %.0f с' % (Ng, time.time() - T0), flush=True)
if os.environ.get('VOLSAVE'):
    d = dict(s1=s1g, E=ev[:min(max(nb, 1), 6)], A=1 / (m * alpha), Ng=Ng, has2p=np.bool_(has2p))
    if has2p: d['pz'] = pzg
    np.savez_compressed(os.environ['VOLSAVE'], **d)
    print('   объёмы сохранены: %s' % os.environ['VOLSAVE'], flush=True)
print('показ орбиталей из резольвенты: готово', flush=True)