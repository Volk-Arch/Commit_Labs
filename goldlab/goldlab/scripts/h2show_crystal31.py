"""Показ: молекула H₂ НА КРИСТАЛЛЕ в 3D — ЧИТАЕТ ИЗ ПРИБОРА-РЕЗОЛЬВЕНТЫ (§869, G28, перенос со slice-inline).
Физика (2 ядра+2e FCI, орбитали/CI-вектор, атомы H у ядер) — instruments/resolvent.h2_states (ОДИН расчёт с h2_binding,
тот же прибор, что молекула на движке); здесь только визуализация: плотности из CI-вектора через 1-RDM → сетка → 3D-объёмы.
Показ: ρ двух электронов; плотность связи ρ_H₂ − ρ_H(A) − ρ_H(B) (атомы H тем же прибором у каждого ядра);
где второй электрон, если первый у ядра A. Второе ядро — событие на разносе ~Rt (локализация, не поле).
Запуск: python h2show_crystal31.py [RHO=1] [RT=1.5] [NG=40] [HW=6]; VOLSAVE=<npz> — сохранить объёмы для показа."""
import os, sys, math, time
import numpy as np
from scipy.interpolate import griddata
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.world.slice import slice_build, slice_cache
from goldlab.instruments import resolvent
T0 = time.time()
rho = float(os.environ.get('RHO', '1')); h = float(os.environ.get('HH', '12')); R = float(os.environ.get('RR', '9')); T = 3
m = float(os.environ.get('MM', '1.0')); alpha = float(os.environ.get('AL', '0.8'))   # канон: m=1, α=0.8 → a₀=1/(mα)=1.25
nb = int(os.environ.get('NB', '8')); Rt = float(os.environ.get('RT', '1.5'))
Ng = int(os.environ.get('NG', '40')); HW = float(os.environ.get('HW', '6.0'))
cache = slice_cache(os.environ.get('GOLDLAB_WORK', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'work')), rho, h, R, T)
os.makedirs(os.path.dirname(cache), exist_ok=True)
W = slice_build(rho, h, R, T, cache=cache if os.path.exists(cache) else None, dist=False)
XA = W['XA']; xc = W['xc']
# волновая функция H₂ — из прибора (резольвента K⁻² без расстояния, §662; один расчёт с h2_binding)
st = resolvent.h2_states(W, m, alpha, Rt, nb=nb)
ic = int(st['ic']); b_ = int(st['b']); Rtr = float(st['Rsep'])
xB = XA[b_, 1:]; Rvec = xB - xc[1:]
print('H₂ на кристалле ρ=%g: срез %d событий, мод в полосе %d (K≤%.2f); a₀=1/(mα)=%.2f   %.0f с'
      % (rho, W['nA'], int((W['kk'] <= W['Kres']).sum()), W['Kres'], 1 / (m * alpha), time.time() - T0), flush=True)
print('   ядро A — центральное событие, ядро B — событие на разносе %.2f (%.2f a₀, локализация не поле)   %.0f с'
      % (Rtr, Rtr * m * alpha, time.time() - T0), flush=True)
eA, oA = st['eA'], st['oA']; eB, oB = st['eB'], st['oB']
pA = np.abs(oA) ** 2; pA /= pA.sum(); pB = np.abs(oB) ** 2; pB /= pB.sum()
ev, Orb, eri = st['ev'], st['Orb'], st['eri']; w2, c2, dets = st['w2'], st['c2'], st['dets']; Vnn = st['Vnn']
E2 = float(w2[0] + Vnn); E2t = float(w2[1] + Vnn); De = (eA - m) + (eB - m) - (E2 - 2 * m)
# КВ-вектор → гемингал C (строка — орбиталь α, столбец — β) и 1-RDM.
# КВ хранит детерминанты в СОРТИРОВАНном порядке спин-орбиталей: при j<i порядок (jβ, iα) = −|iα jβ⟩, знак обязателен.
C = np.zeros((nb, nb))
for k, d in enumerate(dets):
    ia = [p for p in d if p % 2 == 0]; ib = [p for p in d if p % 2 == 1]
    if len(ia) == 1 and len(ib) == 1: C[ia[0] // 2, ib[0] // 2] = (-1) ** d.index(ia[0]) * c2[k, 0]
Tm = 0.5 * (C + C.T)                                                  # пространственный гемингал синглета
gam = C @ C.T + C.T @ C                                              # 1-RDM (сумма по спину), точная для N=2
sg = float((Tm ** 2).sum())                                           # вес синглета (1 — чистый синглет)
rho2 = np.einsum('xi,ij,xj->x', Orb, gam, Orb); rho2 *= 2.0 / rho2.sum()
cond = np.abs(Orb @ (Tm @ Orb[ic])) ** 2; cond /= cond.sum()           # где второй, если первый у ядра A
bond = rho2 - pA - pB
# независимая проверка: энергия из 1-RDM/геминала против собственного значения КВ
Echk = float(np.sum(np.diag(gam) * ev[:nb]) + np.einsum('ij,kl,ikjl->', C, C, eri)) + Vnn
print('   E(H₂) − 2m = %+.4f, атомы H у A/B %+.4f/%+.4f, D_e = %+.4f; триплет %+.4f (выше синглета на %+.4f)   %.0f с'
      % (E2 - 2 * m, eA - m, eB - m, De, E2t - 2 * m, E2t - E2, time.time() - T0), flush=True)
qb = float(bond[bond > 0].sum()); corr = float(cond[b_] / cond[ic])
print('   связь: заряд, перенесённый в связь %.4f e; корреляция ρ(r₂ у B | r₁ у A)/ρ(r₂ у A | r₁ у A) = %.3f; вес синглета %.4f'
      % (qb, corr, sg), flush=True)
print('   проверка: tr γ = %.6f (N=2), Σ плотность связи = %+.2e (заряд сохранён), E из γ/геминала %+.6f против КВ %+.6f (Δ %.1e)'
      % (float(np.trace(gam)), float(bond.sum()), Echk, E2, abs(Echk - E2)), flush=True)
# сетка показа: ось x — вдоль A→B (поворот только кадра, не кристалла), центр — середина связи
e1 = Rvec / Rtr; ax = np.eye(3)[int(np.argmin(np.abs(e1)))]; e2 = np.cross(e1, ax); e2 /= np.linalg.norm(e2); e3 = np.cross(e1, e2)
mid = 0.5 * (xc[1:] + xB); u = np.linspace(-HW, HW, Ng); dx = 2 * HW / (Ng - 1)
G = (mid[None, None, None, :] + u[:, None, None, None] * e1 + u[None, :, None, None] * e2 + u[None, None, :, None] * e3).reshape(-1, 3)
def grid(f):
    return griddata(XA[:, 1:], f, G, method='linear', fill_value=0.0).reshape(Ng, Ng, Ng).astype(np.float32)
rg = grid(rho2); bg = grid(bond); cg = grid(cond)
print('   сетка %d³ (окно ±%.1f, шаг %.3f) готова   %.0f с' % (Ng, HW, dx, time.time() - T0), flush=True)
if os.environ.get('VOLSAVE'):
    iA = (HW - Rtr / 2) / dx; iB = (HW + Rtr / 2) / dx; c0 = (Ng - 1) / 2
    np.savez_compressed(os.environ['VOLSAVE'], rho=rg, bondp=np.maximum(bg, 0), bondm=np.maximum(-bg, 0), cond=cg,
                        E=E2, De=De, Rt=Rtr, Ro=Rtr, Ng=Ng, dx=dx, A=1 / (m * alpha), sing=sg, q=qb, corr=corr,
                        nucA=np.array([iA, c0, c0]), nucB=np.array([iB, c0, c0]))
    print('   объёмы сохранены: %s' % os.environ['VOLSAVE'], flush=True)
print('показ H₂ из резольвенты: готово', flush=True)