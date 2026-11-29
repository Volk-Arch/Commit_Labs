"""КАРТА ТРУБКИ E² ИЗ ДИНАМИКИ КРИСТАЛЛА (§875–876, трубка YM) — РАБОЧАЯ МЕТОДИКА ymtube31 (§29), перенесённая на причинный граф.
Почему ymtube31 отображал трубку (§876): (1) локальные плакеты решётки, (2) APE-сглаживание связей (гасит УФ-шум),
(3) петля Вильсона W(x₀) В КАЖДОМ узле + корреляция с s(x₀+r) — усреднение по положениям источников (огромная статистика),
(4) ~120 конфигураций, (5) электрическая компонента. Здесь те же приёмы на кристалле:
много пар источников (усреднение положений, аналог FFT), APE-сглаживание связей кристалла, мелкие ромбы (размах<RSIZE —
большие нелокальные ромбы ~6200/событие размазывают фон §874), больше конф. E²(b)=⟨W·s(b)⟩/⟨W⟩−⟨s⟩, b=(u вдоль оси, v поперёк).
Запуск: python ymtube_crystal31.py [HH RR BETA NCONF NSWEEP RSEP RSIZE NSMEAR NPAIR]."""
import os as _os, sys as _sys, time
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import numpy as np
from goldlab.world import rules31 as R31
from goldlab.physics import ymcrystal as YC
from goldlab.physics.ym import ym_reunit

T0 = time.time()
H = float(_os.environ.get('HH', '6')); RR = float(_os.environ.get('RR', '3')); beta = float(_os.environ.get('BETA', '0.2'))
nconf = int(_os.environ.get('NCONF', '20')); nsweep = int(_os.environ.get('NSWEEP', '12')); Rsep = float(_os.environ.get('RSEP', '2.0'))
RSIZE = float(_os.environ.get('RSIZE', '1.5')); nsmear = int(_os.environ.get('NSMEAR', '6')); npair = int(_os.environ.get('NPAIR', '40'))
run = R31.Run(rho=1.0, H=H, R=RR, shape='cylinder', m=1.0, sort='u', al=0.8, field=False)
ew = R31.launch(run); X = ew.X; n = ew.n
g = YC.crystal_graph(X, 1.0)
t = X[:, 0]; tmin = t.min(); bottom = np.flatnonzero(t < tmin + 1.0)
# много пар источников на разносе ~Rsep (усреднение положений — аналог FFT-суммы по x₀ в ymtube31)
pairs = []
for i in range(len(bottom)):
    for j in range(i + 1, len(bottom)):
        d = np.linalg.norm(X[bottom[i], 1:] - X[bottom[j], 1:])
        if abs(d - Rsep) < 0.4: pairs.append((bottom[i], bottom[j], d))
rng = np.random.default_rng(7)
if len(pairs) > npair: pairs = [pairs[k] for k in rng.choice(len(pairs), npair, replace=False)]
frames = []
for a1, a2, d in pairs:
    axis = X[a2, 1:] - X[a1, 1:]; Ract = np.linalg.norm(axis); e1 = axis / Ract
    frames.append((a1, a2, 0.5 * (X[a1, 1:] + X[a2, 1:]), e1, Ract))
# мелкие ромбы (локализованный наблюдаемый): D — индексы рёбер, позиция из событий рёбер
Dall = g['D']; ev_all = np.concatenate([g['early'][Dall], g['late'][Dall]], axis=1)
pos_all = X[ev_all, 1:]; span = np.linalg.norm(pos_all.max(1) - pos_all.min(1), axis=1)
D = Dall[span < RSIZE]; rp = pos_all[span < RSIZE].mean(axis=1)
deg = np.bincount(Dall.ravel(), minlength=g['E']).astype(float)   # ромбов на связь (для APE)
out = [[] for _ in range(n)]
for e, (a, b) in enumerate(zip(g['early'], g['late'])): out[a].append((b, e))
def up_line(Uu, a):
    cur = a; W = np.eye(3, dtype=complex); base = X[a, 1:]; steps = 0
    while out[cur] and steps < n:
        d, e = max(out[cur], key=lambda be: t[be[0]] - 0.3 * np.linalg.norm(X[be[0], 1:] - base))
        W = W @ Uu[e]; cur = d; steps += 1
    return np.trace(W)
def smear(Uu):   # APE-сглаживание связей кристалла (приём ymtube31): U' = SU3[(1−α)U + α·скобка/ромбов_на_связь]
    for _ in range(nsmear):
        A = np.zeros((g['E'], 3, 3), complex)
        for c in range(g['ncol']):
            tgt_c, pats = g['byc'][c]
            A[tgt_c] = YC._staples_pat(Uu, pats, len(tgt_c))
        Uu = ym_reunit(0.5 * Uu + 0.5 * A / np.maximum(deg, 1)[:, None, None])
    return Uu
ubins = np.linspace(-Rsep / 2 - 1, Rsep / 2 + 1, 9); vbins = np.linspace(0, 3, 7)
num = np.zeros((8, 6)); den = 0.0; sglob = 0.0; Pacc = []
for c in range(nconf):
    Uu = YC.heatbath(g, beta, nsweep=nsweep, seed=c)
    if nsmear > 0: Uu = smear(Uu)
    P = YC.plaquette(Uu, D); s = beta * (1 - P); sglob += s.mean(); Pacc.append(float(P.mean()))
    lines = {a: up_line(Uu, int(a)) for a in bottom}
    for a1, a2, mid, e1, Ract in frames:
        W = (lines[a1] * lines[a2].conj()).real / 9
        rel = rp - mid; u = rel @ e1; v = np.linalg.norm(rel - np.outer(u, e1), axis=1)
        Hs, _, _ = np.histogram2d(u, v, bins=[ubins, vbins], weights=s)
        Hn, _, _ = np.histogram2d(u, v, bins=[ubins, vbins])
        num += W * (Hs / np.maximum(Hn, 1)); den += W
tube = -(num / den - sglob / nconf)   # E² = −Δs (евклидов знак, как ymtube31 §29): в трубке плакет дальше от 1 → Δs<0 → E²>0
print('ymtube_crystal31 карта трубки (методика ymtube31 на кристалле): N=%d H=%.0f R=%.0f β=%.2f ⟨P⟩=%.3f конф=%d пар=%d сглаж=%d мелких ромбов=%d   %.0f с' % (
    n, H, RR, beta, np.mean(Pacc), nconf, len(frames), nsmear, len(D), time.time() - T0), flush=True)
Ract = frames[0][4]
print('ymtube_crystal31 E² поперёк оси (середина между источниками, u=0): ' + ' '.join('v=%.1f:%+.4f' % (0.5 * (vbins[k] + vbins[k + 1]), tube[4, k]) for k in range(6)), flush=True)
print('ymtube_crystal31 E² вдоль оси (у оси v<0.5): ' + ' '.join('u=%.1f:%+.4f' % (0.5 * (ubins[k] + ubins[k + 1]), tube[k, 0]) for k in range(8)), flush=True)
peak = tube[3:6, 0:2].mean(); far = tube[3:6, 4:6].mean()
print('ymtube_crystal31 итог: E² у оси (между источниками)=%+.4f вдали=%+.4f (сосредоточение %+.4f); трубка из динамики кристалла, методика ymtube31 (сглаж+усреднение источников)   %.0f с' % (
    peak, far, peak - far, time.time() - T0), flush=True)
if _os.environ.get('VOLSAVE'):
    # 3D-объём для просмотрщика (§877): профиль (u вдоль оси, v поперёк) вращаем вокруг оси (азимутальная симметрия)
    from scipy.interpolate import RegularGridInterpolator
    Ng = 40
    uc = 0.5 * (ubins[:-1] + ubins[1:]); vc = 0.5 * (vbins[:-1] + vbins[1:])
    interp = RegularGridInterpolator((uc, vc), tube, bounds_error=False, fill_value=0.0)
    axg = np.linspace(ubins[0], ubins[-1], Ng); pg = np.linspace(-vbins[-1], vbins[-1], Ng)
    U, Y, Z = np.meshgrid(axg, pg, pg, indexing='ij')
    vol3 = np.maximum(interp(np.stack([U, np.sqrt(Y ** 2 + Z ** 2)], axis=-1)), 0).astype(np.float32)
    np.savez_compressed(_os.environ['VOLSAVE'], tube=tube, vol3=vol3, Ng=Ng, ubins=ubins, vbins=vbins, Ract=Ract, beta=beta, nconf=nconf)
    print('   карта сохранена: %s' % _os.environ['VOLSAVE'], flush=True)