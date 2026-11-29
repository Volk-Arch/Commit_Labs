"""КАРТА ТРУБКИ E² ИЗ ДИНАМИКИ КРИСТАЛЛА (§874, трубка YM): плотность действия глюонного поля между статическими
цветовыми источниками на причинном графе кристалла — не внешний Вильсон на ровной решётке (ymtube31), а динамика ymcrystal.
Метод ymtube31 (§29) перенесён на кристалл: E²(r) ∝ ⟨W·s(r)⟩ − ⟨W⟩⟨s(r)⟩, W — коррелятор двух времениподобных линий Вильсона
(источники кварк/антикварк), s(r)=β(1−⅓ReTr U_□) — плотность действия причинного ромба. Ромбы биннятся по положению
относительно оси источников (вдоль оси / поперёк) → карта трубки. Конфайнящий режим β≈0.2 (цилиндр, заселённые источники).
Запуск: python ymtube_crystal31.py [HH RR BETA NCONF NSWEEP RSEP]."""
import os as _os, sys as _sys, time
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import numpy as np
from goldlab.world import rules31 as R31
from goldlab.physics import ymcrystal as YC

T0 = time.time()
H = float(_os.environ.get('HH', '6')); RR = float(_os.environ.get('RR', '3')); beta = float(_os.environ.get('BETA', '0.2'))
nconf = int(_os.environ.get('NCONF', '3')); nsweep = int(_os.environ.get('NSWEEP', '12')); Rsep = float(_os.environ.get('RSEP', '2.0'))
run = R31.Run(rho=1.0, H=H, R=RR, shape='cylinder', m=1.0, sort='u', al=0.8, field=False)
ew = R31.launch(run); X = ew.X; n = ew.n
g = YC.crystal_graph(X, 1.0)
t = X[:, 0]; tmin = t.min(); bottom = np.flatnonzero(t < tmin + 1.0)
# фиксированная пара источников на разносе ~Rsep вдоль x, у дна
cx = X[bottom, 1]; pairs = []
for i in range(len(bottom)):
    for j in range(i + 1, len(bottom)):
        d = np.linalg.norm(X[bottom[i], 1:] - X[bottom[j], 1:])
        if abs(d - Rsep) < 0.4: pairs.append((abs(d - Rsep), bottom[i], bottom[j]))
pairs.sort(); _, a1, a2 = pairs[0]
axis = X[a2, 1:] - X[a1, 1:]; Ract = np.linalg.norm(axis); e1 = axis / Ract; mid = 0.5 * (X[a1, 1:] + X[a2, 1:])
out = [[] for _ in range(n)]
for e, (a, b) in enumerate(zip(g['early'], g['late'])): out[a].append((b, e))
def up_line(a):
    cur = a; W = np.eye(3, dtype=complex); base = X[a, 1:]; steps = 0
    while out[cur] and steps < n:
        d, e = max(out[cur], key=lambda be: t[be[0]] - 0.3 * np.linalg.norm(X[be[0], 1:] - base))
        W = W @ Uu[e]; cur = d; steps += 1
    return np.trace(W)
# положение ромбов: D — индексы РЁБЕР (ромб=4 связи); центр = среднее событий его рёбер (early+late)
D = g['D']; ev = np.concatenate([g['early'][D], g['late'][D]], axis=1); rp = X[ev, 1:].mean(axis=1)
rel = rp - mid; u = rel @ e1
perp = rel - np.outer(u, e1); v = np.linalg.norm(perp, axis=1)
sumW = 0.0; sumWs = np.zeros(len(D)); sums = np.zeros(len(D)); Pacc = []
for c in range(nconf):
    Uu = YC.heatbath(g, beta, nsweep=nsweep, seed=c)
    P = YC.plaquette(Uu, D); s = beta * (1 - P)
    W = (up_line(int(a1)) * up_line(int(a2)).conj()).real / 9
    sumW += W; sumWs += W * s; sums += s; Pacc.append(float(P.mean()))
Wm = sumW / nconf; tube = sumWs / nconf - Wm * (sums / nconf)
print('ymtube_crystal31 карта трубки на кристалле: N=%d цилиндр H=%.0f R=%.0f β=%.2f ⟨P⟩=%.3f конф=%d; источники R=%.2f (вдоль x), ромбов=%d   %.0f с' % (
    n, H, RR, beta, np.mean(Pacc), nconf, Ract, len(D), time.time() - T0), flush=True)
# профиль поперёк оси (трубка должна быть сосредоточена у оси v=0 между источниками) и вдоль оси
sel_mid = (u > -Ract / 2) & (u < Ract / 2)
print('ymtube_crystal31 поперечный профиль E² (середина между источниками): ' + ' '.join('v=%.1f:%+.4f(n=%d)' % (vb, tube[sel_mid & (v >= vb) & (v < vb + 0.7)].mean() if (sel_mid & (v >= vb) & (v < vb + 0.7)).sum() else 0, (sel_mid & (v >= vb) & (v < vb + 0.7)).sum()) for vb in [0, 0.7, 1.4, 2.1]), flush=True)
print('ymtube_crystal31 продольный профиль E² (у оси v<0.7): ' + ' '.join('u=%.1f:%+.4f(n=%d)' % (ub, tube[(v < 0.7) & (u >= ub) & (u < ub + 0.7)].mean() if ((v < 0.7) & (u >= ub) & (u < ub + 0.7)).sum() else 0, ((v < 0.7) & (u >= ub) & (u < ub + 0.7)).sum()) for ub in [-Ract / 2, -Ract / 4, 0, Ract / 4]), flush=True)
peak = tube[sel_mid & (v < 0.7)].mean() if (sel_mid & (v < 0.7)).sum() else 0; far = tube[sel_mid & (v > 1.5)].mean() if (sel_mid & (v > 1.5)).sum() else 0
print('ymtube_crystal31 итог: E² у оси (v<0.7, между источниками)=%+.4f вдали (v>1.5)=%+.4f (отношение %.2f); трубка из динамики кристалла (корреляция W·s ромбов), не внешний Вильсон   %.0f с' % (
    peak, far, peak / far if abs(far) > 1e-9 else 0, time.time() - T0), flush=True)
if _os.environ.get('VOLSAVE'):
    np.savez_compressed(_os.environ['VOLSAVE'], u=u, v=v, tube=tube, Ract=Ract, Wm=Wm, beta=beta, nconf=nconf)
    print('   карта сохранена: %s' % _os.environ['VOLSAVE'], flush=True)