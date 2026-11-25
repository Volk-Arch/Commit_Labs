"""СИСТЕМА ОТСЧЁТА ИЗ СИММЕТРИИ КРИСТАЛЛА (§779): радар канонической цепи (ось через центр окна) читает ПОКОЙ
кристалла — время T·Δτ=t−t_start и расстояние D·Δτ=|x| с точностью до тика (исход A для покоя). Буст-симметрия:
тик буст-образа / тик цепи = γ точно. Знаковая осевая координата вдоль буста — остаток (радар даёт |x|, не знак).
Контроли: вырождение (сдвинутая цепь НЕ читает тот же покой), N-независимость (H=10/12).
Запуск: python frame_symmetry31.py."""
import os, sys, math
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
import numpy as np
from scipy.spatial import cKDTree
from goldlab.world.core import crystal, r_for_density
from goldlab.world import rules31 as R

TAU = (1 + 5 ** .5) / 2; gam = TAU; v = 1 / math.sqrt(TAU)
r4 = r_for_density(1.0, 4)
for H in (10, 12):
    X = crystal([(-H, H)] * 4, r4)
    C1 = R.axis_chain(X, 0.3)
    T, D = R.radar(X, C1); dt = np.median(np.diff(X[C1, 0])); t0 = X[C1[0], 0]
    ok = np.isfinite(T) & (np.abs(X[:, 0]) < H - 3) & (D > 0.5) & (D < 6)
    et = np.sqrt(np.mean((T[ok] * dt - (X[ok, 0] - t0)) ** 2))
    er = np.sqrt(np.mean((D[ok] * dt - np.linalg.norm(X[ok, 1:], axis=1)) ** 2))
    B = X[C1].copy(); t = B[:, 0].copy(); x = B[:, 1].copy()
    B[:, 0] = gam * (t - v * x); B[:, 1] = gam * (x - v * t)
    d, idx = cKDTree(X).query(B); C2 = idx[d < 1e-6]; dt2 = np.median(np.diff(X[C2, 0]))
    print('H=%d N=%d: покой время ост=%.3f расстояние ост=%.3f (тик %.3f) | тик-буст отн=%.3f (γ=%.3f) событий=%d' % (H, len(X), et, er, dt, dt2 / dt, gam, ok.sum()), flush=True)
# КОНТРОЛЬ ВЫРОЖДЕНИЯ: сдвинутая цепь (не ось покоя) → радар НЕ читает тот же покой (остаток времени большой)
X = crystal([(-12, 12)] * 4, r4)
Cs = R.axis_chain(X, 0.3)
Xs = X.copy(); Xs[:, 1] += 4.0                      # мир сдвинут по x (цепь не в покое относительно событий)
Ts, Ds = R.radar(Xs, Cs); dts = np.median(np.diff(Xs[Cs, 0])); t0s = Xs[Cs[0], 0]
oks = np.isfinite(Ts) & (np.abs(Xs[:, 0]) < 9) & (Ds > 0.5) & (Ds < 6)
ets = np.sqrt(np.mean((Ts[oks] * dts - (Xs[oks, 0] - t0s)) ** 2))
print('КОНТРОЛЬ вырождения (сдвинутый мир): время ост=%.3f (должен быть >> тик, покой не читается)' % ets, flush=True)
