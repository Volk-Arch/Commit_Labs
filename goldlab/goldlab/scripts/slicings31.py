"""B2 ДВЕ НАРЕЗКИ (§602): layers() (t=const) против уровней высоты (самая длинная цепь от события-начала, ≈τ=const).
Сверить ОДНУ физику на обеих: собственное время интервала (start,x) тремя чтениями —
  координатное τ=√(dt²−dr²); счётное τ̂=(24(N+a)/(πρ))^¼ (stream.tau_hat); высотное h(x)·зерно (цепь от старта).
Высота h(x) — ДП от старта: h[x]=1+max(h[y], y≺x). Если нарезки дают одну физику — h∝τ и τ̂≈τ (отношения постоянны).
Не заменяет layers() (§602). Запуск: python slicings31.py [H=8]."""
import os, sys, math, time
import numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.world.stream import diamond, count_many, tau_hat
T0 = time.time(); H = float(os.environ.get('H', '8')); dim = 4
X, rho = diamond(H, dim=dim, rho=1.0); n = len(X); t = X[:, 0]; r = np.linalg.norm(X[:, 1:], axis=1)
s = int(np.argmin(t)); xs = X[s]                                   # событие-начало (самое раннее)
# высота h(x) = длина самой длинной цепи от старта до x (ДП по времени, O(n²))
h = np.zeros(n, int); h[s] = 1
for j in range(n):
    if j == s: continue
    d = X[j] - X[:j]; ok = (d[:, 0] > 0) & (d[:, 0] ** 2 > (d[:, 1:] ** 2).sum(1)) & (h[:j] > 0)
    if ok.any(): h[j] = 1 + h[:j][ok].max()
# счёт интервала N(start,x) и счётное собственное время
N = count_many(X, X[s:s + 1], X)[0]; tc = tau_hat(np.maximum(N, 0), rho, dim=dim, a=0.5)
dt = t - xs[0]; dr = np.linalg.norm(X[:, 1:] - xs[1:], axis=1); timelike = (dt > 0) & (dt ** 2 > dr ** 2)
tau = np.zeros(n); tau[timelike] = np.sqrt(dt[timelike] ** 2 - dr[timelike] ** 2)
deep = timelike & (tau > 0.4 * H) & (h > 2)                          # глубокие пары (зерно мало)
print('B2 две нарезки: ромб H=%g dim=%d, N=%d, ρ=%.4f, старт t=%.3f; глубоких пар %d   %.0f с'
      % (H, dim, n, rho, xs[0], deep.sum(), time.time() - T0), flush=True)
print('  счётное τ̂ / координатное τ: среднее %.4f, разброс %.4f (должно ≈1)' % ((tc[deep] / tau[deep]).mean(), (tc[deep] / tau[deep]).std()), flush=True)
print('  высота h / координатное τ: среднее %.4f, разброс %.4f (постоянно = высота ∝ τ, нарезка τ=const)' % ((h[deep] / tau[deep]).mean(), (h[deep] / tau[deep]).std()), flush=True)
print('  высота h / счётное τ̂: среднее %.4f, разброс %.4f (постоянно = нарезки согласованы)' % ((h[deep] / tc[deep]).mean(), (h[deep] / tc[deep]).std()), flush=True)
print('  layers() слоёв t=const: %d; уровней высоты h: %d (разные нарезки, одна физика)' % (len(np.unique(np.round(t, 9))), len(np.unique(h[deep]))), flush=True)
print('две нарезки: готово', flush=True)
