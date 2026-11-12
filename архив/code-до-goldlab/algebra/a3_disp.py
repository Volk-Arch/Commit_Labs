"""Трек 1+1, А3: движется ли дефект сам — инерция массы-дефекта. Частица с массой из глубины окна (остановки только на глубоких событиях, k = 2) и частица
с той же массой на всех событиях: частота ω(p) волны с импульсом p (проекция поля слоя на e^{ipx}, одномодовая подгонка) против √(p² + m²).
Если ω(p)² − p² = const = m² — у дефекта релятивистская инерция: масса одна и та же в любой системе отсчёта (под-кристалл глубоких событий тоже «лоренцев»)."""
import sys, os, math, numpy as np
sys.path.insert(0, '/home/claude/goldlab')
from goldlab import worlds as Wd
from goldlab.core import numbers, ST, SI, TAU, r_for_density
from scipy.linalg import solve_triangular
rho = float(os.environ.get('RHO', '4')); L = float(os.environ.get('LL', '20')); kap = 0.25; kE = int(os.environ.get('KE', '2'))
w = Wd.gold11(rho, L); X = w.X; o = np.argsort(X[:, 0], kind='stable'); X = X[o]; t, x = X[:, 0], X[:, 1]; n = len(X)
r = r_for_density(rho, 2); c, cp = numbers(-L / ST, L / ST, -r / SI, r / SI); d, dp = numbers(-L, L, -r, r)
tw = {round(a, 9): (b * SI) ** 2 for a, b in zip(c * ST, cp)}; xw = {round(a, 9): b ** 2 for a, b in zip(d, dp)}
Wsh = np.array([tw[round(a, 9)] + xw[round(b, 9)] for a, b in zip(t, x)]); deep = Wsh <= (r * TAU ** (-kE)) ** 2
mg = math.sqrt(kap * rho * deep.mean())
dt_ = t[None, :] - t[:, None]; dx_ = x[None, :] - x[:, None]; Phi = 0.5 * ((dt_ > 1e-12) & (dt_ ** 2 - dx_ ** 2 > 1e-12)); del dt_, dx_
Kg = solve_triangular(np.eye(n) + kap * deep[None, :] * Phi, Phi, lower=False, unit_diagonal=True)
Ku = solve_triangular(np.eye(n) + (mg * mg / rho) * Phi, Phi, lower=False, unit_diagonal=True)
lv, inv = np.unique(np.round(t, 9), return_inverse=True); ts = -L + 6; src = np.abs(t - ts) < 0.45
def omega(K, p):
    f = np.where(src, np.exp(-(x / float(os.environ.get("SW", "6"))) ** 2 + 1j * p * x), 0); phi = K.T @ f; tt, ss = [], []
    for j in range(len(lv)):
        if not (ts + 3 < lv[j] < L - 4): continue
        Z = (inv == j) & (np.abs(x) < L - abs(lv[j]) - 1)
        if Z.sum() < 3: continue
        tt.append(lv[j]); ss.append((phi[Z] * np.exp(-1j * p * x[Z]) * np.exp(-(x[Z] / float(os.environ.get("RW", "8"))) ** 2)).sum())
    tt, ss = np.array(tt), np.array(ss); best = None; w0 = math.sqrt(p * p + mg * mg)
    for Om in np.linspace(0.5 * w0, 1.6 * w0, 2001):
        A_ = np.c_[np.exp(-1j * Om * tt), np.exp(1j * Om * tt), np.ones_like(tt), tt]; cf = np.linalg.lstsq(A_, ss, rcond=None)[0]; rr = np.linalg.norm(A_ @ cf - ss) / np.linalg.norm(ss)
        if best is None or rr < best[0]: best = (rr, Om)
    return best[1], best[0]
print('ρ=%g L=%g: глубоких событий (k = %d) %.3f, масса дефекта √(κρ·доля) = %.4f' % (rho, L, kE, deep.mean(), mg), flush=True)
rows = []
for p in [float(v) for v in os.environ.get('PS', '0,0.2,0.4,0.6,0.8').split(',')]:
    og, rg = omega(Kg, p); ou, ru = omega(Ku, p); rows.append((p, og, ou))
    print('p = %.2f: дефект ω = %.4f (невязка %.2f), ω² − p² = %.4f;  равномерная масса ω = %.4f, ω² − p² = %.4f;  √(p² + m²) = %.4f' % (p, og, rg, og * og - p * p, ou, ou * ou - p * p, math.sqrt(p * p + mg * mg)), flush=True)
R = np.array(rows); print('разброс ω² − p² по p: дефект %.4f (среднее %.4f), равномерная %.4f (среднее %.4f)' % ((R[:, 1] ** 2 - R[:, 0] ** 2).std(), (R[:, 1] ** 2 - R[:, 0] ** 2).mean(), (R[:, 2] ** 2 - R[:, 0] ** 2).std(), (R[:, 2] ** 2 - R[:, 0] ** 2).mean()))
# сверка полей: дефект против равномерной массы для движущихся пакетов (верность на поздних слоях)
print('сверка полей «дефект ↔ равномерная масса» (верность на слоях t > 0):')
for p in [float(v) for v in os.environ.get('PS', '0,0.2,0.4,0.6,0.8').split(',')]:
    f = np.where(src, np.exp(-(x / float(os.environ.get("SW", "6"))) ** 2 + 1j * p * x), 0); a = Kg.T @ f; b = Ku.T @ f; fids = []
    for j in range(len(lv)):
        if not (0 < lv[j] < L - 4): continue
        Z = (inv == j) & (np.abs(x) < L - abs(lv[j]) - 1)
        if Z.sum() < 3: continue
        fids.append(abs(np.vdot(a[Z], b[Z])) ** 2 / (np.vdot(a[Z], a[Z]).real * np.vdot(b[Z], b[Z]).real))
    print('   p = %.2f: верность средняя %.3f, мин %.3f' % (p, np.mean(fids), np.min(fids)), flush=True)
