"""МАССА КАК ДЕФЕКТ — опыт в 1+1 (идея пользователя, 19 окт.).
Правило 1+1: свет — ½ за каждую сравнимую пару; масса — «остановки» (Джонстон): G = ½ζ + ½ζ·b·½ζ + …, обычно b = −m²/ρ на КАЖДОМ событии.
Вопрос: можно ли не задавать массу числом, а получить её из геометрии? Остановки разрешены только на «редких» событиях — тех, чья тень лежит
во внутреннем круге радиуса r·τ^{−k} (это снова золотой кристалл, плотность ρ_k = ρ·τ^{−2k}), а вес остановки — одно безразмерное число κ (в 1+1 m² и ρ
одной размерности). Предсказание без подгонки: m_k² = κ·ρ_k ⇒ массы лестницей ×τ (самоподобие окна), а на одну остановку приходится 1/κ ячеек Комптона.
Проверяем: (1) частота покоя свободной моды против √(κρ_k); (2) закон дисперсии ω² = p² + m² (лоренц-инвариантность); (3) тот же κ — все k."""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import sys, os, math, time, numpy as np
sys.path.insert(0, _ROOT); sys.path.insert(0, _HERE)
from goldlab.core import numbers, ST, SI, TAU, r_for_density
from scipy.linalg import solve_triangular
from slices import fit_modes
rho = float(os.environ.get('RHO', '4')); T = float(os.environ.get('TT', '40')); Xh = float(os.environ.get('XH', '20')); kap = float(os.environ.get('KAP', '0.25')); T0 = time.time()
def crystal_sh(box, r):
    (tl, th), (xl, xh) = box
    c, cp = numbers(tl / ST, th / ST, -r / SI, r / SI); ct, wt = c * ST, (cp * SI) ** 2
    d, dp = numbers(xl, xh, -r, r); wx = dp ** 2
    i, j = np.nonzero(wt[:, None] + wx[None, :] <= r * r); P = np.c_[ct[i], d[j]]; W = wt[i] + wx[j]
    o = np.argsort(P[:, 0], kind='stable'); return P[o], W[o]
r = r_for_density(rho, 2); X, Wsh = crystal_sh([(0.0, T), (-Xh, Xh)], r); n = len(X); t = X[:, 0]; x = X[:, 1]
K = np.zeros((n, n))
for i0 in range(0, n, 1000):
    dt = t[i0:i0 + 1000, None] - t[None, :]; dx = x[i0:i0 + 1000, None] - x[None, :]; K[i0:i0 + 1000] = 0.5 * ((dt > 1e-12) & (dt * dt - dx * dx > 1e-12))
del dt, dx
print('мир 1+1: ρ=%g, T=%g, |x|≤%g, событий %d (плотность %.3f)   %.0f с' % (rho, T, Xh, n, n / (T * 2 * Xh), time.time() - T0), flush=True)
ts, inv = np.unique(np.round(t, 6), return_inverse=True)
def response(stop, b, p=0.0):
    """источник — ранние события (t < 1.5) с широкой огибающей и импульсом p; отклик G·f; сигнал — среднее по |x| < Xh/3 на каждом срезе."""
    f = np.where(t < 1.5, np.exp(-(x / (0.45 * Xh)) ** 2) * np.exp(1j * p * x), 0)
    A = np.eye(n) - K * np.where(stop, b, 0.0)[None, :]; phi = solve_triangular(A, K @ f, lower=True, unit_diagonal=True, check_finite=False)
    m_ = (np.abs(x) < Xh / 3) & (t > 4)
    chans = np.digitize(x, np.linspace(-Xh / 3, Xh / 3, 5)) - 1; out = []
    for c in range(4):
        mm = m_ & (chans == c); s = np.bincount(inv[mm], (phi[mm] * np.exp(-1j * p * x[mm])).real, len(ts)) + 1j * np.bincount(inv[mm], (phi[mm] * np.exp(-1j * p * x[mm])).imag, len(ts))
        cnt = np.bincount(inv[mm], minlength=len(ts)); out.append((s, cnt))
    good = np.all([c_ > 0 for s_, c_ in out], axis=0); Y = np.array([s_[good] / c_[good] for s_, c_ in out]); return ts[good], Y
def mass_of(stop, b, p=0.0, guess=1.0):
    tt, Y = response(stop, b, p); om, ga, amp, rel = fit_modes(tt, Y, [guess, -guess, 0.0], bound_g=0.3)
    i = int(np.argmax(np.where(np.abs(om) > 0.05, amp, 0))); return abs(om[i]), ga[i], rel
print('эталон — остановки на всех событиях (обычный Джонстон), b = −m²/ρ:', flush=True)
for m in (1.0, 0.618):
    w, g, rel = mass_of(np.ones(n, bool), -m * m / rho, 0.0, m); print('   m = %.3f: частота покоя %.4f (затухание %.3f, невязка %.2f)' % (m, w, g, rel), flush=True)
print('масса из геометрии: остановки только на событиях с тенью в круге r·τ^{−k}, вес κ = %.3f на остановку:' % kap, flush=True)
res = []
for k in range(int(os.environ.get('KMIN','0')), int(os.environ.get('KMAX','4'))):
    stop = Wsh <= (r * TAU ** (-k)) ** 2; rk = stop.sum() / (T * 2 * Xh); mpred = math.sqrt(kap * rk)
    w, g, rel = mass_of(stop, -kap, 0.0, mpred); res.append((k, rk, mpred, w))
    print('   k = %d: доля событий-остановок %.4f (τ^{−2k} = %.4f), ρ_k = %.3f; предсказание √(κρ_k) = %.4f; частота покоя %.4f (затух. %.3f, невязка %.2f); на остановку — %.2f ячеек Комптона   %.0f с' % (
        k, stop.mean(), TAU ** (-2 * k), rk, mpred, w, g, rel, rk / max(w, 1e-9) ** 2, time.time() - T0), flush=True)
print('отношения соседних масс (обязано быть τ = %.4f): %s' % (TAU, ' '.join('%.3f' % (res[i][3] / res[i + 1][3]) for i in range(len(res) - 1))), flush=True)
kd=int(os.environ.get('KD','1')); print('закон дисперсии для k = %d (ω² − p² обязано быть m²):'%kd, flush=True)
stop = Wsh <= (r * TAU ** (-kd)) ** 2; m_d=[z for z in res if z[0]==kd][0][3]
for p in (0.0, 0.3, 0.6):
    w, g, rel = mass_of(stop, -kap, p, math.sqrt(m_d ** 2 + p * p)); print('   p = %.1f: ω = %.4f, √(ω² − p²) = %.4f' % (p, w, math.sqrt(max(w * w - p * p, 0))), flush=True)
