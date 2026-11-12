"""СЕЙЧАС п. 1: калибровочный тест на каноническом мире атома (rules31, марш O(N·прошлое), без матриц N×N): лёгкий электрон m = 1/τ², α = 0.6,
мир R (цилиндр), поле ядра — счёт по связям, пинок по начальному срезу, прибор — канонический (гармоническая инверсия по слоям).
U → U + δU обязано дать E → E + δU. Сравнение: цилиндр (прошлое обрезано) против «конуса прошлого» (причинно-выпуклая область чтения)."""
import sys, os, math, time, numpy as np
sys.path.insert(0, '/home/claude/goldlab')
from goldlab import atom31f as Af, rules31 as Ru, worlds as Wd
TAU = (1 + 5 ** 0.5) / 2; M = 1 / TAU ** 2; Af.AL = 0.6; Af.A = 0.5
rho = float(os.environ.get('RHO', '1')); R = float(os.environ.get('RC', '7.5')); H = float(os.environ.get('HW', '20')); shape = os.environ.get('SHAPE', 'obs')
DUS = [float(v) for v in os.environ.get('DUS', '-0.04,-0.02,0.01').split(',')]; T0 = time.time()
if shape == 'obs':
    # канон density31: под-мир большого мира, ядро существует задолго до пинка (поле по связям уже установилось), срез — по часам ядра
    W, obs = Ru.observed_world(M, 0.6, R, rho=rho, H=H, Hbig=max(56.0, H + 40)); X = W.X; U = W.U_order
elif shape == 'cyl':
    X = Af.make_world(rho, H, R); X = X[np.argsort(X[:, 0], kind='stable')]; W = Ru.World(X, rho, M, H, R).order_setup(0.6); U = W.U_order
else:
    Rmax = float(os.environ.get('RMAX', '14')); Xb = Wd.gold31(rho, 'cylinder', H=H, Rc=Rmax, Rs=50.0).X; rr = np.linalg.norm(Xb[:, 1:], axis=1)
    X = np.ascontiguousarray(Xb[rr <= R + (H - Xb[:, 0])]); X = X[np.argsort(X[:, 0], kind='stable')]; W = Ru.World(X, rho, M, H, R).order_setup(0.6); U = W.U_order
print('мир %s ρ=%g R=%g H=%g: %d событий   %.0f с' % (shape, rho, R, H, len(X), time.time() - T0), flush=True)
lev = lambda phi: Af.level_hinv(W.at, phi) if np.all(np.isfinite(phi)) else np.nan
def fixed(Uv, E0):
    return Af._fixed_point(lambda E: lev(W.run(-(2 * E * Uv - Uv * Uv), f=W.f_order)), E0, tol=2e-5, it=10)
t1 = time.time(); E0 = fixed(U, 0.85 * M); print('E0 = %.5f (непр. 0.3079)   %.0f с' % (E0, time.time() - T0), flush=True)
res = []
for dU in DUS:
    Ed = fixed(U + dU, E0 + dU); res.append((dU, Ed - E0))
    print('  δU = %+.3f: сдвиг %+.5f, dE/dδU = %.4f   %.0f с' % (dU, Ed - E0, (Ed - E0) / dU, time.time() - T0), flush=True)
k = np.polyfit([a for a, b in res], [b for a, b in res], 1)[0]
print('ИТОГ (%s, ρ=%g, R=%g): dE/dδU = %.4f' % (shape, rho, R, k), flush=True)
# предсказание без свободных параметров: если вставка «весит» заряд как k, то поле U/k даёт физический уровень (заряд = отклик на постоянный сдвиг)
Ec = fixed(U / k, E0); print('уровень с полем U/k (заряд по калибровочному отклику): %.5f; без поправки %.5f; непр. 0.3079' % (Ec, E0), flush=True)
