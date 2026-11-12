"""§467: равенство инертной и тяжёлой массы счётом (план I.6). Срез 1+1 из ядра (world/mir.py), оператор порядка.
Масса — β·θ на событиях глубины ≥ k (частота поворотов). Тяготение — срез, на котором всё, что происходит в месте x, идёт с темпом N(x):
и перескок по нити, и поворот (оба — события) — это H = √N·H₀·√N. Электрическое поле для сравнения — фаза за заряд, H₀ + E·x (на массу не смотрит).
Пакет стоит; ускорение — из ⟨x⟩(t), нечётная по полю часть (дрейф на кристалле вычтен). Тяжёлая = инертная ⟺ a/A одно для всех масс при тяготении."""
import os, sys, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from goldlab.world import mir
L = float(os.environ.get('LL', 600)); x, s, r = mir.chain(L); n = len(x); k = mir.depth(s, r); x0 = x.mean(); A = float(os.environ.get('AG', 1e-3)); AE = float(os.environ.get('AE', 1e-4))   # электрическое слабее: лёгкий пакет не должен разогнаться до скорости света за время опыта
T = np.arange(0, 101, 5.0); WP = float(os.environ.get('WP', 40)); X = np.kron(x - x0, [1, 1])
def accel(H, psi0):
    e, W = np.linalg.eigh(H); c = W.conj().T @ psi0; xs = [np.real(np.vdot(p, X * p)) for p in (W @ (np.exp(-1j * e * t) * c) for t in T)]
    return 2 * np.polyfit(T, xs, 2)[0]
print('ускорение покоящегося пакета: тяготение N = 1 + A·(x − x₀), электрическое E = %.0e на единичный заряд; A = %.0e, цепочка %d событий' % (AE, A, n))
CASES = [tuple(float(v) for v in c.split(':')) for c in os.environ.get('CASES', '0:0.2,1:0.1,1:0.2,1:0.4,1:0.8,2:0.4,2:0.8').split(',')]
for kmin, th in CASES:
    H0 = mir.operator(x, np.where(k >= kmin, th, 0.0)); e0, W0 = np.linalg.eigh(H0); m = np.abs(e0).min(); P = W0[:, e0 > 0]
    psi0 = P @ (P.conj().T @ np.kron(np.exp(-(x - x0) ** 2 / (2 * WP ** 2)), [1, 0])); psi0 /= np.linalg.norm(psi0); E = np.real(np.vdot(psi0, H0 @ psi0))
    grav = lambda a: (lambda S: S[:, None] * H0 * S[None, :])(np.kron(np.sqrt(1 + a * (x - x0)), [1, 1])); elec = lambda a: H0 + np.diag(a * X)
    ag = (accel(grav(A), psi0) - accel(grav(-A), psi0)) / 2; ae = (accel(elec(AE), psi0) - accel(elec(-AE), psi0)) / 2
    print('  %s θ = %.1f: щель m = %.4f, энергия %.4f | тяготение a/A = %.3f | электрическое a·m/A = %.3f (инертная масса / щель = %.3f)'
          % ('везде      ' if kmin == 0 else 'глубина ≥ %d' % kmin, th, m, E, -ag / A, -ae * m / AE, 1 / (-ae * m / AE)), flush=True)
