"""§466: равенство инертной и тяжёлой массы счётом (план I.6). Срез 1+1 — мир из 50 строк (world/mir.py), оператор порядка на цепочке (world.threads).
Масса — поворот на глубоких событиях (глубина ≥ k: три массы лестницы ×τ). Тяготение — срез, на котором часы событий идут по-разному: в месте x всё,
что там происходит (и шаг, и поворот), идёт с темпом N(x) — это H = √N·H₀·√N. Электрическое поле для сравнения — фаза за заряд: H₀ + E·x.
Пакеты стоят; ускорение a из ⟨x⟩(t) = x₀ + ½·a·t². Тяжёлая = инертная ⟺ при тяготении a одно для всех масс; при электрическом a ∝ 1/m."""
import os, sys, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from goldlab.world import mir
from goldlab.world.threads import order_op
P_, Q_ = (int(v) for v in os.environ.get("PQ", "89,55").split(",")); x, s, r, L = mir.chain(P_, Q_); n = len(x); k = mir.depth(s, r); j = np.arange(n); x0 = n / 2; TH = float(os.environ.get("TH", 0.2)); A = 2e-3; T = np.arange(0, float(os.environ.get("TT", 60)) + 1, 4.0); W = float(os.environ.get("WP", 15))
def accel(H, psi0, m):
    e, W = np.linalg.eigh(H); c = W.conj().T @ psi0; X = np.kron(x - x0, np.ones(2)); xs = []
    for t in T: p = W @ (np.exp(-1j * e * t) * c); xs.append(np.real(np.vdot(p, X * p)))
    return 2 * np.polyfit(T, np.array(xs), 2)[0]
print('ускорение покоящегося пакета (тяготение: N = 1 + %.0e·(x − x₀); электрическое: E = %.0e на единичный заряд)' % (A, A))
for kk in (1, 2, 3):
    H0 = order_op(x[:, None], [0], np.where(k >= kk, TH, 0.0)).toarray(); e0, W0 = np.linalg.eigh(H0); m = np.abs(e0).min()
    g = np.exp(-(j - x0) ** 2 / (2 * W ** 2)); P = W0[:, e0 > 0]; psi0 = P @ (P.conj().T @ np.kron(g, [1, 1])); psi0 /= np.linalg.norm(psi0)
    grav = lambda a: (lambda S: S[:, None] * H0 * S[None, :])(np.kron(np.sqrt(1 + a * (x - x0)), np.ones(2)))
    elec = lambda a: H0 + np.diag(np.kron(a * (x - x0), np.ones(2)))
    ag = (accel(grav(A), psi0, m) - accel(grav(-A), psi0, m)) / 2; ae = (accel(elec(A), psi0, m) - accel(elec(-A), psi0, m)) / 2   # чётная по полю часть (дрейф на кристалле) вычтена
    E = np.real(np.vdot(psi0, H0 @ psi0))
    print('  масса глубины ≥ %d: щель m = %.4f, энергия пакета %.4f; тяготение a = %+.3e (a/A = %.3f); электрическое a = %+.3e (a·E/A = %.3f)' % (kk, m, E, ag, ag / -A, ae, ae * E / -A), flush=True)
