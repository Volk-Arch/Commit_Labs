"""СЦЕНЫ ЛАБОРАТОРИИ на одном движке (world/lab.py, журнал track31-doc §514): мир — из файла (мир11), частицы — вставлены по сорту (world/particle.py),
масса — поворот β·θ на глубоких событиях (θ — из отношения масс кристалла), поле — счёт (world/law.py), тяготение — темп событий от вставленной массы.
Две частицы — одна амплитуда на парах мест. Античастица — частица с перевёрнутыми битами (заряд обратный), живёт по тому же оператору — моря нет.
Сорта по умолчанию — «одинаковые»: μ с щелью сетки 0.1233 (= щель при θ = 0.2 в прежней записи)."""
import numpy as np
from goldlab.world.lab import Lab11, spectrum, peaks
from goldlab.world.particle import Particle
from goldlab.instruments.masses import use_in_world as _masses
_masses()
from goldlab.physics.reference import pair_on_string as reference

GAP0 = 0.12328328157644715          # щель цепочки при θ = 0.2 (§464) — масштаб сетки сцен с одним сортом
_LAB = {}
def lab(L=200.0):
    if L not in _LAB: _LAB[L] = Lab11(L)
    return _LAB[L]

def world(theta=0.2, kmin=1, L=200.0):
    """прежний вызов: (места, уровни, состояния, щель) при угле θ."""
    e, W, m = lab(L).bands(theta); return lab(L).x, e, W, m

def insert(sorts, anti2=False, x=(0.0, 0.0), k=(0.0, 0.0), w=6.0):
    """вставить две частицы: sorts = (сорт₁, сорт₂) или None (одинаковые, щель GAP0); anti2 — вторая — античастица."""
    s1, s2 = ('μ', 'μ') if sorts is None else sorts; top = GAP0 if sorts is None else 0.3
    P = [Particle(s1, x[0], k[0], width=w), Particle(s2, x[1], k[1], anti=anti2, width=w)]; return lab().insert(P, top)

def species(names, top=0.3):
    """{сорт: (щель, θ)} для сцены — щели с отношениями масс кристалла."""
    a = lab().insert([Particle(s) for s in names], top); return {s: (q['m'], q['theta']) for s, q in zip(names, a)}

def collide(g=0.02, k0=0.3, gap=60, steps=100, like=True, theta=None, sorts=None):
    """столкновение: навстречу; одноимённые — две частицы одного знака (одинаковые фермионы — антисимметрия), разноимённые — частица и античастица."""
    L = lab(); c = L.x.mean(); a, b = insert(sorts, anti2=not like, x=(c - gap / 2, c + gap / 2), k=(+k0, -k0))
    V = L.field(a, b, g); _, d = L.run(L.pair(a, b), a, b, V, steps + 1, probe=L.separation)
    return np.arange(steps + 1), np.array(d)

def bound(g=0.01, steps=4096, r0=0.0, w=3.0, theta=None, sorts=None):
    """связанная пара: частица и античастица близко, без общего движения; спектр ⟨ψ₀|ψ(t)⟩ — уровни пары. Возвращает (ω, спектр, m₁, m₂)."""
    L = lab(); x = L.x; a, b = insert(sorts, anti2=True); V = L.field(a, b, g)
    P = a['W'][:, a['e'] > 0] @ a['W'][:, a['e'] > 0].conj().T; P2 = b['W'][:, b['e'] > 0] @ b['W'][:, b['e'] > 0].conj().T
    M = np.kron(np.exp(-(x[None, :] - x[:, None] - r0) ** 2 / (2 * w * w)) * np.exp(-((x[:, None] + x[None, :]) / 2 - x.mean()) ** 2 / (2 * 40.0 ** 2)), [[1, 0], [0, 0]])
    psi0 = P @ M @ P2.T; psi0 /= np.linalg.norm(psi0); _, C = L.run(psi0, a, b, V, steps, probe=lambda p: np.vdot(psi0, p))
    om, S = spectrum(C); return om, S, a['m'], b['m']

def breaking(g=0.01, D=60, steps=2048, theta=None):
    """разрыв струны: неподвижные заряды +1 и −1 на расстоянии D; сектор «одна пара у зарядов» (электрон и позитрон — вставленные частицы, одна амплитуда).
    Энергия по счёту: U = ½g·[|x₁ − x₂| + |x₁ − X₁| − |x₁ − X₂| − |x₂ − X₁| + |x₂ − X₂| + D]; без пары — струна ½g·D. Возвращает (уровень пары, струна, m)."""
    L = lab(); x = L.x; c = x.mean(); X1, X2 = c - D / 2, c + D / 2; ad = lambda X: np.abs(x - X)
    a, b = insert(None, anti2=True, x=(X1, X2), w=4.0)
    U = 0.5 * g * (np.abs(x[:, None] - x[None, :]) + ad(X1)[:, None] - ad(X2)[:, None] - ad(X1)[None, :] + ad(X2)[None, :] + D); V = np.kron(U, np.ones((2, 2)))
    psi0 = np.outer(a['f'], b['f']); psi0 /= np.linalg.norm(psi0); _, C = L.run(psi0, a, b, V, steps, probe=lambda p: np.vdot(psi0, p))
    om, S = spectrum(C, 1.5); return peaks(om, S, 1.5 * a['m'], 0.2)[0], 0.5 * g * D, a['m']

def gravity(sorts=('b', 'τ'), kappa=2e-3, D=60.0, steps=100, dt=1.0, top=0.3, w=8.0, L=200.0):
    """тяготение вставленных масс: две частицы покоятся на расстоянии D, каждая идёт с темпом, который задаёт масса другой (счёт, law.pair_rates11).
    Ускорение каждой — из ⟨x⟩(t), нечётная по κ часть (дрейф пакетов на кристалле вычитается). Ньютон 1+1: a₁ = κ·M₂ к другой, a₂ = κ·M₁ — от своей массы не зависит.
    Возвращает (a₁/(κM₂), a₂/(κM₁), M₁, M₂)."""
    L = lab(L); c = L.x.mean(); P = [Particle(sorts[0], c - D / 2, width=w), Particle(sorts[1], c + D / 2, width=w)]; a, b = L.insert(P, top)
    T = np.arange(steps) * dt
    def acc(kap):
        mul, R = L.gravity_op(a, b, kap); psi = np.outer(a['f'], b['f']); psi /= np.linalg.norm(psi)
        _, xs = L.evolve_op(psi, mul, R, steps, dt, probe=L.positions); xs = np.array(xs)
        return 2 * np.polyfit(T, xs[:, 0], 2)[0], 2 * np.polyfit(T, xs[:, 1], 2)[0]
    p1, p2 = acc(kappa); m1, m2 = acc(-kappa); a1 = (p1 - m1) / 2; a2 = (p2 - m2) / 2
    return a1 / (kappa * b['m']), -a2 / (kappa * a['m']), a['m'], b['m']

def theta_for_gap(gap, kmin=1, L=200.0): return lab(L).theta_for_gap(gap)

def fall(tests=('c', 'b', 'τ'), source='t', kappa=1e-3, L=600.0, w=40.0, steps=101, dt=1.0, top=0.3, D=200.0):
    """падение пробных частиц на вставленную массу (сорт source): масса источника замедляет темп событий вокруг себя, N(x) = 1 + κ·M·|x − X| (law.rate11, тот же счёт),
    пробная частица живёт по H = √N·H₀·√N. Источник тяжёлый — стоит. Ускорение — из ⟨x⟩(t), нечётная по κ часть. Ньютон: a = κ·M у всех (тяжёлая масса = инертная).
    Пробные — сорта с отношениями масс кристалла между собой (самому тяжёлому — щель top); источник — его масса M в единицах щели самого тяжёлого пробного.
    Возвращает [(сорт, щель, a/(κM))]."""
    from goldlab.world import law
    Lb = lab(L); c = Lb.x.mean(); X0 = c + D; T = np.arange(steps) * dt; P = [Particle(t, c, width=w) for t in tests]; q = Lb.insert(P, top)
    M = top * Particle(source).mass / max(p.mass for p in P); out = []
    for p, a in zip(P, q):
        H = Lb.H0(a['theta']); f = a['f']
        def acc(k):
            S = np.sqrt(np.kron(law.rate11(Lb.x, X0, M, k), [1, 1])); e, W = np.linalg.eigh(S[:, None] * H * S[None, :]); cc = W.conj().T @ f
            xs = [np.real(np.vdot(ps, Lb.X2 * ps)) for ps in (W @ (np.exp(-1j * e * t) * cc) for t in T)]; return 2 * np.polyfit(T, xs, 2)[0]
        kap = kappa / M; acc_ = (acc(kap) - acc(-kap)) / 2; out.append((p.sort, a['m'], acc_ / (kap * M)))
    return out, M
