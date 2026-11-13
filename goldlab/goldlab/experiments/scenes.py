"""СЦЕНЫ ЛАБОРАТОРИИ (опыты) на честном движке: срез 1+1 из ядра (world/mir.py) — события по правилу окна, масса β·θ на глубоких событиях,
оператор порядка на цепочке, море — знак спектра. Две частицы — одна амплитуда на парах мест (не среднее поле): каждая живёт по тому же оператору,
поле между ними — счёт, его установившаяся часть ½·g·|r| (в 1+1 точно). Античастица — дырка моря, ей отвечает положительный уровень с обратным зарядом."""
import numpy as np
from goldlab.world import mir
from goldlab.physics.reference import pair_on_string as reference

def world(theta=0.2, kmin=1, L=200.0):
    x, s, r = mir.chain(L); k = mir.depth(s, r); e, W = mir.bands(mir.operator(x, np.where(k >= kmin, theta, 0.0)))
    return x, e, W, float(np.abs(e).min())

def particle(x, e, W, x0, k0=0.0, w=6.0):
    """пакет частицы у x₀ с импульсом k₀ — проекция на верхнюю зону (выше щели)."""
    g = np.exp(-(x - x0) ** 2 / (2 * w * w) + 1j * k0 * (x - x0)); P = W[:, e > 0]; f = P @ (P.conj().T @ np.kron(g, [1, 0])); return f / np.linalg.norm(f)

def pair(f1, f2, fermions=False):
    psi = np.outer(f1, f2)
    if fermions: psi = psi - psi.T
    return psi / np.linalg.norm(psi)

def run(psi, e, W, V, steps, probe=None, e2=None, W2=None):
    out = []
    for t in range(steps):
        if probe is not None: out.append(probe(psi))
        psi = mir.pair_step(psi, e, W, V, e2=e2, W2=W2)
    return psi, out

def two(sorts, theta, top=0.3):
    """миры двух частиц: сорта с отношением масс кристалла (instruments.masses) или один условный угол θ."""
    if sorts is None: w = world(theta); return w, w
    sp = species(list(dict.fromkeys(sorts)), top); return world(sp[sorts[0]][1]), world(sp[sorts[1]][1])

def collide(g=0.02, k0=0.3, gap=60, steps=100, like=True, theta=0.2, sorts=None):
    """столкновение: навстречу; одноимённые — два фермиона (антисимметрия, если сорт один), разноимённые — частица и античастица.
    sorts = (сорт₁, сорт₂) — частицы с отношением масс кристалла. Возвращает t, среднее расстояние."""
    (x, e, W, m), (_, e2, W2, m2) = two(sorts, theta); c = x.mean(); f1 = particle(x, e, W, c - gap / 2, +k0); f2 = particle(x, e2, W2, c + gap / 2, -k0)
    same = sorts is None or sorts[0] == sorts[1]
    V = mir.coulomb(x, -1, -1 if like else +1, g); R = np.abs(np.kron(x, [1, 1])[:, None] - np.kron(x, [1, 1])[None, :])
    _, d = run(pair(f1, f2, fermions=like and same), e, W, V, steps + 1, lambda p: float((np.abs(p) ** 2 * R).sum()), e2, W2)
    return np.arange(steps + 1), np.array(d)

def spectrum(C, top=np.pi, npts=6001):
    steps = len(C); win = np.hanning(2 * steps)[steps:]; om = np.linspace(0, top, npts)
    S = np.abs(np.exp(1j * np.outer(om, np.arange(steps))) @ (np.asarray(C) * win)); return om, S / S.max()

def peaks(om, S, lo, thr=0.05):
    return [om[i] for i in range(1, len(om) - 1) if S[i] > S[i - 1] and S[i] > S[i + 1] and S[i] > thr and om[i] > lo]

def bound(g=0.01, steps=4096, r0=0.0, w=3.0, theta=0.2, sorts=None):
    """связанная пара (частица и античастица на нити): обе выше щели, близко, без общего движения; спектр ⟨ψ₀|ψ(t)⟩ — уровни пары (с m₁ + m₂).
    sorts = (сорт₁, сорт₂) — частица и античастица разных сортов с отношением масс кристалла. Возвращает (ω, спектр, m₁, m₂)."""
    (x, e, W, m), (_, e2, W2, m2) = two(sorts, theta); V = mir.coulomb(x, -1, +1, g)
    P = W[:, e > 0] @ W[:, e > 0].conj().T; P2 = W2[:, e2 > 0] @ W2[:, e2 > 0].conj().T
    M = np.kron(np.exp(-(x[None, :] - x[:, None] - r0) ** 2 / (2 * w * w)) * np.exp(-((x[:, None] + x[None, :]) / 2 - x.mean()) ** 2 / (2 * 40.0 ** 2)), [[1, 0], [0, 0]])
    psi0 = P @ M @ P2.T; psi0 /= np.linalg.norm(psi0); _, C = run(psi0, e, W, V, steps, lambda p: np.vdot(psi0, p), e2, W2)
    om, S = spectrum(C); return om, S, m, m2

def breaking(g=0.01, D=60, steps=2048, theta=0.2):
    """разрыв струны целой парой: заряды +1 и −1 неподвижны на расстоянии D; из моря может выйти одна пара (электрон и позитрон, одна амплитуда).
    Энергия по счёту: U = ½g·[|x₁ − x₂| + |x₁ − X₁| − |x₁ − X₂| − |x₂ − X₁| + |x₂ − X₂| + D]; без пары — струна ½g·D. Возвращает (уровень пары, струна, m)."""
    x, e, W, m = world(theta); c = x.mean(); X1, X2 = c - D / 2, c + D / 2; a = lambda X: np.abs(x - X)
    U = 0.5 * g * (np.abs(x[:, None] - x[None, :]) + a(X1)[:, None] - a(X2)[:, None] - a(X1)[None, :] + a(X2)[None, :] + D); V = np.kron(U, np.ones((2, 2)))
    psi0 = pair(particle(x, e, W, X1, 0.0, 4.0), particle(x, e, W, X2, 0.0, 4.0)); _, C = run(psi0, e, W, V, steps, lambda p: np.vdot(psi0, p))
    om, S = spectrum(C, 1.5); return peaks(om, S, 1.5 * m, 0.2)[0], 0.5 * g * D, m

def theta_for_gap(gap, kmin=1, L=200.0):
    """угол поворота β·θ на событиях глубины ≥ kmin, при котором щель цепочки равна gap (щель растёт с θ монотонно)."""
    lo, hi = 0.0, 1.5
    for _ in range(40):
        mid = (lo + hi) / 2; m = world(theta=mid, kmin=kmin, L=L)[3]; lo, hi = (mid, hi) if m < gap else (lo, mid)
    return (lo + hi) / 2

def species(names, top=0.3, kmin=1):
    """сорта частиц для сцены: щели с отношениями масс кристалла (instruments.masses.gaps_for), самому тяжёлому — top; возвращает {сорт: (щель, θ)}."""
    from goldlab.instruments.masses import gaps_for
    return {s: (g, theta_for_gap(g, kmin)) for s, g in gaps_for(names, top).items()}
