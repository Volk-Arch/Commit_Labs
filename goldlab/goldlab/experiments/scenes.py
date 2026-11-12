"""СЦЕНЫ ЛАБОРАТОРИИ (опыты) на честном движке — только мир из world/mir.py (правило окна, глубина ×τ, шаг уголком, поле — счёт).
Две частицы — одна амплитуда на парах мест ψ[c₁, c₂, x₁, x₂] (не среднее поле: каждая видит другую там, где та есть в этой ветви).
Поле между ними в 1+1 — счёт событий другой в прошлом конусе; его установившаяся часть — ½·g·|x₁ − x₂| (в 1+1 у поля нет своих волн, это точно).
Знак: одноимённые расталкиваются (энергия −½·g·|r|), разноимённые стянуты нитью (+½·g·|r|)."""
import numpy as np
from goldlab.world import mir
from goldlab.world.mir import step2
from goldlab.physics.reference import pair_on_string as reference

def world(p=89, q=55, theta=0.2, kmin=1):
    x, s, r, L = mir.chain(p, q); k = mir.depth(s, r); return np.where(k >= kmin, theta, 0.0)

def ring(n):
    j = np.arange(n); d = np.abs(j[:, None] - j[None, :]); return np.minimum(d, n - d)

def particle(turn, x0, k0, w=6.0, sign=+1):
    """пакет частицы у места x₀ с импульсом k₀ — проекция на верхнюю зону (выше щели). Античастица — такая же частица с обратным зарядом
    (дырка моря, ей отвечает тот же положительный уровень; знак заряда входит только в поле)."""
    n = len(turn); j = np.arange(n); d = (j - x0 + n / 2) % n - n / 2
    g = np.exp(-d ** 2 / (2 * w * w) + 1j * k0 * d); E, V, _ = mir.sea(turn); B = V[:, sign * E > 0]
    Q, _ = np.linalg.qr(B); f = Q @ (Q.conj().T @ np.concatenate([g, g])); f /= np.linalg.norm(f); return f.reshape(2, n)

def pair(f1, f2, fermions=False):
    psi = np.einsum('ai,bj->abij', f1, f2)
    if fermions: psi = psi - np.einsum('abij->baji', psi)
    return psi / np.linalg.norm(psi)

def collide(g=0.02, k0=0.3, gap=60, steps=100, like=True, theta=0.2):
    """столкновение: две частицы летят навстречу (одноимённые — две частицы, Паули; разноимённые — частица и античастица).
    Возвращает t, среднее расстояние между ними и долю «отскочивших» (каждая осталась на своей стороне)."""
    turn = world(theta=theta); n = len(turn); R = ring(n); c = n // 2
    f1 = particle(turn, c - gap // 2, +k0); f2 = particle(turn, c + gap // 2, -k0)
    q = -1.0 if like else +1.0; V = 0.5 * g * q * R; psi = pair(f1, f2, fermions=like); ts, ds = [], []
    for t in range(steps + 1):
        P = (np.abs(psi) ** 2).sum((0, 1)); ts.append(t); ds.append(float((P * R).sum()))
        psi = step2(psi, turn, V)
    j = np.arange(n); left = (j < c)[:, None] & (j >= c)[None, :]; right = (j >= c)[:, None] & (j < c)[None, :]
    back = float(P[left].sum() + (P[right].sum() if like else 0.0))   # одноимённые неразличимы: «отскок» — по одной с каждой стороны в любом порядке
    return np.array(ts), np.array(ds), back

def bound(g=0.02, steps=4096, r0=0, w=3.0, theta=0.2):
    """связанная пара (частица и античастица, стянутые нитью ½·g·|r|): начальное состояние — обе выше щели, близко друг к другу, без общего
    движения (одно и то же по всему кольцу); спектр автокорреляции ⟨ψ₀|ψ(t)⟩ — уровни пары (вместе с 2m)."""
    turn = world(theta=theta); n = len(turn); R = ring(n); V = 0.5 * g * R; j = np.arange(n)
    E, Vv, _ = mir.sea(turn); Q, _ = np.linalg.qr(Vv[:, E > 0]); Pp = Q @ Q.conj().T
    d = (j[None, :] - j[:, None] - r0 + n / 2) % n - n / 2; M = np.kron(np.ones((2, 2)), np.exp(-d ** 2 / (2 * w * w)))
    psi0 = (Pp @ M @ Pp.T).reshape(2, n, 2, n).transpose(0, 2, 1, 3); psi0 /= np.linalg.norm(psi0); psi = psi0.copy(); C = np.zeros(steps, complex)
    for t in range(steps): C[t] = np.vdot(psi0, psi); psi = step2(psi, turn, V)
    win = np.hanning(2 * steps)[steps:]; om = np.linspace(0, np.pi, 6001); S = np.abs(np.exp(1j * np.outer(om, np.arange(steps))) @ (C * win))
    return om, S / S.max(), float(np.abs(E).min())

def peaks(om, S, lo, thr=0.05):
    return [om[i] for i in range(1, len(om) - 1) if S[i] > S[i - 1] and S[i] > S[i + 1] and S[i] > thr and om[i] > lo]

def breaking(g=0.01, D=60, steps=4096, theta=0.2):
    """разрыв струны целой парой (без среднего поля): заряды +1 и −1 неподвижны на расстоянии D; из моря может выйти одна пара — электрон и позитрон,
    одна амплитуда на их местах. Энергия всей картины (счёт в 1+1): U = ½g·[|x₁ − x₂| + |x₁ − X₁| − |x₁ − X₂| − |x₂ − X₁| + |x₂ − X₂| + D].
    Без пары энергия — струна ½g·D; с парой — нижний уровень этого сектора (спектр ⟨ψ₀|ψ(t)⟩; начало — электрон у +, позитрон у −)."""
    turn = world(theta=theta); n = len(turn); R = ring(n); c = n // 2; X1, X2 = c - D // 2, c + D - D // 2; j = np.arange(n)
    d1, d2 = R[:, X1], R[:, X2]; V = 0.5 * g * (R + d1[:, None] - d2[:, None] - d1[None, :] + d2[None, :] + D)
    E, Vv, _ = mir.sea(turn); m = float(np.abs(E).min()); low = []
    for a, b in ((X1, X2),):
        psi0 = pair(particle(turn, a, 0.0, w=4.0), particle(turn, b, 0.0, w=4.0)); psi = psi0.copy(); C = np.zeros(steps, complex)
        for t in range(steps): C[t] = np.vdot(psi0, psi); psi = step2(psi, turn, V)
        win = np.hanning(2 * steps)[steps:]; om = np.linspace(0, 1.5, 6001); S = np.abs(np.exp(1j * np.outer(om, np.arange(steps))) @ (C * win)); S /= S.max()
        low += peaks(om, S, 1.5 * m, 0.2)[:1]
    return min(low), 0.5 * g * D, m
