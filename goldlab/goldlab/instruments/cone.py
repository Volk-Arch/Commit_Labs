"""КОНУС ИЗ НАШЕГО МИРА — цена кривизны, которую платит вакуум (журнал track31-doc §124–§130, §537).
Мир: тот же кристалл (world.core.crystal), центр шара тени сдвинут на (½, ½) по осям x, y — тогда кристалл точно переходит в себя поворотом на 90° вокруг оси
(x, y) = (½, ½) мира (поворот сохраняет Z[τ]², (I − R)(½, ½) = (1, 0) — целое; сама ось — не событие, ½ ∉ Z[τ]). Четверть кристалла вокруг оси, повторённая k раз,
даёт конус с полным углом kπ/2 без шва: k = 4 — плоский мир, k = 3 — дефицит π/2, k = 5 — избыток π/2. Срез мира — (t) × конус × (z), статический.
Порядок — правило ядра на этом срезе, «есть путь по срезу внутри конуса» (§527): i ≺ j ⟺ t_j − t_i > √(D² + Δz²), D — кратчайший путь по конусу
(угол между событиями по конусу Δφ < π — прямая развёртки, иначе — через ось: r₁ + r₂). Ромб мира — ромб порядка вершин на оси: |t| + √(r² + z²) < h.
Цена: вакуум среза (моды оператора «общее будущее», энергия моды √(k² + m²), world.slice) — E(k) − (k/4)·E(4) на единицу длины оси — свободная энергия дефекта;
Эйнштейн — Гильберт: на единицу площади оси −δ/(8πG) ⇒ 1/(8πG) = −(ΔE₃ − ΔE₅)/(2·π/2) на единицу длины."""
import math, numpy as np
from goldlab.world.core import crystal, r_for_density
from goldlab.world.bent import Ordered

def quarter(rho, h):
    """события четверти x > ½, y > ½ кристалла со сдвигом тени (½, ½): (t, r, φ ∈ (0, π/2), z) относительно оси."""
    X = crystal([(-h, h), (0.5, 0.5 + h), (0.5, 0.5 + h), (-h, h)], r_for_density(rho, 4), shift=[0.0, 0.5, 0.5, 0.0])
    u, v = X[:, 1] - 0.5, X[:, 2] - 0.5; r = np.hypot(u, v); keep = np.abs(X[:, 0]) + np.hypot(r, X[:, 3]) < h
    return np.c_[X[keep, 0], r[keep], np.arctan2(v[keep], u[keep]), X[keep, 3]]

def cone_world(k, rho, h, chunk=512):
    """мир на конусе из k четвертей: Ordered (t, r cos φ, r sin φ, z) по времени, φ — развёрнутый угол ∈ (0, kπ/2); порядок — путь по конусу."""
    Q = quarter(rho, h); E = np.concatenate([Q + np.array([0, 0, j * math.pi / 2, 0]) for j in range(k)]); E = E[np.argsort(E[:, 0], kind='stable')]
    t, r, ph, z = E.T; n = len(E); Th = k * math.pi / 2; bits = np.zeros((n, (n + 7) // 8), np.uint8)
    for a in range(0, n, chunk):
        j = np.arange(a, min(n, a + chunk)); dph = np.abs(ph[j, None] - ph[None, :]) % Th; dph = np.minimum(dph, Th - dph)
        D = np.where(dph < math.pi, np.sqrt(np.maximum(r[j, None] ** 2 + r[None, :] ** 2 - 2 * r[j, None] * r[None, :] * np.cos(dph), 0)), r[j, None] + r[None, :])
        dt = t[j, None] - t[None, :]; C = (dt > 0) & (dt * dt > D * D + (z[j, None] - z[None, :]) ** 2)       # C[j, i]: i ≺ j
        bits[j] = np.packbits(C, axis=1, bitorder='little')
    return Ordered(np.c_[t, r * np.cos(ph), r * np.sin(ph), z], bits)

def vacuum(B, masses):
    """энергия вакуума среза ½Σ√(k² + m²) по модам оператора «общее будущее» (k — из символа слоя, world.slice)."""
    kk = np.asarray(B['kk']); return np.array([0.5 * np.sqrt(kk ** 2 + m * m).sum() for m in masses])

def cone_slice(W, R, T, rho=1.0):
    """срез мира на конусе тем же правилом, что world.slice.slice_build, но по собственным координатам кристалла (t, r, z — числа событий ядра; счётные t̂, r̂
    рассчитаны на плоский ромб и на конусе лгут): максимальная антицепь по |t| в шаре √(r² + z²) < R, слой будущего 0 < t ≤ T, оператор «общее будущее» Q,
    моды k(λ) по символу слоя (d_s = 3). На каждой четверти конуса — те же события; различие между k — только связи через ось."""
    from goldlab.world.slice import rel_rows
    from scipy.special import jv, gamma
    X = np.asarray(W); t = X[:, 0]; rr = np.sqrt((X[:, 1:3] ** 2).sum(1) + X[:, 3] ** 2); g = rho ** -0.25; ds = 3
    cand = np.nonzero((np.abs(t) < 1.5 * g) & (rr < R + 2))[0]; cand = cand[np.lexsort((np.round(X[cand, 3], 9), np.round(rr[cand], 9), np.abs(t[cand])))]
    Cc = rel_rows(W, cand, cand); rel = Cc | Cc.T; blocked = np.zeros(len(cand), bool); ch = []
    for i in range(len(cand)):
        if not blocked[i]: ch.append(i); blocked |= rel[i]; blocked[i] = True
    A = cand[np.array(ch)]; A = A[rr[A] < R]; del Cc, rel
    slab = np.nonzero((t > 0) & (t <= T) & (rr < R + T + 0.5))[0]; Fm = rel_rows(W, A, slab).astype(np.float32)
    Q = (Fm @ Fm.T).astype(np.float64); rs = Q.sum(1); Dm = 1 / np.sqrt(rs); lamQ = np.linalg.eigvalsh(Dm[:, None] * Q * Dm[None, :])
    tz = t[slab][rr[slab] < R]
    def sym(k): x = np.maximum(k * tz, 1e-9); j = gamma(ds / 2 + 1) * (2 / x) ** (ds / 2) * jv(ds / 2, x); return np.sum(tz ** (2 * ds) * j ** 2) / np.sum(tz ** (2 * ds))
    ks = np.linspace(1e-4, 8.0, 1500); sv = np.minimum.accumulate(np.array([sym(q) for q in ks]))
    kk = np.minimum(np.interp(-np.clip(lamQ, sv[-1], 1.0), -sv, ks), 3.0)
    return dict(A=A, nA=len(A), kk=kk, lamQ=lamQ, rA=rr[A], tA=t[A])
