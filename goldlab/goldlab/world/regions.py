"""ОБЛАСТИ ОБЗОРА: где смотрим на мир (ромб 1+1, куб 3+1 и т. п.). Сам мир — world.core.crystal; здесь только окно обзора.
Миры Пуассона — для сравнения (не кристалл)."""
import math
import numpy as np
from goldlab.world.core import TAU, TAU_ as TP, S5, ST, SI, crystal, r_for_density, numbers, numbers as zt_range

class World:
    def __init__(self, X, kind, rho, meta=None):
        o = np.argsort(X[:, 0], kind='stable'); self.X = np.ascontiguousarray(X[o]); self.kind = kind; self.rho = rho
        self.meta = meta or {}; self.n = len(self.X); self.dim = self.X.shape[1]
    @property
    def t(self): return self.X[:, 0]
    @property
    def x(self): return self.X[:, 1]
    def summary(self): return {'kind': self.kind, 'rho': self.rho, 'n': self.n, 'dim': self.dim, **self.meta}

def gold11(rho=4.0, L=12.0):
    """золотой мир 1+1 в ромбе |t| + |x| ≤ L."""
    r = r_for_density(rho, 2); X = crystal([(-L, L), (-L, L)], r)
    return World(X[np.abs(X[:, 0]) + np.abs(X[:, 1]) <= L], 'gold11', rho, {'L': L, 'window_r': r})

def poisson11(rho=4.0, L=12.0, seed=3):
    rs = np.random.default_rng(seed); N = rs.poisson(rho * 2 * L * L)
    u = rs.uniform(-L, L, (N, 2)); X = np.stack([(u[:, 0] + u[:, 1]) / 2, (u[:, 0] - u[:, 1]) / 2], 1)
    return World(X[np.abs(X[:, 0]) + np.abs(X[:, 1]) <= L], 'poisson11', rho, {'L': L, 'seed': seed})

def r_for_density31(rho): return r_for_density(rho, 4)

def points_in_box31(box, r, shift=None): return crystal(box, r, shift)

def gold31(rho=1.0, shape='diamond', H=10.0, Rc=7.0, Rs=3.0, shift=None):
    """3+1: 'diamond' — причинный ромб высоты H; 'cylinder' — цилиндр радиуса Rc ∩ конусы источника (радиус Rs при t = 0) и
    наблюдения (как hydro4b.py); 'tube' — ящик для опыта Кулона. shift — центр шара тени (4 числа): «сдвиг фазона», ансамбль миров."""
    r = r_for_density31(rho)
    if shape == 'diamond':
        hh = H / 2; P = points_in_box31([(-hh, hh)] + [(-hh, hh)] * 3, r, shift); P = P[np.abs(P[:, 0]) + np.linalg.norm(P[:, 1:], axis=1) <= hh]
    elif shape == 'cylinder':
        P = points_in_box31([(-0.6, H + 0.1)] + [(-Rc, Rc)] * 3, r, shift); rr = np.linalg.norm(P[:, 1:], axis=1)
        P = P[rr <= np.minimum(Rc, np.minimum(Rs + np.maximum(P[:, 0], 0) + 0.6, Rc + (H - P[:, 0])))]
    else:
        raise ValueError(shape)
    return World(P, 'gold31', rho, {'shape': shape, 'H': H, 'Rc': Rc, 'Rs': Rs, 'shift': shift})

def poisson31(rho=1.0, H=10.0, seed=3):
    """контроль 3+1: посыпка Пуассона в ромбе |t| + |x| ≤ H/2 (не кристалл)."""
    rs = np.random.default_rng(seed); hh = H / 2; N = rs.poisson(rho * (2 * hh) ** 4 * 1.0)
    P = rs.uniform(-hh, hh, (N, 4)); P = P[np.abs(P[:, 0]) + np.linalg.norm(P[:, 1:], axis=1) <= hh]
    return World(P, 'poisson31', rho, {'H': H, 'seed': seed})

def world10(rho=0.24, thick=1.0):
    """канонический полный мир 10D (4 толстые + 6 тонкие оси) при t≈0: толстый куб ±thick, тонкий куб ±R0, R0=r_for_density(rho,10).
    Та же формула ядра core.crystal на 10 осях; тонкий мир события в начале — 5917 меток при rho=0.24. Единая точка задания полного мира
    (прежний единственный литеральный 10D-кристалл в exp_order10 с hardcoded R0 маршрутизирован сюда). Канонический 1+1 — gold11."""
    R0 = r_for_density(rho, 10)
    X = crystal([(-1e-6, 1e-6)] + [(-thick, thick)] * 3 + [(-R0, R0)] * 6, R0)
    return World(X, 'world10', rho, {'thick': thick, 'window_r': R0})

def make(kind='gold11', **kw):
    return {'gold11': gold11, 'poisson11': poisson11, 'gold31': gold31, 'poisson31': poisson31}[kind](**kw)

def unit_crystal(th, thc, rho=4.0, L=12.0):
    """события a + bθ (время × √|θ|), тень a + bθ' (× √|θ'|) в шаре; θ — единица с θθ' = −1 или дробь p/q (тогда θ' = −q/p,
    одинаковые точки сливаются). Радиус окна подбирается по счёту, чтобы плотность была ρ. Возвращает World и |тень|²."""
    ST, SI = math.sqrt(abs(th)), math.sqrt(abs(thc)); r = math.sqrt((th - thc) ** 2 * rho / math.pi)
    def nums(lo, hi, rlo, rhi):
        D = th - thc; C, Cp = [], []
        for b in range(math.floor((lo - rhi) / D) - 2, math.ceil((hi - rlo) / D) + 3):
            alo = max(math.ceil(lo - b * th), math.ceil(rlo - b * thc)); ahi = min(math.floor(hi - b * th), math.floor(rhi - b * thc))
            if ahi >= alo: a = np.arange(alo, ahi + 1, dtype=float); C.append(a + b * th); Cp.append(a + b * thc)
        return (np.concatenate(C), np.concatenate(Cp)) if C else (np.empty(0), np.empty(0))
    for _ in range(3):
        c, cp = nums(-L / ST, L / ST, -r / SI, r / SI); T, Tq = c * ST, cp * SI; d, dp = nums(-L, L, -r, r)
        i, j = np.nonzero(Tq[:, None] ** 2 + dp[None, :] ** 2 <= r * r); X = np.stack([T[i], d[j]], 1); sh = Tq[i] ** 2 + dp[j] ** 2
        _, u = np.unique(np.round(X, 7), axis=0, return_index=True); X, sh = X[u], sh[u]
        keep = np.abs(X[:, 0]) + np.abs(X[:, 1]) <= L; X, sh = X[keep], sh[keep]; r *= math.sqrt(rho / (len(X) / (2 * L * L)))
    o = np.argsort(X[:, 0], kind='stable'); return World(X[o], 'unit', rho, {'L': L, 'theta': th, 'window_r': r}), sh[o]

def gold11_shift(rho=4.0, L=12.0, c=(0.0, 0.0)):
    """тот же золотой мир 1+1, но шар тени сдвинут на c = (c_t, c_x) («сдвиг фазона»): тот же закон, другие события —
    честный ансамбль миров для усреднения измерителей (у сдвинутого мира нет точной симметрии x → −x)."""
    r = r_for_density(rho, 2); ct, cx = c; tl, th = -L, L
    a, ap = zt_range(tl / ST, th / ST, (ct - r) / SI, (ct + r) / SI); b, bp = zt_range(-L, L, cx - r, cx + r)
    T = np.repeat(a * ST, len(b)); X = np.tile(b, len(a)); W = np.repeat((ap * SI - ct) ** 2, len(b)) + np.tile((bp - cx) ** 2, len(a))
    P = np.c_[T, X][W <= r * r]; P = P[np.abs(P[:, 0]) + np.abs(P[:, 1]) <= L]
    return World(P, 'gold11', rho, {'L': L, 'window_r': r, 'shift': (ct, cx)})


def gen31(H, r, Rbig=None, shift=(0, 0, 0, 0), window=None):
    """события 3+1 в ромбе высоты H с координатами Z[τ] (a, b по каждой оси), тенью и физикой; окно — шар радиуса r вокруг shift (или window(S) поверх шара Rbig)."""
    hh = H / 2; R = Rbig or r; axes = []
    for k in range(4):
        if k == 0: c, cp = numbers(-hh / ST, hh / ST, (shift[0] - R) / SI, (shift[0] + R) / SI); x, s = c * ST, cp * SI
        else: c, cp = numbers(-hh, hh, shift[k] - R, shift[k] + R); x, s = c, cp
        b = np.round((c - cp) / 5 ** .5).astype(int); a = np.round(c - b * TAU).astype(int); axes.append((x, s, a, b))
    X = np.zeros((1, 0)); S = np.zeros((1, 0)); A = np.zeros((1, 0), int); Bc = np.zeros((1, 0), int)
    for x, s, a, b in axes:
        n0, n1 = len(X), len(x)
        X = np.hstack([np.repeat(X, n1, 0), np.tile(x, n0)[:, None]]); S = np.hstack([np.repeat(S, n1, 0), np.tile(s, n0)[:, None]])
        A = np.hstack([np.repeat(A, n1, 0), np.tile(a, n0)[:, None]]); Bc = np.hstack([np.repeat(Bc, n1, 0), np.tile(b, n0)[:, None]])
        keep = ((S - np.array(shift[:S.shape[1]])) ** 2).sum(1) <= R * R; X, S, A, Bc = X[keep], S[keep], A[keep], Bc[keep]
    keep = np.abs(X[:, 0]) + np.linalg.norm(X[:, 1:], axis=1) <= hh
    if window is not None: keep &= window(S - np.array(shift))
    o = np.argsort(X[keep, 0], kind='stable'); return X[keep][o], S[keep][o], A[keep][o], Bc[keep][o]

def shifted(kind, rho, box, seed):
    """кристалл со случайным сдвигом окна (seed ≠ 0) или пуассоновский посев той же плотности."""
    rs = np.random.default_rng(seed)
    if kind == 'crystal':
        r = r_for_density(rho, 4); v = rs.normal(size=4); sh = v / np.linalg.norm(v) * r * 0.9 * rs.random() ** 0.25
        return crystal(box, r, shift=sh if seed else None)
    vol = np.prod([b - a for a, b in box]); n = rs.poisson(rho * vol)
    return np.column_stack([rs.uniform(a, b, n) for a, b in box])


def world_expanding(box, r_of_eta):
    """Мир с радиусом окна, зависящим от конформного времени η.
    Правило существования прежнее: событие есть ⟺ тень в шаре r(η). Координаты и порядок не меняются."""
    rmax = max(r_of_eta(e) for e in (box[0][0], box[0][1]))
    P, S = crystal(box, rmax, shadow=True)
    keep = np.linalg.norm(S, axis=1) <= r_of_eta(P[:, 0]) + 1e-12
    return P[keep], S[keep]
