"""ПОРЯДОК И СВЯЗИ — только из ядра. i ≺ j, если j − i во внутреннем световом конусе; связь i ⋖ j — пара, между которой нет событий.
Слои времени — world.core.layers.

ЕДИНЫЙ БЫСТРЫЙ ЧИТАТЕЛЬ ОТНОШЕНИЯ (§668): numba-шим и ядра счёта живут здесь, `causal` / `slice.rel_rows` / `slice.world_counts` /
`instruments.field` идут через них. Literal-формула отношения — `core.precedes` (эталон сверки); `causal` даёт то же самое
(сверено: 0 расхождений на 8.77·10⁷ пар мира ρ=1), но кусками — без плотного n²×4 float64 (на 43849 событиях это 61 ГБ).
Тест отношения один: разность в float64 → float32, dt² и сумма квадратов в float32, s2 > 0. Порядок действий важен —
воспроизводим float32-округление numpy бит-в-бит (иначе счёт P/F разойдётся на конусе).
Граница: здесь БУЛЕВО отношение (кто раньше кого). Коду, которому нужна ВЕЛИЧИНА интервала s2 (точный τ̂ рядом с count-τ̂:
gwzonefast_31, gwworld_31, vacuum31), s2 считается у себя — это другое чтение, не копия отношения."""
import math
import numpy as np
from scipy.sparse import csr_matrix

try:
    import numba                                   # ускоряет счёт связей O(n²); без него — тот же счёт numpy (медленнее)
    _NB = True
except ImportError:
    class numba:
        njit = staticmethod(lambda *a, **k: (lambda f: f)); prange = range
    _NB = False

@numba.njit(parallel=True, cache=True)
def _rel_nb(X, rows, cols, out):
    for a in numba.prange(rows.shape[0]):
        i = rows[a]; ti = X[i, 0]; xi = X[i, 1]; yi = X[i, 2]; zi = X[i, 3]
        for b in range(cols.shape[0]):
            j = cols[b]; dt = np.float32(X[j, 0] - ti)
            if dt > 0.0:
                dx = X[j, 1] - xi; dy = X[j, 2] - yi; dz = X[j, 3] - zi
                if np.float32(dt * dt - np.float32(dx * dx + dy * dy + dz * dz)) > 0.0: out[a, b] = True

@numba.njit(parallel=True, cache=True)
def _pf_nb(X, P, F):
    n = X.shape[0]
    for i in numba.prange(n):
        ti = X[i, 0]; xi = X[i, 1]; yi = X[i, 2]; zi = X[i, 3]; pi = 0; fi = 0
        for j in range(n):
            dt = np.float32(X[j, 0] - ti)
            if dt == 0.0: continue
            dx = X[j, 1] - xi; dy = X[j, 2] - yi; dz = X[j, 3] - zi
            if np.float32(dt * dt - np.float32(dx * dx + dy * dy + dz * dz)) > 0.0:
                if dt > 0.0: fi += 1
                else: pi += 1
        P[i] = pi; F[i] = fi

@numba.njit(cache=True)
def _anti_nb(Xc, blocked, ch):
    """Максимальная антицепь тем же порядком (cand по |t̂|): comparable ⟺ s2>0 и dt≠0 (Cc|Cc.T). Без матрицы cand²."""
    m = Xc.shape[0]; k = 0
    for i in range(m):
        if blocked[i]: continue
        ch[k] = i; k += 1; blocked[i] = True
        ti = Xc[i, 0]; xi = Xc[i, 1]; yi = Xc[i, 2]; zi = Xc[i, 3]
        for j in range(m):
            if blocked[j]: continue
            dt = np.float32(Xc[j, 0] - ti)
            if dt == 0.0: continue
            dx = Xc[j, 1] - xi; dy = Xc[j, 2] - yi; dz = Xc[j, 3] - zi
            if np.float32(dt * dt - np.float32(dx * dx + dy * dy + dz * dz)) > 0.0: blocked[j] = True
    return k

@numba.njit(parallel=True, cache=True)
def _inc_count(X, A, slab, cnt):
    for a in numba.prange(A.shape[0]):
        i = A[a]; ti = X[i, 0]; xi = X[i, 1]; yi = X[i, 2]; zi = X[i, 3]; c = 0
        for b in range(slab.shape[0]):
            j = slab[b]; dt = np.float32(X[j, 0] - ti)
            if dt > 0.0:
                dx = X[j, 1] - xi; dy = X[j, 2] - yi; dz = X[j, 3] - zi
                if np.float32(dt * dt - np.float32(dx * dx + dy * dy + dz * dz)) > 0.0: c += 1
        cnt[a] = c

@numba.njit(parallel=True, cache=True)
def _inc_fill(X, A, slab, indptr, indices):
    for a in numba.prange(A.shape[0]):
        i = A[a]; ti = X[i, 0]; xi = X[i, 1]; yi = X[i, 2]; zi = X[i, 3]; p = indptr[a]
        for b in range(slab.shape[0]):
            j = slab[b]; dt = np.float32(X[j, 0] - ti)
            if dt > 0.0:
                dx = X[j, 1] - xi; dy = X[j, 2] - yi; dz = X[j, 3] - zi
                if np.float32(dt * dt - np.float32(dx * dx + dy * dy + dz * dz)) > 0.0: indices[p] = b; p += 1

def _incidence(X, A, slab):
    """Инцидентность «узел среза ≺ событие слоя» разреженно (0/1): плотный Fm — nA×nslab, при большом R это ГБ.
    Q = Fm·Fmᵀ — ЦЕЛЫЙ счёт общих будущих, поэтому разреженное произведение даёт тот же результат бит-в-бит."""
    cnt = np.zeros(len(A), np.int64); _inc_count(X, A, slab, cnt)
    indptr = np.zeros(len(A) + 1, np.int64); np.cumsum(cnt, out=indptr[1:])
    indices = np.empty(int(indptr[-1]), np.int32); _inc_fill(X, A, slab, indptr, indices)
    return csr_matrix((np.ones(len(indices), np.float32), indices, indptr), shape=(len(A), len(slab)))

class Ordered(np.ndarray):
    """события мира на срезе вместе с упакованным порядком: bits[j] — битовая маска всех i ≺ j.
    Порядок привязан к этому массиву и его копиям того же порядка строк; выборки и перестановки его теряют."""
    def __new__(cls, X, bits): o = np.asarray(X).view(cls); o.bits = bits; o.key = hash(np.asarray(X)[:, 0].tobytes()); return o
    def __array_finalize__(self, obj): self.bits = getattr(obj, 'bits', None); self.key = getattr(obj, 'key', None); self.diamond = getattr(obj, 'diamond', False)
    def ok(self): return self.bits is not None and len(self) == len(self.bits) and hash(np.asarray(self)[:, 0].tobytes()) == self.key
    def sub(self, idx, chunk=2048):
        """подмир: события idx (по возрастанию) вместе с их порядком — тот же порядок, только строки и столбцы idx."""
        idx = np.sort(np.asarray(idx)); n, m = len(self), len(idx); B = np.zeros((m, (m + 7) // 8), np.uint8)
        for a in range(0, m, chunk):
            U = np.unpackbits(self.bits[idx[a:a + chunk]], axis=1, count=n, bitorder='little')[:, idx]; B[a:a + chunk] = np.packbits(U, axis=1, bitorder='little')
        return Ordered(np.asarray(self)[idx], B)

def rel_bits(bits, n, rows, cols):
    """C[rows][:, cols] (a ≺ b) из упакованного порядка (перенесено из world/bent — общее представление порядка)."""
    U = np.unpackbits(bits[cols], axis=1, count=n, bitorder='little').astype(bool); return U[:, rows].T

def rel_rows(X, rows, cols=None, chunk=800):
    """C[rows][:, cols] (a ≺ b) по кускам — единый читатель отношения (плоский конус; изогнутый срез — путь по .bits)."""
    if getattr(X, 'bits', None) is not None:                                   # мир с упакованным порядком (Ordered, §527)
        if not X.ok(): raise ValueError('порядок мира не совпадает с массивом (выборка или перестановка событий)')
        cols = np.arange(len(X)) if cols is None else np.asarray(cols); out = np.zeros((len(rows), len(cols)), bool)
        for b in range(0, len(cols), 4000): out[:, b:b + 4000] = rel_bits(X.bits, len(X), np.asarray(rows), cols[b:b + 4000])
        return out
    if X.shape[1] > 4: raise ValueError('события на изогнутом срезе без порядка мира: порядок — путь по срезу (world.bent.world_on_cut), а не прямая в объемлющем')
    rows = np.asarray(rows); cols = np.arange(len(X)) if cols is None else np.asarray(cols)
    out = np.zeros((len(rows), len(cols)), bool)
    if _NB and X.shape[1] == 4:
        _rel_nb(np.ascontiguousarray(X), rows, cols, out); return out
    Y = X if cols is None else X[cols]
    for a in range(0, len(rows), chunk):
        R = X[rows[a:a + chunk]]; dt = (Y[None, :, 0] - R[:, None, 0]).astype(np.float32)
        s2 = dt * dt - ((Y[None, :, 1:] - R[:, None, 1:]) ** 2).sum(-1).astype(np.float32); out[a:a + chunk] = (dt > 0) & (s2 > 0)
    return out

def rel_two(A, B):
    """A ≺ B (bool, |A|×|B|) для двух РАЗНЫХ наборов координат — тем же читателем, без второй копии конуса."""
    A = np.atleast_2d(A); B = np.atleast_2d(B); Y = np.vstack([A, B])
    return rel_rows(Y, np.arange(len(A)), np.arange(len(A), len(Y)))

def causal(X):
    """C[i, j] = True, если i ≺ j — отношение порядка из ядра (core.precedes), тем же быстрым читателем, что и срез."""
    return rel_rows(X, np.arange(len(X)))

def world_counts(X, chunk=600):
    """Счёты прошлого P и будущего F без полной n×n."""
    n = len(X); P = np.zeros(n, np.int64); F = np.zeros(n, np.int64)
    if _NB and X.shape[1] == 4 and getattr(X, 'bits', None) is None:      # изогнутый срез: порядок — путь по срезу (.bits), не плоский конус
        _pf_nb(np.ascontiguousarray(X), P, F); return P, F
    for a in range(0, n, chunk):
        c = rel_rows(X, np.arange(a, min(n, a + chunk)), chunk=chunk); F[a:a + chunk] = c.sum(1); P += c.sum(0)
    return P, F

def links_dense(X, block=1500):
    """все связи плотно: C и (C·C) = 0. Возвращает (I, J) i → j."""
    C = causal(X).astype(np.float32); n = len(X); I_, J_ = [], []
    for s in range(0, n, block):
        B = C @ C[:, s:s + block]; li, lj = np.nonzero((C[:, s:s + block] > 0) & (B == 0)); I_.append(li); J_.append(lj + s)
    I, J = np.concatenate(I_), np.concatenate(J_); o = np.argsort(J, kind='stable'); return I[o], J[o]

@numba.njit(parallel=True)
def _links(X, uc, s0, h, cnt_only, ptr, out):
    """Быстрый поиск связей покрытия y ⋖ x (пустой интервал) в 3+1 через пространственные ячейки по направлению."""
    n = X.shape[0]; tot = np.zeros(n, np.int64); G = int(2.0 / h) + 1
    for x in numba.prange(n):
        cy = np.empty(x, np.int64); cu = np.empty(x); q = 0
        for y in range(x):
            dt = X[x, 0] - X[y, 0]
            if dt <= 0: continue
            dx = X[y, 1] - X[x, 1]; dy = X[y, 2] - X[x, 2]; dz = X[y, 3] - X[x, 3]; u = dt * dt - dx * dx - dy * dy - dz * dz
            if u > 1e-12 and u < uc: cy[q] = y; cu[q] = u; q += 1
        o = np.argsort(cu[:q]); cy = cy[:q][o]
        head = np.full(G * G * G, -1, np.int64); nxt = np.full(q, -1, np.int64); cell = np.empty(q, np.int64); s = np.empty(q)
        near = np.empty(q, np.int64); nn = 0; w = 0
        for p in range(q):
            y = cy[p]; dx = X[y, 1] - X[x, 1]; dy = X[y, 2] - X[x, 2]; dz = X[y, 3] - X[x, 3]; d = math.sqrt(dx * dx + dy * dy + dz * dz) + 1e-12
            s[p] = d; a = min(G - 1, int((dx / d + 1) / h)); b = min(G - 1, int((dy / d + 1) / h)); c = min(G - 1, int((dz / d + 1) / h)); cell[p] = (a * G + b) * G + c
            found = False
            for r in range(nn):
                k = near[r]; dtk = X[k, 0] - X[y, 0]
                if dtk > 0 and dtk * dtk - (X[k, 1] - X[y, 1]) ** 2 - (X[k, 2] - X[y, 2]) ** 2 - (X[k, 3] - X[y, 3]) ** 2 > 1e-12: found = True; break
            if not found:
                for da in range(-2, 3):
                    if found: break
                    aa = a + da
                    if aa < 0 or aa >= G: continue
                    for db in range(-2, 3):
                        if found: break
                        bb = b + db
                        if bb < 0 or bb >= G: continue
                        for dc in range(-2, 3):
                            cc = c + dc
                            if cc < 0 or cc >= G: continue
                            e = head[(aa * G + bb) * G + cc]
                            while e >= 0:
                                k = cy[e]; dtk = X[k, 0] - X[y, 0]
                                if dtk > 0 and dtk * dtk - (X[k, 1] - X[y, 1]) ** 2 - (X[k, 2] - X[y, 2]) ** 2 - (X[k, 3] - X[y, 3]) ** 2 > 1e-12: found = True; break
                                e = nxt[e]
                            if found: break
            if not found:
                if not cnt_only: out[ptr[x] + w] = y
                w += 1
            if d < s0: near[nn] = y; nn += 1
            else: nxt[p] = head[cell[p]]; head[cell[p]] = p
        tot[x] = w
    return tot

def links(X, rho=1.0, vmax=4.0, s0=3.0, h=0.2):
    """CSR связей 3+1: для каждого x — все y ⋖ x (ρV(y, x) < vmax = 4: на кристалле связей с бóльшим объёмом нет — сверено с плотным счётом).
    Перенесено из world/rules31 в world/order (чистое отношение порядка; разрывает цикл rules31 ↔ ymcrystal)."""
    X = np.ascontiguousarray(X, np.float64); n = len(X); uc = math.sqrt(24 * vmax / (math.pi * rho))
    tot = _links(X, uc, s0, h, True, np.zeros(1, np.int64), np.zeros(1, np.int32))
    ptr = np.zeros(n + 1, np.int64); ptr[1:] = np.cumsum(tot); out = np.empty(ptr[-1], np.int32); _links(X, uc, s0, h, False, ptr, out); return ptr, out

def staircase11(X):
    """связи 1+1 как «лестница» минимумов (песочница): j — непосредственный последователь i. Возвращает список (i, j)."""
    U = X[:, 0] + X[:, 1]; V = X[:, 0] - X[:, 1]; idx = np.argsort(U, kind='stable'); la, lb = [], []
    for i in range(len(X)):
        cand = idx[(U[idx] > U[i] + 1e-9) & (V[idx] > V[i] + 1e-9)]; minV = np.inf
        for j in cand:
            if V[j] < minV - 1e-9: la.append(i); lb.append(j); minV = V[j]
    return np.array(la), np.array(lb)

def mm_dim_from_fraction(r):
    """размерность Майрхейма–Мейера из доли сравнимых пар r = C.sum()/(n(n−1)/2): решить Γ(d+1)Γ(d/2)/(2Γ(3d/2)) = r.
    Единый читатель размерности; order.mm_dimension / propagator.mm_dim / slice.mm_dim_from делегируют сюда (прежние 3 копии формулы удалены, уборка H)."""
    from scipy.optimize import brentq
    f = lambda d: math.exp(math.lgamma(d + 1) + math.lgamma(d / 2) - math.lgamma(1.5 * d)) / 2 - r
    try: return brentq(f, 1.2, 8.0)
    except ValueError: return float('nan')

def mm_dimension(X):
    """размерность Майрхейма–Мейера причинного интервала: f = R/(N(N−1)) (доля упорядоченных пар), f(d) = Γ(d+1)Γ(d/2)/(4Γ(3d/2));
    в 2D f = 1/4, в 4D f = 1/20. Возвращает (d̂, f); d̂ — единый mm_dim_from_fraction(2f) (r = 2f — доля сравнимых пар)."""
    n = len(X); C = causal(X); f = C.sum() / (n * (n - 1))
    return mm_dim_from_fraction(2 * f), f
