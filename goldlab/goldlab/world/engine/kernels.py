"""ВЫЧИСЛИТЕЛЬНЫЕ ЯДРА ДВИЖКА 3+1: numba-проходы и векторные/GPU примитивы марша.
Содержит только чистую математику пропагатора и матриц Паули — без логики опытов и без импортов приборов."""
import numpy as np
import numba

SX = np.array([[0, 1], [1, 0]], complex)
SY = np.array([[0, -1j], [1j, 0]])
SZ = np.array([[1, 0], [0, -1]], complex)


@numba.njit(parallel=True)
def _acc(X, x, src, ug, wg, du):
    """внутренность: Σ по всем сравнимым y ≺ x веса Бесселя (таблица по τ²)."""
    a0r = 0.0; a0i = 0.0; a1r = 0.0; a1i = 0.0
    for y in numba.prange(x):
        dt = X[x, 0] - X[y, 0]
        if dt <= 0: continue
        u = dt * dt - (X[x, 1] - X[y, 1]) ** 2 - (X[x, 2] - X[y, 2]) ** 2 - (X[x, 3] - X[y, 3]) ** 2
        if u <= 0: continue
        f = u / du; i = int(f)
        if i >= len(wg) - 1: w = wg[-1]
        else: w = wg[i] + (f - i) * (wg[i + 1] - wg[i])
        a0r += w * src[y, 0].real; a0i += w * src[y, 0].imag; a1r += w * src[y, 1].real; a1i += w * src[y, 1].imag
    return a0r, a0i, a1r, a1i


@numba.njit
def _sweep(X, ptr, lk, lw, ug, wg, du, f, Bm):
    """марш по порядку: φ(x) = Σ край (связи) + Σ внутренность; затем вставка в источник x (масса уже в весе)."""
    n = X.shape[0]; phi = np.zeros((n, 2), np.complex128); src = f.copy()
    for x in range(n):
        a0r, a0i, a1r, a1i = _acc(X, x, src, ug, wg, du); a0 = complex(a0r, a0i); a1 = complex(a1r, a1i)
        for e in range(ptr[x], ptr[x + 1]):
            y = lk[e]; a0 += lw[e] * src[y, 0]; a1 += lw[e] * src[y, 1]
        phi[x, 0] = a0; phi[x, 1] = a1
        src[x, 0] += Bm[x, 0, 0] * a0 + Bm[x, 0, 1] * a1; src[x, 1] += Bm[x, 1, 0] * a0 + Bm[x, 1, 1] * a1
    return phi


@numba.njit(parallel=True)
def _count_sweep(X, nuc, gn, kg, du, al, rho):
    """Счётное поле matrix-free/numba (§765): U(x)=−α/ρ·Σ_{y≺x, y∈ядра} g(y)·ΛJ₁(Λτ)/τ, ядро — таблица по τ².
    Сумма по МАЛОЙ трубке ядра (не N²), память O(N); тот же паттерн таблицы/интерполяции, что _acc/_sweep."""
    n = X.shape[0]; U = np.zeros(n); nn = len(nuc)
    for x in numba.prange(n):
        s = 0.0
        for k in range(nn):
            y = nuc[k]
            dt = X[x, 0] - X[y, 0]
            if dt <= 0: continue
            u = dt * dt - (X[x, 1] - X[y, 1]) ** 2 - (X[x, 2] - X[y, 2]) ** 2 - (X[x, 3] - X[y, 3]) ** 2
            if u <= 1e-12: continue
            f = u / du; i = int(f)
            if i >= len(kg) - 1: w = kg[-1]
            else: w = kg[i] + (f - i) * (kg[i + 1] - kg[i])
            s += gn[k] * w
        U[x] = -al / rho * s
    return U


@numba.njit(parallel=True)
def _prop_apply(X, sup, source, wg, du, ptr, lk, lw):
    """Matrix-free применение пропагатора G к источнику (§766): out(x)=Σ_{y≺x} wg(τ²)·source[y]+Σ_{y⋖x} lw·source[y].
    G — функция интервала, по таблице на лету (паттерн _acc), N²-матрица G НЕ хранится. Внутренность — только по
    НОСИТЕЛЮ источника sup (band+связи, мало), не по всем y: O(N·|sup|). Память O(N)."""
    n = X.shape[0]; out = np.zeros(n, np.complex128); ns = len(sup)
    for x in numba.prange(n):
        a = 0.0j
        for k in range(ns):
            y = sup[k]
            dt = X[x, 0] - X[y, 0]
            if dt <= 0: continue
            u = dt * dt - (X[x, 1] - X[y, 1]) ** 2 - (X[x, 2] - X[y, 2]) ** 2 - (X[x, 3] - X[y, 3]) ** 2
            if u <= 0: continue
            f = u / du; i = int(f)
            w = wg[-1] if i >= len(wg) - 1 else wg[i] + (f - i) * (wg[i + 1] - wg[i])
            a += w * source[y]
        for e in range(ptr[x], ptr[x + 1]):
            a += lw[e] * source[lk[e]]
        out[x] = a
    return out


@numba.njit
def _grow_row(X, x1, wg, du, ptr, lk, lw):
    """Matrix-free СТРОКА пропагатора G[x1,:] (§766): вес по таблице интервала для y1≺x1 + связи.
    Одна строка O(N), N²-матрица G НЕ хранится; произведение row@Vm идёт через BLAS (быстро)."""
    n = X.shape[0]; row = np.zeros(n, np.complex128)
    for y in range(x1):
        dt = X[x1, 0] - X[y, 0]
        if dt <= 0: continue
        u = dt * dt - (X[x1, 1] - X[y, 1]) ** 2 - (X[x1, 2] - X[y, 2]) ** 2 - (X[x1, 3] - X[y, 3]) ** 2
        if u <= 0: continue
        f = u / du; i = int(f)
        row[y] = wg[-1] if i >= len(wg) - 1 else wg[i] + (f - i) * (wg[i + 1] - wg[i])
    for e in range(ptr[x1], ptr[x1 + 1]):
        row[lk[e]] += lw[e]
    return row


def _wtab_xp(u, wg, du, xp):
    """вес Бесселя по таблице интервала (векторно, xp=numpy/cupy, §847): w=u/du интерполяция, u≤0→0, хвост→wg[-1]."""
    f = u / du; i = xp.floor(f).astype(xp.int64); im = xp.clip(i, 0, len(wg) - 2)
    w = wg[im] + (f - im) * (wg[im + 1] - wg[im])
    w = xp.where(i >= len(wg) - 1, wg[-1], w)
    return xp.where(u > 0, w, 0.0)


def _grow_row_xp(X, x1, wg, du, ptr, lk, lw, xp):
    """GPU/векторный аналог _grow_row (§847): строка G[x1,:] по таблице интервала + связи, O(N) без N²-матрицы."""
    dt = X[x1, 0] - X[:, 0]; dx2 = ((X[x1, 1:] - X[:, 1:]) ** 2).sum(1); u = dt * dt - dx2
    row = xp.where((dt > 0) & (u > 0), _wtab_xp(u, wg, du, xp), 0.0).astype(wg.dtype)
    e = xp.arange(ptr[x1], ptr[x1 + 1]); row[lk[e]] += lw[e]
    return row


def _prop_apply_xp(X, sup, source, wg, du, Asp, xp):
    """GPU/векторный аналог _prop_apply (§847): out(x)=Σ_{y∈sup} w(τ²)·source[y] + связи (Asp sparse @ source)."""
    dt = X[:, 0, None] - X[sup, 0][None, :]
    dx2 = ((X[:, 1:][:, :, None] - X[sup, 1:].T[None, :, :]) ** 2).sum(1); u = dt * dt - dx2
    w = xp.where((dt > 0) & (u > 0), _wtab_xp(u, wg, du, xp), 0.0).astype(wg.dtype)
    return w @ source[sup] + Asp @ source
