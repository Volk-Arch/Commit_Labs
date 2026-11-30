"""3D-ОБЪЁМЫ И ПАКЕТНЫЕ ЧИТАТЕЛИ ДЛЯ ПОКАЗОВ НА КРИСТАЛЛЕ (G23):
общие функции срез-кадров |ψ|² по окнам времени (кристалл 4D → регулярная 3D-сетка для show3d)
и пакетные наблюдаемые (экран, видность полос, совпадения ХОМ)."""
import math
import numpy as np


def frames_from_crystal(X, phi, ts, dt_win, bounds, shape):
    """Упаковать 4D-поле phi(t, x, y, z) на событиях кристалла X в последовательность 3D-кадров |phi|²
    на регулярной сетке shape=(Nx, Ny, Nz) в окне bounds=[(x0,x1),(y0,y1),(z0,z1)].
    Использует сглаженное биннинг-накопление по вокселям (быстро на десятках тысяч событий, без O(N^2) griddata)."""
    t = X[:, 0]; xyz = X[:, 1:]
    if phi.ndim == 2:
        dens = (np.abs(phi) ** 2).sum(1)
    else:
        dens = np.abs(phi) ** 2
    Nx, Ny, Nz = shape
    (x0, x1), (y0, y1), (z0, z1) = bounds
    dx = (x1 - x0) / Nx; dy = (y1 - y0) / Ny; dz = (z1 - z0) / Nz
    ix = np.floor((xyz[:, 0] - x0) / dx).astype(np.int32)
    iy = np.floor((xyz[:, 1] - y0) / dy).astype(np.int32)
    iz = np.floor((xyz[:, 2] - z0) / dz).astype(np.int32)
    inb = (ix >= 0) & (ix < Nx) & (iy >= 0) & (iy < Ny) & (iz >= 0) & (iz < Nz)
    frames = []
    for tc in ts:
        m = inb & (np.abs(t - tc) <= dt_win)
        vol = np.zeros((Nx, Ny, Nz), np.float64)
        cnt = np.zeros((Nx, Ny, Nz), np.float64)
        if m.any():
            np.add.at(vol, (ix[m], iy[m], iz[m]), dens[m])
            np.add.at(cnt, (ix[m], iy[m], iz[m]), 1.0)
            vol = np.where(cnt > 0, vol / np.maximum(cnt, 1.0), 0.0)
        frames.append(vol.astype(np.float32))
    return np.array(frames, dtype=np.float32)


def kirchhoff_ref(x, ys, zD, d, w, hgt, k0, s_par, open_=(1, 1), nk=9):
    """Эталон дифракции Кирхгофа I(x) от щелей ширины w, высоты hgt, центров ±d/2 на расстоянии zD,
    усреднённый по гауссовому спектру пакета вдоль пучка (ширина 1/(2 s_par))."""
    ks = k0 + np.linspace(-2, 2, nk) / (2 * s_par)
    wk = np.exp(-0.5 * ((ks - k0) * 2 * s_par) ** 2); wk /= wk.sum()
    ax = np.arange(-w / 2, w / 2 + 1e-9, 0.5); ay = np.arange(-hgt / 2, hgt / 2 + 1e-9, 0.5)
    out = np.zeros(len(x))
    cen = [c for c, o in zip((-d / 2, d / 2), open_) if o]
    for k, wt in zip(ks, wk):
        for yy in ys:
            A = np.zeros(len(x), complex)
            for c in cen:
                px = (c + ax)[:, None, None]; py = ay[None, :, None]
                r = np.sqrt((x[None, None, :] - px) ** 2 + (yy - py) ** 2 + zD ** 2)
                A += (np.exp(1j * k * r) / r * (1 + zD / r) / 2).sum((0, 1))
            out += wt * np.abs(A) ** 2
    return out


def fringe_visibility(x, I, dx):
    """Видность полос: нормированная фурье-гармоника по целому периоду |x| ≤ dx (вес cos²):
    для чистого I(x) = 1 + V·cos(2πx/dx) интеграл ∫_{-dx}^{dx} cos²(πx/2dx)·cos(2πx/dx)dx = ½·dx = ½·∫cos² ⇒ коэффициент 2.
    При ненулевой огибающей (как одна щель) на конечном окне клипируется лишь для отчёта — лучше делить на огибающую."""
    w = np.where(np.abs(x) <= dx, np.cos(np.pi * x / (2 * dx)) ** 2, 0.0)
    denom = (I * w).sum()
    return float(2 * abs((I * w * np.exp(2j * np.pi * x / dx)).sum()) / denom) if denom > 0 else 0.0


def interference_visibility(I, I_env, x, dx):
    """Честная видность интерференции (по Энглерту V ≤ 1 строго):
    I(x) = I_L(x) + I_R(x) + 2·Re(A_L* A_R) → выделяем интерференционный контраст R(x) = I(x) / I_env(x),
    где I_env = |A_L|² + |A_R|² — некогерентная огибающая; V = (max − min)/(max + min) на центральном периоде |x| ≤ 0.6·dx.
    Для чистой некогерентной суммы (θ=π) R(x) ≡ 1 ⇒ V = 0; для идеальных полос R ∈ [0, 2] ⇒ V = 1."""
    m = (np.abs(x) <= 0.6 * dx) & (I_env > 0.1 * I_env.max())
    if not m.any(): return 0.0
    R = I[m] / I_env[m]
    mx, mn = float(R.max()), float(R.min())
    return (mx - mn) / (mx + mn) if (mx + mn) > 0 else 0.0


def hom_probs(uA, uB, xv, sign):
    """Вероятности P(обе слева), P(обе справа), P(совпадение: по одной) для ψ = uA⊗uB + sign·uB⊗uA (sign=0 — различимые)."""
    L, R = xv < 0, xv >= 0
    if sign == 0:
        a, b = np.abs(uA) ** 2, np.abs(uB) ** 2; nA, nB = a.sum(), b.sum()
        pLL = a[L].sum() * b[L].sum(); pRR = a[R].sum() * b[R].sum()
        return float(pLL / nA / nB), float(pRR / nA / nB), float(1 - (pLL + pRR) / nA / nB)
    def blk(P, Q):
        aa = (np.abs(uA[P]) ** 2).sum() * (np.abs(uB[Q]) ** 2).sum() + (np.abs(uB[P]) ** 2).sum() * (np.abs(uA[Q]) ** 2).sum()
        cr = 2 * sign * (np.vdot(uB[P], uA[P]) * np.vdot(uA[Q], uB[Q])).real
        return aa + cr
    tot = blk(np.ones_like(L), np.ones_like(L))
    return float(blk(L, L) / tot), float(blk(R, R) / tot), float((blk(L, R) + blk(R, L)) / tot)
