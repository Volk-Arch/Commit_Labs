"""РЕШЁТКА СЧЁТА 3+1 ИЗ ЯДРА — один движок для рождения пар (§491, `pairs31_schw`) и рассеяния (§492, `scatter31_order`).
Три цепочки ядра (тень каждой оси в окне), замкнутые в кольца; места — тройки точек осей; у всех нитей одной оси счёт общий — это названное приближение
(как для движения в 3+1, §365, §385): на срезе «как есть» счёт у каждой нити свой, производные по осям не переставляются и закона Швингера нет (§491).
Оператор порядка в импульсах счёта: H = Σ_a Γ_a·k_a + β·m (+ поток Φ вдоль x: k_x → k_x + Φ/n_x), m — на всех местах или только на глубоких (тень места в круге r/τ).
  mul(v, Φ) — H·v для многих векторов сразу; step, window — ряд Чебышёва (world/mir.py); free — точный свободный шаг при ровной массе (E² = m² + k² у производной по счёту точный);
  packet, potential, moments — пакет выше щели, поле мишени по мировым местам, средние импульс и место."""
import math
import numpy as np
from goldlab.world import core
from goldlab.world.threads import gammas
from goldlab.world.mir import cheb, c_exp, c_win
from goldlab.world.threads import order_op
try:
    import os
    if os.environ.get('NOGPU'): raise ImportError
    import cupy as xp; GPU = True
except Exception:
    xp = np; GPU = False
asnp = (lambda a: xp.asnumpy(a)) if GPU else (lambda a: a)

def ring(n, r):
    """n событий цепочки ядра подряд: мировые места и тени."""
    x, s = core.numbers(0.0, n / (2 * r / 5 ** .5) + 4, -r, r); o = np.argsort(x); return x[o][:n], s[o][:n]

def switch(r, Rc, w=6.0):
    """гладкое обрезание: 1 при r < Rc − w, 0 при r > Rc."""
    return np.where(r < Rc - w, 1.0, np.where(r > Rc, 0.0, np.cos(np.pi / 2 * (r - Rc + w) / w) ** 2))

class Lattice:
    """кольца nx × ny × nz событий; масса на всех местах (kind = 'все') или на глубоких."""
    def __init__(self, nx, ny, nz, mass, kind='все', rho=1.0):
        self.shape = (nx, ny, nz); self.N = nx * ny * nz; r = core.r_for_density(rho, 4); ax = [ring(n, r) for n in self.shape]; self.xw = [a[0] for a in ax]
        self.abar = float(np.mean([(x[-1] - x[0]) / (len(x) - 1) for x in self.xw]))
        s2 = ax[0][1][:, None, None] ** 2 + ax[1][1][None, :, None] ** 2 + ax[2][1][None, None, :] ** 2; self.deep = s2 <= (r / core.TAU) ** 2
        m = np.full(self.shape, float(mass)) if kind == 'все' else np.where(self.deep, float(mass), 0.0); self.mmax = float(np.abs(m).max()); self.m = float(mass)
        self.k = [xp.asarray(2 * np.pi * np.fft.fftfreq(n)) for n in self.shape]; self.R = math.pi * math.sqrt(3) + self.mmax + 1e-6; self.m3 = xp.asarray(m)[..., None]
        G = gammas(4); self.gp = [[int(np.argmax(np.abs(g[c]))) for c in range(4)] for g in G]; self.gc = [[complex(g[c, self.gp[a][c]]) for c in range(4)] for a, g in enumerate(G)]   # Γ — по одному числу в строке
        kx, ky, kz = self.k[0][:, None, None], self.k[1][None, :, None], self.k[2][None, None, :]
        self.eps = xp.sqrt(kx * kx + ky * ky + kz * kz + self.m * self.m)[..., None]; self.kk = (kx[..., None], ky[..., None], kz[..., None]); self.gm = []
        for g in G: p = np.argmax(np.abs(g), 1); self.gm.append((xp.asarray(p), xp.asarray(g[np.arange(4), p])[None, None, None, :]))
        self.c = tuple(n // 2 for n in self.shape)
    # ---- оператор и ряд Чебышёва (много векторов: v[nx, ny, nz, 4, векторы]) ----
    def mul(self, v, phi=0.0):
        """H(Φ)·v"""
        f = xp.fft.fftn(v, axes=(0, 1, 2)); kx = ((self.k[0] + phi / self.shape[0] + np.pi) % (2 * np.pi) - np.pi)[:, None, None, None]; ky = self.k[1][None, :, None, None]; kz = self.k[2][None, None, :, None]; g = xp.empty_like(f)
        for c in range(4): g[:, :, :, c, :] = (self.gc[0][c] * kx) * f[:, :, :, self.gp[0][c], :] + (self.gc[1][c] * ky) * f[:, :, :, self.gp[1][c], :] + (self.gc[2][c] * kz) * f[:, :, :, self.gp[2][c], :]
        out = xp.fft.ifftn(g, axes=(0, 1, 2))
        for c in range(4): out[:, :, :, c, :] += (self.gc[3][c] * self.m3) * v[:, :, :, self.gp[3][c], :]
        return out
    def step(self, v, phi, dt=0.25): return cheb(lambda u: self.mul(u, phi), self.R, c_exp(self.R, dt), v)
    def window(self, v, a, b, phi=0.0, deg=600): return cheb(lambda u: self.mul(u, phi), self.R, c_win(self.R, a, b, deg), v)
    # ---- одна частица при ровной массе (ψ[nx, ny, nz, 4]) ----
    def G(self, a, v): p, c = self.gm[a]; return v[..., p] * c
    def Hk(self, f): return self.G(0, f) * self.kk[0] + self.G(1, f) * self.kk[1] + self.G(2, f) * self.kk[2] + self.m * self.G(3, f)
    def free(self, psi, dt):
        f = xp.fft.fftn(psi, axes=(0, 1, 2)); f = xp.cos(self.eps * dt) * f - 1j * xp.sin(self.eps * dt) / self.eps * self.Hk(f); return xp.fft.ifftn(f, axes=(0, 1, 2))
    def packet(self, x0, b, p0, sigma, spin=0):
        """пакет выше щели: центр (x0, b, 0) от мишени в шагах счёта, импульс p0 вдоль x, |ψ|² шириной σ по каждой оси; spin = 0 — спин вверх по z, 2 — вниз (Σ_z = ½σ_z⊗1)"""
        d = [xp.asarray((np.arange(n) - c + n // 2) % n - n // 2, dtype=float) for n, c in zip(self.shape, self.c)]
        g = xp.exp(-((d[0][:, None, None] - x0) ** 2 + (d[1][None, :, None] - b) ** 2 + d[2][None, None, :] ** 2) / (4 * sigma ** 2) + 1j * p0 * d[0][:, None, None])
        psi = xp.zeros(self.shape + (4,), complex); psi[..., spin] = g; f = xp.fft.fftn(psi, axes=(0, 1, 2)); f = 0.5 * (f + self.Hk(f) / self.eps); psi = xp.fft.ifftn(f, axes=(0, 1, 2)); return psi / xp.linalg.norm(psi)
    def potential(self, alpha, a=1.0, Rc=None, ideal=False):
        """U = α·ā/√(r² + a²) по мировым местам (знак задаётся снаружи), обрезано на R_c шагов счёта; ideal — места ровно через ā (для проверки: сколько вносит неровность цепочки)"""
        X = [(np.arange(len(x)) - c) * self.abar if ideal else x - x[c] for x, c in zip(self.xw, self.c)]; r = np.sqrt(X[0][:, None, None] ** 2 + X[1][None, :, None] ** 2 + X[2][None, None, :] ** 2); Rc = (min(self.shape) // 2 - 2) if Rc is None else Rc
        return xp.asarray(alpha * self.abar / np.sqrt(r * r + a * a) * switch(r / self.abar, Rc))[..., None], Rc
    def moments(self, psi):
        """(средний импульс (3), доля отрицательных энергий, средние места (3) от мишени в шагах счёта)"""
        f = xp.fft.fftn(psi, axes=(0, 1, 2)); w = (xp.abs(f) ** 2).sum(-1); W = float(w.sum()); p = [float((w * k[..., 0]).sum()) / W for k in self.kk]
        neg = float((xp.abs(0.5 * (f - self.Hk(f) / self.eps)) ** 2).sum()) / W; rho = (xp.abs(psi) ** 2).sum(-1); R = float(rho.sum()); pos = []
        for ax, (n, c) in enumerate(zip(self.shape, self.c)):
            d = xp.asarray((np.arange(n) - c + n // 2) % n - n // 2, dtype=float); pos.append(float((rho.sum(tuple(i for i in range(3) if i != ax)) * d).sum()) / R)
        return p, neg, pos



# ---------- срез t = 0 с окном-шаром: оператор по нитям «равные прочие координаты» при трёх правилах счёта (§489) ----------
import scipy.sparse as _sp
def threads_by(X, a):
    oth = [b for b in range(X.shape[1]) if b != a]; key = {}
    for i, v in enumerate(np.round(X[:, oth], 9)): key.setdefault(tuple(v), []).append(i)
    return [np.array(sorted(g, key=lambda i: X[i, a])) for g in key.values() if len(g) > 1]
def op_global(X, mass, cube_alpha=None):
    """D_a — синк по ГЛОБАЛЬНОМУ номеру значения координаты в алфавите оси (общий счёт у всех нитей оси)"""
    G = gammas(4); d = 4; N = len(X); H = _sp.csr_matrix((N * d, N * d), dtype=complex); Ds = []
    for a in range(3):
        alph = np.unique(np.round(X[:, a], 9)); n = np.searchsorted(alph, np.round(X[:, a], 9)); r, c, v = [], [], []
        for g in threads_by(X, a):
            i, j = np.meshgrid(g, g, indexing='ij'); ok = i != j; dn = n[i[ok]] - n[j[ok]]
            r.append(i[ok]); c.append(j[ok]); v.append((-1.0) ** dn / dn)
        D = _sp.csr_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), shape=(N, N)); Ds.append(D)
        H = H + _sp.kron(1j * D, _sp.csr_matrix(G[a]))
    H = H + _sp.kron(_sp.diags(np.full(N, mass)), _sp.csr_matrix(G[3])); return ((H + H.conj().T) / 2).tocsr(), Ds
def op_seq(X, mass):
    Ds = []
    for a in range(3):
        r, c, v = [], [], []
        for g in threads_by(X, a):
            i, j = np.meshgrid(np.arange(len(g)), np.arange(len(g)), indexing='ij'); ok = i != j
            r.append(g[i[ok]]); c.append(g[j[ok]]); v.append((-1.0) ** (i[ok] - j[ok]) / (i[ok] - j[ok]))
        Ds.append(_sp.csr_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), shape=(len(X), len(X))))
    return order_op(X, [0, 1, 2], np.full(len(X), mass)), Ds
def op_resc(X, mass):
    """свой счёт у нити, но шаг нити — в единицах общего счёта оси: D_a × (событий нити / шагов алфавита на её длине)"""
    G = gammas(4); N = len(X); H = _sp.csr_matrix((N * 4, N * 4), dtype=complex); Ds = []
    for a in range(3):
        alph = np.unique(np.round(X[:, a], 9)); n = np.searchsorted(alph, np.round(X[:, a], 9)); r, c, v = [], [], []
        for g in threads_by(X, a):
            rho = (len(g) - 1) / max(1, n[g[-1]] - n[g[0]]); i, j = np.meshgrid(np.arange(len(g)), np.arange(len(g)), indexing='ij'); ok = i != j
            r.append(g[i[ok]]); c.append(g[j[ok]]); v.append(rho * (-1.0) ** (i[ok] - j[ok]) / (i[ok] - j[ok]))
        D = _sp.csr_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), shape=(N, N)); Ds.append(D); H = H + _sp.kron(1j * D, _sp.csr_matrix(G[a]))
    H = H + _sp.kron(_sp.diags(np.full(N, mass)), _sp.csr_matrix(G[3])); return ((H + H.conj().T) / 2).tocsr(), Ds
