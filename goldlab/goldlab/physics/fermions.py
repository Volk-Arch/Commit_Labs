"""ФЕРМИОНЫ 1+1 С МОНЕТОЙ — известная физика, вставленная руками: частица со спином — блуждание по световым нитям с «монетой»
[[cos θ, −i sin θ], [−i sin θ, cos θ]], масса и правило нитей заданы. Фермион из самого мира — world.threads (биты тени + оператор на нитях)."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching
from goldlab.instruments import spectra as Ob

def threads(X, side, cap=1.6, big=1e3):
    """нить вправо (side = +1) или влево (−1): событие → «позже»-событие с Δx·side > 0, Δt < cap; цена — собственное время."""
    n = len(X); t, x = X[:, 0], X[:, 1]; rows, cols, vals = [], [], []
    for i in range(n):
        j0 = np.searchsorted(t, t[i] + 1e-9); j1 = np.searchsorted(t, t[i] + cap)
        js = np.arange(j0, j1); dx = x[js] - x[i]; dt = t[js] - t[i]; ok = (dx * side > 1e-9) & (dt > np.abs(dx) + 1e-12); js = js[ok]
        rows += [i] * len(js); cols += list(js); vals += list(np.sqrt(dt[ok] ** 2 - dx[ok] ** 2) + 1e-3 * dt[ok] + 1.0)
    rows += list(range(n)); cols += list(range(n, 2 * n)); vals += [big] * n
    r, c = min_weight_full_bipartite_matching(coo_matrix((vals, (rows, cols)), shape=(n, 2 * n)).tocsr())
    nxt = -np.ones(n, int); nxt[r] = c; nxt[nxt >= n] = -1; return nxt

class Walk:
    def __init__(self, w, cap=1.6):
        X = w.X; self.w = w; t = X[:, 0]; n = w.n; self.R = threads(X, +1, cap); self.L = threads(X, -1, cap)
        self.pR = -np.ones(n, int); self.pR[self.R[self.R >= 0]] = np.nonzero(self.R >= 0)[0]
        self.pL = -np.ones(n, int); self.pL[self.L[self.L >= 0]] = np.nonzero(self.L >= 0)[0]
        dR = np.where(self.pR >= 0, t - t[np.maximum(self.pR, 0)], np.nan); dL = np.where(self.pL >= 0, t - t[np.maximum(self.pL, 0)], np.nan)
        both = np.c_[dR, dL]; cnt = np.sum(~np.isnan(both), 1); med = np.nanmedian(both)
        self.dtb = np.where(cnt > 0, np.nansum(np.nan_to_num(both), 1) / np.maximum(cnt, 1), med)
        sR = X[self.R[self.R >= 0]] - X[self.R >= 0]; sL = X[self.L[self.L >= 0]] - X[self.L >= 0]
        self.c = 0.5 * (np.mean(sR[:, 1] / sR[:, 0]) - np.mean(sL[:, 1] / sL[:, 0]))
        inner = np.abs(t) + np.abs(X[:, 1]) < 0.8 * np.abs(t).max()
        self.full = float((inner & (self.R >= 0) & (self.L >= 0) & (self.pR >= 0) & (self.pL >= 0)).sum() / inner.sum())
    def phases(self, Vint):
        X = self.w.X; out = []
        for nx in (self.R, self.L):
            p = np.ones(self.w.n, complex); ok = nx >= 0; p[ok] = np.exp(-1j * Vint(X[ok, 0], X[ok, 1], X[nx[ok], 0], X[nx[ok], 1])); out.append(p)
        return out
    def run(self, m, fR, fL, ph=None):
        n = self.w.n; aR = fR.astype(complex).copy(); aL = fL.astype(complex).copy(); leak = 0.0
        pR, pL = ph if ph is not None else (np.ones(n), np.ones(n)); c = np.cos(m * self.dtb); s = np.sin(m * self.dtb)
        for z in range(n):
            bR = c[z] * aR[z] - 1j * s[z] * aL[z]; bL = -1j * s[z] * aR[z] + c[z] * aL[z]
            if self.R[z] >= 0: aR[self.R[z]] += bR * pR[z]
            else: leak += abs(bR) ** 2
            if self.L[z] >= 0: aL[self.L[z]] += bL * pL[z]
            else: leak += abs(bL) ** 2
        return aR, aL, leak

def step_integral(V, k=8):
    """∫V(x(t)) dt по прямому шагу (Гаусс–Лежандр)."""
    gx, gw = np.polynomial.legendre.leggauss(k)
    def f(t0, x0, t1, x1):
        tot = 0
        for g, wg in zip(gx, gw):
            q = 0.5 * (g + 1); tot = tot + 0.5 * wg * V(x0 + q * (x1 - x0))
        return tot * (t1 - t0)
    return f

def readout(w, ts, L, xmax=9.0):
    t, x = w.t, w.x; sel = (t > ts + 2) & (t < L - 4) & (np.abs(x) < xmax); kk = np.round(t[sel], 6); tu, inv = np.unique(kk, return_inverse=True)
    def proj(h, aR, aL):
        s = np.zeros(len(tu), complex); np.add.at(s, inv, (h * (aR + aL))[sel]); return s
    return sel, tu, proj

def energies(tu, s, lo, hi, thr=0.1, npts=2601):
    """уровни ветви частицы (вращение e^{−iEt}) в полосе [lo, hi]."""
    om = np.linspace(lo, hi, npts); S = Ob.spectrum(tu, s, -om); S = S / max(S.max(), 1e-300); return Ob.peaks(om, S, thr)

def dirac_orbitals(Vfun, c, m=1.0, nlev=3, N=512, Lg=64.0, locmax=40.0):
    """непрерывный Дирак H = −i c σ_z ∂x + m σ_x + V (спектральная производная): уровни частицы и формы (u + v)."""
    xg = (np.arange(N) - N / 2) * (Lg / N); h = Lg / N; kf = 2 * np.pi * np.fft.fftfreq(N, d=h)
    D = np.real_if_close(np.fft.ifft(1j * kf[:, None] * np.fft.fft(np.eye(N), axis=0), axis=0)); V = np.diag(Vfun(xg))
    ev, vec = np.linalg.eigh(np.block([[-1j * c * D + V, m * np.eye(N)], [m * np.eye(N), 1j * c * D + V]]))
    loc = lambda i: (np.abs(vec[:N, i]) ** 2 + np.abs(vec[N:, i]) ** 2) @ xg ** 2
    idx = [i for i in np.argsort(ev) if ev[i] > 0 and loc(i) < locmax][:nlev]; shapes, dens = [], []
    for i in idx:
        f = vec[:N, i] + vec[N:, i]; f = np.real(f * np.exp(-1j * np.angle(f[np.argmax(np.abs(f))]))); shapes.append(f / np.abs(f).max())
        dens.append((np.abs(vec[:N, i]) ** 2 + np.abs(vec[N:, i]) ** 2) / h)
    return xg, ev[idx], shapes, dens, vec[:, idx]

def crystal_orbitals(w, phi, levels, t0, t1, xmax=10.0):
    """орбитали из отклика φ: для каждого естественного значения x кристалла — МНК по частотам уровней (обе ветви) + медленная часть.
    Плотность — |ψ_R(x)|² + |ψ_R(−x)|² (чётность Дирака: ψ_L(x) = ±ψ_R(−x)); набор x кристалла симметричен."""
    t, x = w.t, w.x; win = (t > t0) & (t < t1); xc = np.unique(np.round(x[win & (np.abs(x) < xmax)], 6)); amp = np.zeros((len(levels), len(xc)), complex)
    for k, xv in enumerate(xc):
        s = win & (np.abs(x - xv) < 1e-6); tt = t[s]
        if len(tt) < 6: continue
        A = np.c_[np.exp(1j * np.outer(tt, levels)), np.exp(-1j * np.outer(tt, levels)), np.ones_like(tt), tt]
        amp[:, k] = np.linalg.lstsq(A, phi[s], rcond=None)[0][:len(levels)]
    return xc, amp

def helium_order(w, e2=0.2, Z=2.0, m=1.0, log=print):
    from goldlab.instruments import field as Fl
    from goldlab.world import propagator as Pr
    t, x, X = w.t, w.x, w.X; L = max(np.abs(t).max(), np.abs(x).max()); ts = -L + 10; be = e2 / 2; out = {}
    UN = lambda s: Z * e2 / 2 * np.abs(s); xg, Ec, _, dens, vec = dirac_orbitals(UN, 1.0, m, nlev=2, N=512, Lg=60, locmax=40); N = len(xg); h = xg[1] - xg[0]
    Kx = lambda a: -be * np.abs(a[:, None] - a[None])
    rc0, rc1 = (d / np.trapezoid(d, xg) for d in dens); Tc = (np.conj(vec[:N, 0]) * vec[:N, 1] + np.conj(vec[N:, 0]) * vec[N:, 1]) / h
    Jc = float(rc0 @ Kx(xg) @ rc1 * h * h); Kc = float(np.real(Tc @ Kx(xg) @ np.conj(Tc)) * h * h); J00c = float(rc0 @ Kx(xg) @ rc0 * h * h)
    hc = []
    for i, rr in ((0, rc1), (1, rc0)):
        Ue = np.trapezoid(rr[None] * -be * np.abs(xg[:, None] - xg[None]), xg, axis=1)
        hc.append(dirac_orbitals(lambda s: UN(s) + np.interp(s, xg, Ue), 1.0, m, nlev=2, N=512, Lg=60, locmax=40)[1][i])
    UfN, dUN, _, (_, _, FN) = Fl.order_field11(w, 1.0, Z * e2, (ts, L - 4)); log(f'ядро: наклон {FN:.4f}')
    gs = lambda s: (1 + s) * np.exp(-s * s / 2); gs1 = lambda s: s * np.exp(-s * s / 8); om = np.linspace(m - 0.1, m + 1.0, 2201); sel = (t > ts + 1.5) & (t < L - 8) & (np.abs(x) < 8)
    def run(Uf, dU, src, thr):
        phi = Pr.corner_respond_general(X, Uf, dU, m, 4.0, np.where(np.abs(t - ts) < 0.45, src(x), 0), 1, 0.0)
        S = Ob.spectrum(t[sel], src(x[sel]) * phi[sel], om); S /= S.max(); return phi, sorted(Ob.peaks(om, S, thr)), S
    near = lambda pk, E: min(pk, key=lambda z: abs(z[0] - E))[0]
    phi, pk, S0 = run(UfN, dUN, gs, 0.03); E0, E1 = near(pk, Ec[0]), near(pk, Ec[1]); log(f'уровни в поле ядра {E0:.4f} {E1:.4f}')
    xc, amp = crystal_orbitals(w, phi, [e for e, _ in pk], ts + 1.5, L - 4); i0, i1 = [e for e, _ in pk].index(E0), [e for e, _ in pk].index(E1)
    tr = lambda f: float(np.trapezoid(f, xc)); wq = np.gradient(xc)
    def dn(ps): r = np.abs(ps) ** 2 + np.abs(ps[::-1]) ** 2; return r / tr(r), np.sqrt(tr(r))
    (r0, n0), (r1, n1) = dn(amp[i0]), dn(amp[i1]); fid = [tr(np.sqrt(r * np.interp(xc, xg, rc))) for r, rc in ((r0, rc0), (r1, rc1))]
    a0, a1 = amp[i0] / n0, amp[i1] / n1; T = (np.conj(a0) * a1 - np.conj(a0[::-1]) * a1[::-1]) * wq
    J = float((r0 * wq) @ Kx(xc) @ (r1 * wq)); K = float(np.real(T @ Kx(xc) @ np.conj(T))); J00 = float((r0 * wq) @ Kx(xc) @ (r0 * wq))
    log(f'орбитали: совпадение {fid[0]:.4f} {fid[1]:.4f}; J {J:+.4f} K {K:+.4f} J00 {J00:+.4f}'); Eh = []; cs = []; spec = [S0]
    for lev, ro, src, thr, Eexp in ((0, r1, gs, 0.03, hc[0]), (1, r0, gs1, 0.02, hc[1])):
        Uc, dUc, c, _ = Fl.order_cloud11(w, lambda s, ro=ro: np.interp(s, xc, ro, left=0, right=0), e2, ts)
        _, pk2, S2 = run(lambda a, b, Uc=Uc: UfN(a, b) + Uc(a, b), dUN + dUc, src, thr); Eh.append(near(pk2, Eexp)); cs.append(c); spec.append(S2)
        log(f'уровень {lev} в поле облака {1 - lev}: {Eh[-1]:.4f} (непр. {Eexp:.4f}), сила облака {c:.4f}')
    return dict(Ec=Ec, E=(E0, E1), FN=FN, fid=fid, J=J, K=K, J00=J00, Jc=Jc, Kc=Kc, J00c=J00c, Eh=Eh, hc=hc, cs=cs, om=om, spec=spec)
