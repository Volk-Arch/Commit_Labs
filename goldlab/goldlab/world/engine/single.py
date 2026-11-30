"""ОДНОЧАСТИЧНАЯ ДИНАМИКА НА ДВИЖКЕ 3+1: скалярный и спинорный марши, свободный пакет, канон уровня."""
import math
import numpy as np
from scipy.special import j1
from goldlab.world.compute import march_backend
from goldlab.world.engine.kernels import SX, SY, SZ, _sweep


def spin_of(sort):
    """Спин из сорта (§761): фермионы — 1/2 (pauli=1), бозоны γ/D и пустой пробник — 0."""
    from goldlab.world import particle
    if sort in ('', particle.LIGHT, particle.DARK): return 0.0
    return 1.0


def has_color(sort):
    """Цвет из сорта (§761): кварки u/c/t/d/s/b — цветные, лептоны/бозоны — бесцветные."""
    return sort in ('u', 'c', 't', 'd', 's', 'b')


class SingleMixin:
    """Одночастичные марши ExchangeWorld (скаляр, спин Паули, свободный пакет, самосогласованный уровень)."""

    def _single_mf(self, m, coupled, ref=None, U=None, raw=False, pauli=0.0):
        """Matrix-free марш одной частицы (§733): phi[x]=Σ_{y≺x} −m·j1(mτ̂)/(4πτ̂)·src[y] + c·Σ_{y⋖x} src[y]."""
        if pauli: return self._single_spin(m, coupled, ref, self.UL if U is None else U, raw, pauli)
        n = self.n; t = self.t; r = self.r; X = self.X; al = self.al; c = self.c; ptr = self.ptr; lk = self.lk
        V = self.UL if U is None else U
        src = np.where(t < 0.45, np.exp(-al * m * r), 0).astype(complex); phi = np.zeros(n, complex)
        for x in range(n):
            dt = t[x] - t[:x]; dx2 = ((X[x, 1:] - X[:x, 1:]) ** 2).sum(1); u = dt * dt - dx2
            ok = (dt > 0) & (u > 1e-12); tau = np.sqrt(u[ok])
            w = -m * j1(m * tau) / (4 * np.pi * np.maximum(tau, 1e-12))
            lk_x = lk[ptr[x]:ptr[x + 1]]
            if coupled:
                a = (w * np.exp(-0.5j * (V[x] + V[:x][ok]) * dt[ok]) * src[:x][ok]).sum()
                a += c * (np.exp(-0.5j * (V[x] + V[lk_x]) * (t[x] - t[lk_x])) * src[lk_x]).sum()
            else:
                a = (w * src[:x][ok]).sum() + c * src[lk_x].sum()
            phi[x] = a
        if raw: return phi
        Y, dtb = self.chan(phi, r, t)
        return self.read(Y, dtb, ref or m, 'одна μ=%.3f%s' % (m, ' +поле' if coupled else ''), *((0.6, 0.999) if ref else (0.7, 2.0)))

    def _single_spin(self, m, coupled, ref, V, raw, pauli):
        """СПИН НА ДВИЖКЕ (§735): канонический член Паули σ·∇U поверх фазового поля, matrix-free O(N)."""
        n = self.n; t = self.t; r = self.r; X = self.X; al = self.al; c = self.c; ptr = self.ptr; lk = self.lk
        rh = X[:, 1:] / np.maximum(r, 1e-9)[:, None]
        sr = rh[:, 0, None, None] * SX + rh[:, 1, None, None] * SY + rh[:, 2, None, None] * SZ
        nb = 30; rb = np.linspace(0, r.max(), nb + 1); ib = np.clip(np.digitize(r, rb) - 1, 0, nb - 1)
        rc = 0.5 * (rb[:-1] + rb[1:])
        Vb = np.array([V[ib == k].mean() if (ib == k).any() else np.nan for k in range(nb)])
        gok = ~np.isnan(Vb); Vb = np.interp(rc, rc[gok], Vb[gok])
        dUdr = np.interp(r, rc, np.gradient(Vb, rc))
        Bm = pauli * 1j * dUdr[:, None, None] * sr
        kick = np.where(t < 0.45, np.exp(-al * m * r), 0)
        src = np.zeros((n, 2), complex); src[t < 0.45, 0] = kick[t < 0.45]
        phi = np.zeros((n, 2), complex)
        for x in range(n):
            dt = t[x] - t[:x]; dx2 = ((X[x, 1:] - X[:x, 1:]) ** 2).sum(1); u = dt * dt - dx2
            ok = (dt > 0) & (u > 1e-12); tau = np.sqrt(u[ok])
            w = -m * j1(m * tau) / (4 * np.pi * np.maximum(tau, 1e-12))
            lk_x = lk[ptr[x]:ptr[x + 1]]
            if coupled:
                ph = np.exp(-0.5j * (V[x] + V[:x][ok]) * dt[ok])
                a = (w[:, None] * ph[:, None] * src[:x][ok]).sum(0)
                a += c * (np.exp(-0.5j * (V[x] + V[lk_x]) * (t[x] - t[lk_x]))[:, None] * src[lk_x]).sum(0)
            else:
                a = (w[:, None] * src[:x][ok]).sum(0) + c * src[lk_x].sum(0)
            phi[x] = a
            src[x] += Bm[x] @ phi[x]
        if raw: return phi
        Y, dtb = self.chan(phi[:, 0], r, t)
        return self.read(Y, dtb, ref or m, 'одна μ=%.3f спин' % m, *((0.6, 0.999) if ref else (0.7, 2.0)))


    def _spinor_Bm(self, V, B, pauli):
        """REUSABLE одно-частичная спинорная вставка (§838): Bm = B·eye + pauli·i·U'(r)·(σ·r̂). Возвращает (n,2,2)."""
        r = self.r; X = self.X
        rh = X[:, 1:] / np.maximum(r, 1e-9)[:, None]
        sr = rh[:, 0, None, None] * SX + rh[:, 1, None, None] * SY + rh[:, 2, None, None] * SZ
        nb = 30; rb = np.linspace(0, r.max(), nb + 1); ib = np.clip(np.digitize(r, rb) - 1, 0, nb - 1)
        rc = 0.5 * (rb[:-1] + rb[1:])
        Vb = np.array([V[ib == k].mean() if (ib == k).any() else np.nan for k in range(nb)])
        gok = ~np.isnan(Vb); Vb = np.interp(rc, rc[gok], Vb[gok])
        dUdr = np.interp(r, rc, np.gradient(Vb, rc))
        return B[:, None, None] * np.eye(2, dtype=complex)[None] + pauli * 1j * dUdr[:, None, None] * sr

    def _dress_spinor(self, G, Bm, xp=None, solve_tri=None):
        """REUSABLE спинорный одетый пропагатор (§838/§839): GN_s = (I − G·Bm)⁻¹·G, блочный (n,2,n,2)."""
        if xp is None: xp = np
        if solve_tri is None:
            from scipy.linalg import solve_triangular as solve_tri
        n = G.shape[0]; dt = G.dtype; eye2 = xp.eye(2, dtype=dt)
        GB = xp.einsum('xy,ysa->xysa', G, Bm)
        M = xp.eye(2 * n, dtype=dt) - GB.transpose(0, 2, 1, 3).reshape(2 * n, 2 * n)
        RHS = (G[:, :, None, None] * eye2[None, None, :, :]).transpose(0, 2, 1, 3).reshape(2 * n, 2 * n)
        return solve_tri(M, RHS, lower=True).reshape(n, 2, n, 2)

    def _single_spin_dense(self, m, coupled, ref, U, raw, pauli, backend=None, dtype=None):
        """СПИН НА СЧЁТНОМ/ИЗОГНУТОМ ПОРЯДКЕ (§735/§837/§843): 2-компонентный спинорный марш с dense G."""
        xp, _, dt = march_backend(backend, dtype)
        n = self.n; t = self.t; r = self.r; al = self.al; rho = self.rho
        V = self.UL if U is None else U; B = -2 * m * V / rho if coupled else np.zeros(n)
        G = xp.asarray(self.Gm(m), dtype=dt); Bm = xp.asarray(self._spinor_Bm(V, B, pauli), dtype=dt)
        src_t = np.abs(t - t.max() / 2) < 0.45 if self._path_order else t < 0.45
        kick = np.where(src_t, np.exp(-al * m * r), 0)
        src = xp.zeros((n, 2), dtype=dt); src[src_t, 0] = xp.asarray(kick[src_t], dtype=dt)
        phi = xp.zeros((n, 2), dtype=dt)
        for x in range(n):
            phi[x] = G[x, :x] @ src[:x]; src[x] += Bm[x] @ phi[x]
        if xp is not np: phi = xp.asnumpy(phi)
        if raw: return phi
        Y, dtb = self.chan(phi[:, 0], r, t)
        return self.read(Y, dtb, ref or m, 'одна μ=%.3f спин (счётный)' % m, *((0.6, 0.999) if ref else (0.7, 2.0)))

    def spinor_free(self, m, p0, x0=None, sigma=2.0, hel=+1, strip=0.0):
        """СВОБОДНЫЙ СПИНОРНЫЙ ПАКЕТ С ИНЕРЦИЕЙ (консолидация C5/G13 §832)."""
        n = self.n; t = self.t; X = self.X; c = self.c; ptr = self.ptr; lk = self.lk
        p0 = np.asarray(p0, float); pn = np.linalg.norm(p0)
        ph = p0 / pn if pn > 1e-9 else np.array([0.0, 0.0, 1.0])
        th = math.acos(max(-1.0, min(1.0, ph[2]))); fa = math.atan2(ph[1], ph[0])
        if hel >= 0: spin = np.array([math.cos(th / 2), np.exp(1j * fa) * math.sin(th / 2)], complex)
        else: spin = np.array([-np.exp(-1j * fa) * math.sin(th / 2), math.cos(th / 2)], complex)
        x0 = np.zeros(3) if x0 is None else np.asarray(x0, float)
        g = np.exp(-((X[:, 1:] - x0) ** 2).sum(1) / (4 * sigma ** 2))
        phase = np.exp(1j * (X[:, 1:] @ p0))
        omega = math.sqrt(pn * pn + m * m)
        if strip > 0: early = t < strip; drive = np.exp(-1j * omega * t)
        else: early = np.diff(ptr) == 0; drive = np.ones(n)
        src = np.zeros((n, 2), complex)
        src[early, 0] = (g * phase * drive)[early] * spin[0]; src[early, 1] = (g * phase * drive)[early] * spin[1]
        phi = np.zeros((n, 2), complex)
        for x in range(n):
            dt = t[x] - t[:x]; dx2 = ((X[x, 1:] - X[:x, 1:]) ** 2).sum(1); u = dt * dt - dx2
            ok = (dt > 0) & (u > 1e-12); tau = np.sqrt(u[ok])
            w = -m * j1(m * tau) / (4 * np.pi * np.maximum(tau, 1e-12))
            lk_x = lk[ptr[x]:ptr[x + 1]]
            phi[x] = (w[:, None] * src[:x][ok]).sum(0) + c * src[lk_x].sum(0)
        return phi

    def spinor_moments(self, phi, tlo=None, thi=None):
        """(⟨x⟩(3), ⟨Σ⟩(3)) спинорного поля в окне [tlo,thi]."""
        t = self.t; msk = np.ones(self.n, bool)
        if tlo is not None: msk &= t >= tlo
        if thi is not None: msk &= t < thi
        rho = (np.abs(phi) ** 2).sum(1) * msk; R = rho.sum()
        if R < 1e-30: return np.zeros(3), np.zeros(3)
        pos = np.array([(rho * self.X[:, j]).sum() / R for j in (1, 2, 3)])
        spin = np.array([np.real(np.einsum('xa,ab,xb->', phi[msk].conj(), S, phi[msk])) / R for S in (SX, SY, SZ)])
        return pos, spin


    def level(self, m, pauli=0.0, U=None, E0=None, nsh=6, R=None, H=None):
        """КАНОН атома из порядка (§33–39, §738): самосогласованная вставка b=−(2EU−U²)/ρ, неподвижная точка ω(E)=E."""
        from goldlab.instruments import hinv as Hv
        from goldlab.instruments.hinv import _fixed_point
        n = self.n; t = self.t; r = self.r; X = self.X; rho = self.rho; c = self.c; ptr = self.ptr; lk = self.lk
        V = self.UL if U is None else U
        umax = t.max() ** 2 + 1; du = umax / 200000; ug = np.arange(200001) * du; tau = np.sqrt(ug) + 1e-9
        wg = -m * j1(m * tau) / (4 * np.pi * tau)
        Rmax = r.max() if R is None else R; Hh = t.max() if H is None else H
        shells = np.linspace(0, Rmax, nsh + 1); sh = np.digitize(r, shells) - 1
        ed = np.arange(1.5, Hh - 0.3 + 1e-9, 0.5); kb = np.digitize(t, ed) - 1
        sv = (4 / 3 * np.pi * (shells[1:] ** 3 - shells[:-1] ** 3))
        def read(phi):
            Y = []
            for cc in range(nsh):
                ok = (sh == cc) & (kb >= 0) & (kb < len(ed) - 1); cnt = np.bincount(kb[ok], minlength=len(ed) - 1)
                v = (np.bincount(kb[ok], phi[ok].real, minlength=len(ed) - 1) + 1j * np.bincount(kb[ok], phi[ok].imag, minlength=len(ed) - 1)) / np.maximum(cnt, 1)
                Y.append(v * sv[cc])
            return Hv.level(np.array(Y), 0.5, 0.05, m)[0]
        lw = np.full(ptr[-1], c)
        f2 = np.zeros((n, 2), complex); f2[np.diff(ptr) == 0, 0] = 1.0
        eye2 = np.eye(2)
        if pauli:
            rh = X[:, 1:] / np.maximum(r, 1e-9)[:, None]
            sr = rh[:, 0, None, None] * SX + rh[:, 1, None, None] * SY + rh[:, 2, None, None] * SZ
            nb = 30; rb = np.linspace(0, r.max(), nb + 1); ib = np.clip(np.digitize(r, rb) - 1, 0, nb - 1); rc = 0.5 * (rb[:-1] + rb[1:])
            Vb = np.array([V[ib == k].mean() if (ib == k).any() else np.nan for k in range(nb)]); gok = ~np.isnan(Vb); Vb = np.interp(rc, rc[gok], Vb[gok])
            dUdr = np.interp(r, rc, np.gradient(Vb, rc))
            def omega(E):
                b = -(2 * E * V - V * V) / rho
                Bm = np.ascontiguousarray(b[:, None, None] * eye2[None] + pauli * 1j * dUdr[:, None, None] * sr)
                return read(_sweep(X, ptr, lk, lw, ug, wg, du, f2, Bm)[:, 0])
        else:
            def omega(E):
                b = -(2 * E * V - V * V) / rho
                Bm = np.ascontiguousarray(b[:, None, None] * eye2[None])
                return read(_sweep(X, ptr, lk, lw, ug, wg, du, f2, Bm)[:, 0])
        return _fixed_point(omega, E0 or 0.85 * m, tol=3e-4, it=6)

    def single(self, m, coupled, ref=None, U=None, raw=False, pauli=0.0, backend=None, dtype=None):
        """1 частица массы m в поле V (self.UL ядра или внешнее U). Плоский координатный мир → matrix-free _single_mf."""
        if not self._path_order and not self.TAU_COUNT: return self._single_mf(m, coupled, ref, U, raw, pauli)
        if pauli: return self._single_spin_dense(m, coupled, ref, U, raw, pauli, backend, dtype)
        xp, _, dt = march_backend(backend, dtype)
        n = self.n; t = self.t; r = self.r; al = self.al; rho = self.rho
        V = self.UL if U is None else U; B = -2 * m * V / rho if coupled else np.zeros(n)
        G = xp.asarray(self.Gm(m), dtype=dt); B = xp.asarray(B, dtype=dt)
        src_t = np.abs(t - t.max() / 2) < 0.45 if self._path_order else t < 0.45
        src = xp.asarray(np.where(src_t, np.exp(-al * m * r), 0), dtype=dt); phi = xp.zeros(n, dtype=dt)
        for x in range(n): phi[x] = G[x, :x] @ src[:x]; src[x] += B[x] * phi[x]
        if xp is not np: phi = xp.asnumpy(phi)
        if raw: return phi
        Y, dtb = self.chan(phi, r, t)
        return self.read(Y, dtb, ref or m, 'одна μ=%.3f%s' % (m, ' +поле' if coupled else ''), *((0.6, 0.999) if ref else (0.7, 2.0)))

    def single_by_sort(self, sort, m=None, coupled=None, ref=None, raw=False):
        """СПИН/ЦВЕТ ИЗ СОРТА (§761): фермион → спин (Паули), кварк → цвет (single_color), бозон/свет → скаляр."""
        from goldlab.world import particle
        if m is None: m = particle.crystal_mass(sort)
        if coupled is None: coupled = self.field
        if has_color(sort):
            return self.single_color(m, raw=raw)
        return self.single(m, coupled, ref=ref, raw=raw, pauli=spin_of(sort))
