"""МНОГОЧАСТИЧНЫЕ МАРШИ ДВИЖКА 3+1: пара (dense / matrix-free / spin), гелий (scalar / spin), H₂, литий (scalar / spin)."""
import time
import numpy as np
from scipy.special import j1
from goldlab.world.compute import march_backend
from goldlab.world.engine.kernels import _grow_row, _prop_apply, _grow_row_xp, _prop_apply_xp
from goldlab.world.engine.single import has_color


class ManyMixin:
    """Многочастичные марши ExchangeWorld (2 и 3 частицы, с/без ядра, с/без спина)."""

    def pair(self, m1, m2, coupled, kap=1j, blk=256, ref=None, vtx=None, raw=False, backend=None, dtype=None, sparse=True):
        """P×P-пара (свободная/обмен на связях). По умолчанию на GPU использует 100% точный разреженный марш
        `pair_sparse` (Способ 1 §901: без плотной Vm, в 6× быстрее и в 30× меньше памяти, rel_err ~ 3e-7)."""
        xp, _, dt = march_backend(backend, dtype)
        if sparse and xp is not np and (not self._path_order):
            return self.pair_sparse(m1, m2, coupled=coupled, K=0.0, vtx=vtx, src_mode='local',
                                    dtb=0.5, Rmax=5.0, nsh=5, raw=raw, ref=ref, backend=backend, dtype=dtype)
        n = self.n; t = self.t; r = self.r; X = self.X; al = self.al; rho = self.rho; c = self.c; LS = self.LS; Dl = self.Dl
        vtx = m1 * m2 if vtx is None else vtx
        Cb, L, TAU = self._dense_order(); G1 = self._Gm_from(m1, Cb, L, TAU); G2T = self._Gm_from(m2, Cb, L, TAU).T.copy(); del Cb, TAU
        G1 = xp.asarray(G1, dtype=dt); G2T = xp.asarray(G2T, dtype=dt)
        Vm = xp.zeros((n, n), dtype=dt); vals = []; dists = []; tims = []
        for b0 in range(0, n, blk):
            b1 = min(n, b0 + blk); Pblk = G1[b0:b1, :b0] @ Vm[:b0, :] if b0 > 0 else xp.zeros((b1 - b0, n), dtype=dt)
            for x1 in range(b0, b1):
                psi = Pblk[x1 - b0] + (G1[x1, b0:x1] @ Vm[b0:x1, :] if x1 > b0 else 0)
                band = np.nonzero(np.abs(t - t[x1]) < Dl / 2)[0]
                r12 = np.linalg.norm(X[band, 1:] - X[x1, 1:], axis=1); S = np.zeros(len(band), dt)
                if t[x1] < 0.45: S += np.exp(-al * m1 * r[x1]) * np.where(t[band] < 0.45, np.exp(-al * m2 * r[band]), 0)
                lk_ = np.nonzero(L[x1, :] | L[:, x1])[0]; Vm[x1, :] = xp.asarray(S) @ G2T[band, :]
                if coupled: Vm[x1, :] += (LS * 16 * np.pi * vtx * al * 0.5 * c / rho ** 2 * psi[lk_]) @ G2T[lk_, :]
                vals.append(psi[band]); dists.append(r12); tims.append(0.5 * (t[x1] + t[band]))
        vals_cat = xp.concatenate(vals)
        if xp is not np: vals_cat = xp.asnumpy(vals_cat)
        Y, dtb = self.chan(vals_cat, np.concatenate(dists), np.concatenate(tims))
        if raw: return Y, dtb
        return self.read(Y, dtb, ref or (m1 + m2), 'пара %.3f+%.3f%s' % (m1, m2, ' +поле' if coupled else ''), *((0.6, 0.999) if ref else (0.7, 2.0)))

    def pair_mf(self, m1, m2, coupled, ref=None, vtx=None, raw=False, backend=None, dtype=None, mw=None):
        """MATRIX-FREE пара (§766/§847/§895): G1/G2 НЕ хранятся; mw≠None — массивный W/Z обмен с Юкава e^{−mw·r}."""
        xp, _, dt = march_backend(backend, dtype); gpu = xp is not np
        if xp is not np and (not self._path_order):
            return self.pair_sparse(m1, m2, coupled=coupled, K=0.0, vtx=vtx, mw=mw, src_mode='local',
                                    dtb=0.5, Rmax=5.0, nsh=5, raw=raw, ref=ref, backend=backend, dtype=dtype)
        n = self.n; t = self.t; r = self.r; X = np.ascontiguousarray(self.X); al = self.al; rho = self.rho; c = self.c; LS = self.LS; Dl = self.Dl
        vtx = m1 * m2 if vtx is None else vtx
        umax = (t.max() - t.min()) ** 2 + 1; du = umax / 200000
        ug = np.arange(200001) * du; tau = np.sqrt(ug) + 1e-9
        wg1 = np.ascontiguousarray(-m1 * j1(m1 * tau) / (4 * np.pi * tau)); wg2 = np.ascontiguousarray(-m2 * j1(m2 * tau) / (4 * np.pi * tau))
        lw = np.full(len(self.lk), c)
        nbr = [[] for _ in range(n)]
        for x in range(n):
            for e in range(self.ptr[x], self.ptr[x + 1]):
                y = self.lk[e]; nbr[x].append(y); nbr[y].append(x)
        nbr = [np.array(sorted(set(v)), dtype=np.int64) for v in nbr]
        if gpu:
            Xg = xp.asarray(X, dtype=xp.float32); wg1g = xp.asarray(wg1, dtype=dt); wg2g = xp.asarray(wg2, dtype=dt)
            lk_g = xp.asarray(self.lk); lw_g = xp.asarray(lw, dtype=dt)
            from cupyx.scipy.sparse import csr_matrix
            Asp = csr_matrix((lw_g, lk_g, xp.asarray(self.ptr)), shape=(n, n))
            Vm = xp.zeros((n, n), dtype=dt)
        else:
            Vm = np.zeros((n, n), complex)
        vals = []; dists = []; tims = []
        coeff = LS * 16 * np.pi * vtx * al * 0.5 * c / rho ** 2
        for x1 in range(n):
            if gpu:
                psi = _grow_row_xp(Xg, x1, wg1g, du, self.ptr, lk_g, lw_g, xp) @ Vm
            else:
                psi = _grow_row(X, x1, wg1, du, self.ptr, self.lk, lw) @ Vm
            band = np.nonzero(np.abs(t - t[x1]) < Dl / 2)[0]
            r12 = np.linalg.norm(X[band, 1:] - X[x1, 1:], axis=1); S = np.zeros(len(band), dt)
            if t[x1] < 0.45: S += np.exp(-al * m1 * r[x1]) * np.where(t[band] < 0.45, np.exp(-al * m2 * r[band]), 0)
            if gpu:
                source = xp.zeros(n, dtype=dt); source[band] = xp.asarray(S)
                if coupled:
                    lk_ = nbr[x1]
                    if mw is None:
                        source[lk_] += coeff * psi[lk_]
                    else:
                        rlk = xp.linalg.norm(Xg[lk_, 1:] - Xg[x1, 1:], axis=1)
                        source[lk_] += coeff * xp.exp(-mw * rlk) * psi[lk_]
                    sup = np.union1d(band, lk_).astype(np.int64)
                else:
                    sup = band.astype(np.int64)
                Vm[x1, :] = _prop_apply_xp(Xg, sup, source, wg2g, du, Asp, xp)
            else:
                source = np.zeros(n, complex); source[band] = S
                if coupled:
                    lk_ = nbr[x1]
                    if mw is None:
                        source[lk_] += coeff * psi[lk_]
                    else:
                        rlk = np.linalg.norm(X[lk_, 1:] - X[x1, 1:], axis=1)
                        source[lk_] += coeff * np.exp(-mw * rlk) * psi[lk_]
                    sup = np.union1d(band, lk_).astype(np.int64)
                else:
                    sup = band.astype(np.int64)
                Vm[x1, :] = _prop_apply(X, sup, source, wg2, du, self.ptr, self.lk, lw)
            vals.append(psi[band]); dists.append(r12); tims.append(0.5 * (t[x1] + t[band]))
        vals_cat = xp.concatenate(vals)
        if gpu: vals_cat = xp.asnumpy(vals_cat)
        Y, dtb = self.chan(vals_cat, np.concatenate(dists), np.concatenate(tims))
        if raw: return Y, dtb
        return self.read(Y, dtb, ref or (m1 + m2), 'пара mf %.3f+%.3f%s' % (m1, m2, ' +поле' if coupled else ''), *((0.6, 0.999) if ref else (0.7, 2.0)))

    def pair_by_sort(self, sort1, sort2, m1=None, m2=None, alpha_s=0.4, ref=None, backend=None, dtype=None):
        """ПАРА ПО СОРТУ (§802, единый цвет): оба кварка → глюонный обмен (pair_color), иначе EM-пара."""
        from goldlab.world import particle
        if m1 is None: m1 = particle.crystal_mass(sort1)
        if m2 is None: m2 = particle.crystal_mass(sort2)
        if has_color(sort1) and has_color(sort2):
            return self.pair_color(m1, alpha_s=alpha_s, ref=ref, backend=backend, dtype=dtype)
        wp0 = self.pair_mf(m1, m2, False, backend=backend, dtype=dtype)
        wp1 = self.pair_mf(m1, m2, True, ref=wp0, backend=backend, dtype=dtype)
        return wp0, wp1



    def pair_spin(self, m1, m2, coupled=True, pauli=0.0, blk=128, ref=None, vtx=None, htime=False, backend=None, dtype=None, spin_proj=None, source='triplet+', ss=-1.0, U=None):
        """СПИНОВАЯ ПАРА (§842, многокварковый спин G13) — 2 частицы КАЖДЫЙ 2-спинор, P×P БЕЗ ядра."""
        from goldlab.instruments import hinv as Hv
        xp, solve_tri, dt = march_backend(backend, dtype)
        n = self.n; t = self.t; r = self.r; X = self.X; al = self.al; rho = self.rho; c = self.c; LS = self.LS; Dl = self.Dl
        vtx = m1 * m2 if vtx is None else vtx
        Cb, L, TAU = self._dense_order(); G1 = self._Gm_from(m1, Cb, L, TAU); G2 = self._Gm_from(m2, Cb, L, TAU); del Cb, TAU
        G1 = xp.asarray(G1, dtype=dt); G2 = xp.asarray(G2, dtype=dt); eye2 = xp.eye(2, dtype=dt)
        if pauli:
            V = self.UL if U is None else U
            G1_s = self._dress_spinor(G1, xp.asarray(self._spinor_Bm(V, np.zeros(n), pauli), dtype=dt), xp, solve_tri)
            G2_s = self._dress_spinor(G2, xp.asarray(self._spinor_Bm(V, np.zeros(n), pauli), dtype=dt), xp, solve_tri)
        else:
            G1_s = xp.einsum('xy,ab->xayb', G1, eye2); G2_s = xp.einsum('xy,ab->xayb', G2, eye2)
        Vm = xp.zeros((n, 2, n, 2), dtype=dt); vals = []; dists = []; tims = []
        coeff = self._exchange_coeff(vtx); _tm = time.time()
        for b0 in range(0, n, blk):
            b1 = min(n, b0 + blk)
            if b0 > 0:
                Pblk = (G1_s[b0:b1, :, :b0, :].reshape((b1 - b0) * 2, b0 * 2) @ Vm[:b0].reshape(b0 * 2, n * 2)).reshape(b1 - b0, 2, n, 2).transpose(0, 2, 1, 3)
            else:
                Pblk = xp.zeros((b1 - b0, n, 2, 2), dtype=dt)
            for x1 in range(b0, b1):
                if x1 > b0:
                    psi = Pblk[x1 - b0] + (G1_s[x1, :, b0:x1, :].reshape(2, (x1 - b0) * 2) @ Vm[b0:x1].reshape((x1 - b0) * 2, n * 2)).reshape(2, n, 2).transpose(1, 0, 2)
                else:
                    psi = Pblk[x1 - b0]
                band = np.nonzero(np.abs(t - t[x1]) < Dl / 2)[0]
                r12 = np.linalg.norm(X[band, 1:] - X[x1, 1:], axis=1); S = np.zeros(len(band), dt)
                if t[x1] < 0.45: S += np.exp(-al * m1 * r[x1]) * np.where(t[band] < 0.45, np.exp(-al * m2 * r[band]), 0)
                S = xp.asarray(S)
                if source == 'singlet':
                    Vm[x1, 0, :, :] = xp.einsum('b,xsb->xs', S, G2_s[:, :, band, 1], optimize=True)
                    Vm[x1, 1, :, :] = -xp.einsum('b,xsb->xs', S, G2_s[:, :, band, 0], optimize=True)
                else:
                    Vm[x1, 0, :, :] = xp.einsum('b,xsb->xs', S, G2_s[:, :, band, 0], optimize=True)
                if coupled:
                    lk_ = np.nonzero(L[x1, :] | L[:, x1])[0]
                    if len(lk_):
                        if pauli:
                            direct = xp.einsum('lsa,xsla->sxt', psi[lk_], G2_s[:, :, lk_, :], optimize=True)
                            swap = xp.einsum('las,xsla->sxt', psi[lk_], G2_s[:, :, lk_, :], optimize=True)
                        else:
                            direct = xp.einsum('lsz,xl->sxz', psi[lk_], G2[:, lk_], optimize=True)
                            swap = xp.einsum('lzs,xl->sxz', psi[lk_], G2[:, lk_], optimize=True)
                        Vm[x1] += coeff * (direct + ss * swap)
                vals.append(psi[band]); dists.append(r12); tims.append(0.5 * (t[x1] + t[band]))
        _tmarch = time.time() - _tm
        if htime: print('      [тайминг %s %s] пара марш P×P×spin=%.2f с (N=%d)' % (backend, dt.__name__, _tmarch, n), flush=True)
        vals_cat = xp.concatenate(vals)
        if xp is not np: vals_cat = xp.asnumpy(vals_cat)
        dists_cat = np.concatenate(dists); tims_cat = np.concatenate(tims); target = m1 + m2
        def _modes(v):
            Y, dtb = self.chan(v, dists_cat, tims_cat); k0 = int(1.5 / dtb)
            return Hv.pencil(Y[:, k0:-1], dtb, 10)
        if spin_proj == 'all':
            s2 = np.sqrt(2.0)
            chans = {'up': vals_cat[:, 0, :].sum(axis=1),
                     'singlet': (vals_cat[:, 0, 1] - vals_cat[:, 1, 0]) / s2,
                     'triplet0': (vals_cat[:, 0, 1] + vals_cat[:, 1, 0]) / s2,
                     'triplet+': vals_cat[:, 0, 0], 'triplet-': vals_cat[:, 1, 1]}
            return {name: _modes(v) for name, v in chans.items()}
        om, ga, w = _modes(vals_cat[:, 0, :].sum(axis=1))
        ok = (np.abs(om) > 0.5 * target) & (np.abs(om) < 0.999 * target) & (np.abs(ga) < 0.5)
        tag = 'пара спин %.3f+%.3f%s ss=%.1f' % (m1, m2, ' +обмен' if coupled else '', ss)
        if ok.any():
            idx = np.nonzero(ok)[0]; j = idx[np.argmin(np.abs(om[idx]))]
            print('      %s основная мода: ω=%+.3f γ=%+.2f (все: %s)' % (tag, om[j], ga[j], ' '.join('%+.3f/%+.2f' % (o, g_) for o, g_ in zip(om, ga))), flush=True)
            return abs(om[j])
        print('      %s: связанных мод ниже порога нет' % tag, flush=True); return np.nan

    def helium(self, me, Z=2.0, ee=True, blk=256, ref=None, htime=False, vtx_ee=None, U=None, backend=None, dtype=None, sparse=True):
        """2 электрона + ядро Z: e–N фаза из счёта (одетый пропагатор GN), e–e обмен на связях (−).
        На GPU по умолчанию использует точный разрежённый марш `_pair_sparse_core` (§904, без плотной Vm)."""
        from goldlab.instruments import hinv as Hv
        xp, solve_tri, dt = march_backend(backend, dtype); gpu = xp is not np
        n = self.n; t = self.t; r = self.r; X = self.X; al = self.al; rho = self.rho; c = self.c; LS = self.LS; Dl = self.Dl
        Cb, L, TAU = self._dense_order_fast(); G = self._Gm_from(me, Cb, L, TAU); Ls = L | L.T; del Cb, L, TAU
        BN = -2 * me * Z * (self.UL if U is None else U) / rho
        G = xp.asarray(G, dtype=dt); BN = xp.asarray(BN, dtype=dt)
        _ts = time.time(); GN = solve_tri(xp.eye(n, dtype=dt) - G * BN[None, :], G, lower=True); _tsolve = time.time() - _ts
        coeff_ee = vtx_ee if vtx_ee is not None else self._exchange_coeff(me * me, sign=-1.0); _tm = time.time()
        if sparse and gpu and (not self._path_order):
            from goldlab.world.engine.fast import _pair_sparse_core
            vals_cat, dists_cat, tims_cat = _pair_sparse_core(
                X, t, r, GN, GN, Ls, al, rho, c, LS, Dl, me, me, ee, me * me, None, 'local', xp, dt, gpu, coeff_override=coeff_ee)
        else:
            G1 = GN; G2T = GN.T.copy(); Vm = xp.zeros((n, n), dtype=dt); vals = []; dists = []; tims = []
            for b0 in range(0, n, blk):
                b1 = min(n, b0 + blk); Pblk = G1[b0:b1, :b0] @ Vm[:b0, :] if b0 > 0 else xp.zeros((b1 - b0, n), dtype=dt)
                for x1 in range(b0, b1):
                    psi = Pblk[x1 - b0] + (G1[x1, b0:x1] @ Vm[b0:x1, :] if x1 > b0 else 0)
                    band = np.nonzero(np.abs(t - t[x1]) < Dl / 2)[0]
                    r12 = np.linalg.norm(X[band, 1:] - X[x1, 1:], axis=1); S = np.zeros(len(band), dt)
                    if t[x1] < 0.45: S += np.exp(-al * me * r[x1]) * np.where(t[band] < 0.45, np.exp(-al * me * r[band]), 0)
                    lk_ = np.nonzero(Ls[x1])[0]; Vm[x1, :] = xp.asarray(S) @ G2T[band, :]
                    if ee: Vm[x1, :] += (coeff_ee * psi[lk_]) @ G2T[lk_, :]
                    vals.append(psi[band]); dists.append(r12); tims.append(0.5 * (t[x1] + t[band]))
            vals_cat = xp.concatenate(vals)
            if gpu: vals_cat = xp.asnumpy(vals_cat)
            dists_cat = np.concatenate(dists); tims_cat = np.concatenate(tims)
        _tmarch = time.time() - _tm
        if htime: print('      [тайминг %s %s] solve e–N=%.2f с, марш P×P=%.2f с (N=%d)' % (backend, dt.__name__, _tsolve, _tmarch, n), flush=True)
        Y, dtb = self.chan(vals_cat, dists_cat, tims_cat)
        k0 = int(1.5 / dtb); om, ga, w = Hv.pencil(Y[:, k0:-1], dtb, 10); target = 2 * me
        ok = (np.abs(om) > 0.5 * target) & (np.abs(om) < 0.999 * target) & (np.abs(ga) < 0.5)
        tag = 'гелий 2e+ядро%s' % (' +e–e' if ee else ' без e–e')
        if ok.any():
            idx = np.nonzero(ok)[0]; j = idx[np.argmin(np.abs(om[idx]))]
            print('      %s основная мода: ω=%+.3f γ=%+.2f (все: %s)' % (tag, om[j], ga[j], ' '.join('%+.3f/%+.2f' % (o, g_) for o, g_ in zip(om, ga))), flush=True)
            return abs(om[j])
        print('      %s: связанных мод ниже порога нет' % tag, flush=True); return np.nan

    def h2(self, me, Rsep, ee=True, blk=256, htime=False, r_n=1.0, backend=None, dtype=None):
        """МОЛЕКУЛА H₂ — 2 ядра + 2 электрона, марш P×P (§808, G25)."""
        x2 = np.array([Rsep, 0.0, 0.0])
        nuc2 = np.nonzero(np.linalg.norm(self.X[:, 1:] - x2, axis=1) < r_n)[0]
        T = np.ptp(self.X[:, 0]); rho_bar = self.n / (np.pi * 4 / 3 * (self.r.max() ** 3) * T)
        g2 = np.zeros(self.n); g2[nuc2] = rho_bar * T / max(len(nuc2), 1)
        UL2 = self._count_field_at(g2, nuc2, self.LAMG)
        return self.helium(me, Z=1.0, ee=ee, blk=blk, htime=htime, U=self.UL + UL2, backend=backend, dtype=dtype)

    def helium_spin(self, me, Z=2.0, ee=True, pauli=1.0, blk=128, ref=None, htime=False, vtx_ee=None, U=None, backend=None, dtype=None, spin_proj=None, source='triplet+'):
        """СПИНОВЫЙ ГЕЛИЙ (§838–840/§849) — 2 электрона + ядро Z, КАЖДЫЙ электрон 2-спинор."""
        from goldlab.instruments import hinv as Hv
        xp, solve_tri, dt = march_backend(backend, dtype)
        n = self.n; t = self.t; r = self.r; X = self.X; al = self.al; rho = self.rho; c = self.c; LS = self.LS; Dl = self.Dl
        Cb, L, TAU = self._dense_order(); G = self._Gm_from(me, Cb, L, TAU); del Cb, TAU
        V = self.UL if U is None else U; BN = -2 * me * Z * V / rho
        G = xp.asarray(G, dtype=dt); Bm = xp.asarray(self._spinor_Bm(V, BN, pauli), dtype=dt)
        _ts = time.time(); GN_s = self._dress_spinor(G, Bm, xp, solve_tri); _tsolve = time.time() - _ts
        G1_s = GN_s
        Vm = xp.zeros((n, 2, n, 2), dtype=dt)
        Psi_full = xp.zeros((n, 2, n, 2), dtype=dt) if spin_proj == 'antisym' else None
        vals = []; dists = []; tims = []
        coeff_ee = vtx_ee if vtx_ee is not None else self._exchange_coeff(me * me, sign=-1.0); _tm = time.time()
        for b0 in range(0, n, blk):
            b1 = min(n, b0 + blk)
            if b0 > 0:
                Pblk = (G1_s[b0:b1, :, :b0, :].reshape((b1 - b0) * 2, b0 * 2) @ Vm[:b0].reshape(b0 * 2, n * 2)).reshape(b1 - b0, 2, n, 2).transpose(0, 2, 1, 3)
            else:
                Pblk = xp.zeros((b1 - b0, n, 2, 2), dtype=dt)
            for x1 in range(b0, b1):
                if x1 > b0:
                    psi = Pblk[x1 - b0] + (G1_s[x1, :, b0:x1, :].reshape(2, (x1 - b0) * 2) @ Vm[b0:x1].reshape((x1 - b0) * 2, n * 2)).reshape(2, n, 2).transpose(1, 0, 2)
                else:
                    psi = Pblk[x1 - b0]
                band = np.nonzero(np.abs(t - t[x1]) < Dl / 2)[0]
                r12 = np.linalg.norm(X[band, 1:] - X[x1, 1:], axis=1); S = np.zeros(len(band), dt)
                if t[x1] < 0.45: S += np.exp(-al * me * r[x1]) * np.where(t[band] < 0.45, np.exp(-al * me * r[band]), 0)
                lk_ = np.nonzero(L[x1, :] | L[:, x1])[0]
                if source == 'singlet':
                    Vm[x1, 0, :, :] = xp.einsum('b,xsb->xs', xp.asarray(S), G1_s[:, :, band, 1], optimize=True)
                    Vm[x1, 1, :, :] = -xp.einsum('b,xsb->xs', xp.asarray(S), G1_s[:, :, band, 0], optimize=True)
                else:
                    Vm[x1, 0, :, :] = xp.einsum('b,xsb->xs', xp.asarray(S), G1_s[:, :, band, 0], optimize=True)
                if ee: Vm[x1] += coeff_ee * xp.einsum('lsa,xtla->sxt', psi[lk_], G1_s[:, :, lk_, :], optimize=True)
                vals.append(psi[band]); dists.append(r12); tims.append(0.5 * (t[x1] + t[band]))
                if Psi_full is not None: Psi_full[x1, :, band, :] = psi[band]
        _tmarch = time.time() - _tm
        if htime: print('      [тайминг %s %s] dress spinor=%.2f с, марш P×P×spin=%.2f с (N=%d)' % (backend, dt.__name__, _tsolve, _tmarch, n), flush=True)
        vals_cat = xp.concatenate(vals)
        if xp is not np: vals_cat = xp.asnumpy(vals_cat)
        dists_cat = np.concatenate(dists); tims_cat = np.concatenate(tims); target = 2 * me
        def _modes(v):
            Y, dtb = self.chan(v, dists_cat, tims_cat); k0 = int(1.5 / dtb)
            return Hv.pencil(Y[:, k0:-1], dtb, 10)
        if spin_proj == 'all':
            s2 = np.sqrt(2.0)
            chans = {'up': vals_cat[:, 0, :].sum(axis=1),
                     'singlet': (vals_cat[:, 0, 1] - vals_cat[:, 1, 0]) / s2,
                     'triplet0': (vals_cat[:, 0, 1] + vals_cat[:, 1, 0]) / s2,
                     'triplet+': vals_cat[:, 0, 0], 'triplet-': vals_cat[:, 1, 1]}
            return {name: _modes(v) for name, v in chans.items()}
        if spin_proj == 'antisym':
            A = Psi_full - Psi_full.transpose(2, 3, 0, 1)
            if xp is not np: A = xp.asnumpy(A)
            s2 = np.sqrt(2.0); va = {k: [] for k in ('singlet', 'triplet0', 'triplet+', 'triplet-')}; da = []; ta = []
            for x1 in range(n):
                band = np.nonzero(np.abs(t - t[x1]) < Dl / 2)[0]
                Ab = A[x1][:, band, :]
                va['singlet'].append((Ab[0, :, 1] - Ab[1, :, 0]) / s2)
                va['triplet0'].append((Ab[0, :, 1] + Ab[1, :, 0]) / s2)
                va['triplet+'].append(Ab[0, :, 0]); va['triplet-'].append(Ab[1, :, 1])
                da.append(np.linalg.norm(X[band, 1:] - X[x1, 1:], axis=1)); ta.append(0.5 * (t[x1] + t[band]))
            da = np.concatenate(da); ta = np.concatenate(ta)
            def _modes_a(v):
                Y, dtb = self.chan(np.concatenate(v), da, ta); k0 = int(1.5 / dtb)
                return Hv.pencil(Y[:, k0:-1], dtb, 10)
            return {k: _modes_a(v) for k, v in va.items()}
        om, ga, w = _modes(vals_cat[:, 0, :].sum(axis=1))
        ok = (np.abs(om) > 0.5 * target) & (np.abs(om) < 0.999 * target) & (np.abs(ga) < 0.5)
        tag = 'гелий спин 2e+ядро%s pauli=%.2f' % (' +e–e' if ee else ' без e–e', pauli)
        if ok.any():
            idx = np.nonzero(ok)[0]; j = idx[np.argmin(np.abs(om[idx]))]
            print('      %s основная мода: ω=%+.3f γ=%+.2f (все: %s)' % (tag, om[j], ga[j], ' '.join('%+.3f/%+.2f' % (o, g_) for o, g_ in zip(om, ga))), flush=True)
            return abs(om[j])
        print('      %s: связанных мод ниже порога нет' % tag, flush=True); return np.nan


    def lithium(self, me, Z=3.0, ee=True, htime=False, vtx_ee=None, backend=None, dtype=None):
        """ЛИТИЙ 4 тела (§732/§803): 3 электрона + ядро Z, e–N фаза из счёта (одетый GN), e–e обмен попарно (−)."""
        from goldlab.instruments import hinv as Hv
        xp, solve_tri, dt = march_backend(backend, dtype)
        n = self.n; t = self.t; r = self.r; al = self.al; rho = self.rho; c = self.c; LS = self.LS; Dl = self.Dl
        Cb, L, TAU = self._dense_order(); G = self._Gm_from(me, Cb, L, TAU); del Cb, TAU
        BN = -2 * me * Z * self.UL / rho
        G = xp.asarray(G, dtype=dt); BN = xp.asarray(BN, dtype=dt)
        GN = solve_tri(xp.eye(n, dtype=dt) - G * BN[None, :], G, lower=True)
        G1 = GN; G2 = GN; G3 = GN
        Vm = xp.zeros((n, n, n), dtype=dt); coeff_ee = vtx_ee if vtx_ee is not None else self._exchange_coeff(me * me, sign=-1.0)
        nsh = 5; Rmax = 5.0; dtb = 0.5; nb = int(t.max() / dtb) + 1; sh = np.linspace(0, Rmax, nsh + 1)
        Y = np.zeros((nsh, nb), complex); Cnt = np.zeros((nsh, nb)); _tm = time.time()
        for x1 in range(n):
            psi = (G1[x1, :] @ Vm.reshape(n, n * n)).reshape(n, n)
            band = np.nonzero(np.abs(t - t[x1]) < Dl / 2)[0]
            w2 = np.where(t[band] < 0.45, np.exp(-al * me * r[band]), 0) if t[x1] < 0.45 else np.zeros(len(band))
            S = np.exp(-al * me * r[x1]) * np.outer(w2, w2) if t[x1] < 0.45 else np.zeros((len(band), len(band)))
            Vm[x1, :, :] = G2[:, band] @ xp.asarray(S, dtype=dt) @ G3[:, band].T
            if ee:
                lk_ = np.nonzero(L[x1, :] | L[:, x1])[0]
                if len(lk_):
                    Vm[x1, :, :] += coeff_ee * (G2[:, lk_] @ psi[lk_, :] + psi[:, lk_] @ G3[:, lk_].T)
            bb = psi[np.ix_(band, band)]
            if xp is not np: bb = xp.asnumpy(bb)
            rm = (r[x1] + r[band][:, None] + r[band][None, :]) / 3
            tc = (t[x1] + t[band][:, None] + t[band][None, :]) / 3
            bsh = np.digitize(rm, sh) - 1; kb = np.minimum((tc / dtb).astype(int), nb - 1); ok = (bsh >= 0) & (bsh < nsh)
            np.add.at(Y, (bsh[ok], kb[ok]), bb[ok]); np.add.at(Cnt, (bsh[ok], kb[ok]), 1)
        _tmarch = time.time() - _tm
        if htime: print('      [тайминг %s %s] литий марш P³=%.2f с (N=%d)' % (backend, dt.__name__, _tmarch, n), flush=True)
        Yv = Y / np.maximum(Cnt, 1) * (4 / 3 * np.pi * (sh[1:] ** 3 - sh[:-1] ** 3))[:, None]
        k0 = int(1.5 / dtb); om, ga, w = Hv.pencil(Yv[:, k0:-1], dtb, 10); target = 3 * me
        print('      литий все моды: %s' % ' '.join('%+.3f/%+.2f' % (o, g_) for o, g_ in zip(om, ga)), flush=True)
        ok = (np.abs(om) > 0.2 * target) & (np.abs(om) < 0.999 * target) & (np.abs(ga) < 0.5)
        tag = 'литий 3e+ядро%s' % (' +e–e' if ee else ' без e–e')
        if ok.any():
            idx = np.nonzero(ok)[0]; j = idx[np.argmin(np.abs(om[idx]))]
            print('      %s основная мода: ω=%+.3f γ=%+.2f (все: %s)' % (tag, om[j], ga[j], ' '.join('%+.3f/%+.2f' % (o, g_) for o, g_ in zip(om, ga))), flush=True)
            return abs(om[j])
        print('      %s: связанных мод ниже порога нет' % tag, flush=True); return np.nan

    def lithium_spin(self, me, Z=3.0, ee=True, pauli=1.0, ref=None, htime=False, vtx_ee=None, U=None, backend=None, dtype=None):
        """СПИНОВЫЙ ЛИТИЙ (§841, многокварковый спин G13) — 3 электрона + ядро Z, КАЖДЫЙ 2-спинор, марш P³."""
        from goldlab.instruments import hinv as Hv
        xp, solve_tri, dt = march_backend(backend, dtype)
        n = self.n; t = self.t; r = self.r; al = self.al; rho = self.rho; c = self.c; LS = self.LS; Dl = self.Dl
        Cb, L, TAU = self._dense_order(); G = self._Gm_from(me, Cb, L, TAU); del Cb, TAU
        V = self.UL if U is None else U; BN = -2 * me * Z * V / rho
        G = xp.asarray(G, dtype=dt); Bm = xp.asarray(self._spinor_Bm(V, BN, pauli), dtype=dt)
        _ts = time.time(); GN_s = self._dress_spinor(G, Bm, xp, solve_tri); _tsolve = time.time() - _ts
        G1_s = G2_s = G3_s = GN_s
        Vm = xp.zeros((n, 2, n, 2, n, 2), dtype=dt)
        coeff_ee = vtx_ee if vtx_ee is not None else self._exchange_coeff(me * me, sign=-1.0)
        nsh = 5; Rmax = 5.0; dtb = 0.5; nb = int(t.max() / dtb) + 1; sh = np.linspace(0, Rmax, nsh + 1)
        Y = np.zeros((nsh, nb), complex); Cnt = np.zeros((nsh, nb)); _tm = time.time()
        for x1 in range(n):
            if x1 > 0:
                psi = (G1_s[x1, :, :x1, :].reshape(2, 2 * x1) @ Vm[:x1].reshape(2 * x1, 4 * n * n)).reshape(2, n, 2, n, 2).transpose(1, 0, 2, 3, 4)
            else:
                psi = xp.zeros((n, 2, 2, n, 2), dtype=dt)
            band = np.nonzero(np.abs(t - t[x1]) < Dl / 2)[0]
            w2 = np.where(t[band] < 0.45, np.exp(-al * me * r[band]), 0) if t[x1] < 0.45 else np.zeros(len(band))
            S = np.exp(-al * me * r[x1]) * np.outer(w2, w2) if t[x1] < 0.45 else np.zeros((len(band), len(band)))
            S = xp.asarray(S, dtype=dt)
            G2up = G2_s[:, 0, :, 0]; G3up = G3_s[:, 0, :, 0]
            Vm[x1, 0, :, 0, :, 0] = G2up[:, band] @ S @ G3up[:, band].T
            if ee:
                lk_ = np.nonzero(L[x1, :] | L[:, x1])[0]
                if len(lk_):
                    Vm[x1] += coeff_ee * xp.einsum('XSLA,LTAYZ->TXSYZ', G2_s[:, :, lk_, :], psi[lk_], optimize=True)
                    Vm[x1] += coeff_ee * xp.einsum('YZLA,XTSLA->TXSYZ', G3_s[:, :, lk_, :], psi[:, :, :, lk_, :], optimize=True)
            bb = psi[band, 0, 0, :, :][:, band, 0]
            if xp is not np: bb = xp.asnumpy(bb)
            rm = (r[x1] + r[band][:, None] + r[band][None, :]) / 3; tc = (t[x1] + t[band][:, None] + t[band][None, :]) / 3
            bsh = np.digitize(rm, sh) - 1; kb = np.minimum((tc / dtb).astype(int), nb - 1); ok = (bsh >= 0) & (bsh < nsh)
            np.add.at(Y, (bsh[ok], kb[ok]), bb[ok]); np.add.at(Cnt, (bsh[ok], kb[ok]), 1)
        _tmarch = time.time() - _tm
        if htime: print('      [тайминг %s %s] dress spinor=%.2f с, литий марш P³×spin=%.2f с (N=%d)' % (backend, dt.__name__, _tsolve, _tmarch, n), flush=True)
        Yv = Y / np.maximum(Cnt, 1) * (4 / 3 * np.pi * (sh[1:] ** 3 - sh[:-1] ** 3))[:, None]
        k0 = int(1.5 / dtb); om, ga, w = Hv.pencil(Yv[:, k0:-1], dtb, 10); target = 3 * me
        ok = (np.abs(om) > 0.2 * target) & (np.abs(om) < 0.999 * target) & (np.abs(ga) < 0.5)
        tag = 'литий спин 3e+ядро%s pauli=%.2f' % (' +e–e' if ee else ' без e–e', pauli)
        if ok.any():
            idx = np.nonzero(ok)[0]; j = idx[np.argmin(np.abs(om[idx]))]
            print('      %s основная мода: ω=%+.3f γ=%+.2f (все: %s)' % (tag, om[j], ga[j], ' '.join('%+.3f/%+.2f' % (o, g_) for o, g_ in zip(om, ga))), flush=True)
            return abs(om[j])
        print('      %s: связанных мод ниже порога нет' % tag, flush=True); return np.nan



    def pair_bloch(self, m1, m2, K, coupled=True, u=(1.0, 0.0, 0.0), vtx=None, dtb=0.25, Rmax=3.0, blk=256, backend=None, dtype=None, sparse=True):
        """ДВЕ ДВИЖУЩИЕСЯ ЧАСТИЦЫ 3+1 — ТОЧНЫЙ БЛОХОВСКИЙ МАРШ ПОЛНОЙ ОБМЕННОЙ ЛЕСТНИЦЫ (D2 §900).
        На GPU по умолчанию делегирует точному разреженному `pair_sparse` (Способ 1 §901: без Vm, в 6× быстрее)."""
        xp, _, dt = march_backend(backend, dtype)
        if sparse and xp is not np and (not self._path_order):
            return self.pair_sparse(m1, m2, coupled=coupled, K=K, u=u, vtx=vtx, src_mode='cm_pw',
                                    dtb=dtb, Rmax=Rmax, nsh=4, raw=True, backend=backend, dtype=dtype)
        u = np.asarray(u, float); u = u / np.linalg.norm(u)
        n = self.n; t = self.t; X = self.X; al = self.al; rho = self.rho; c = self.c; LS = self.LS; Dl = self.Dl
        vtx = m1 * m2 if vtx is None else vtx; mu = m1 * m2 / (m1 + m2)
        Cb, L, TAU = self._dense_order()
        G1_0 = self._Gm_from(m1, Cb, L, TAU); G2_0 = self._Gm_from(m2, Cb, L, TAU); del Cb, TAU
        proj = (X[:, 1:] @ u).astype(np.float32)
        dx = xp.asarray(proj[:, None] - proj[None, :])
        ph = xp.exp(xp.asarray(-0.5j * K, dtype=dt) * dx)
        G1 = xp.asarray(G1_0, dtype=dt) * ph
        G2T = (xp.asarray(G2_0, dtype=dt) * ph).T.copy()
        del ph, dx
        Vm = xp.zeros((n, n), dtype=dt); vals = []; dists = []; tims = []
        coeff = LS * 16 * np.pi * vtx * al * 0.5 * c / rho ** 2
        for b0 in range(0, n, blk):
            b1 = min(n, b0 + blk)
            Pblk = G1[b0:b1, :b0] @ Vm[:b0, :] if b0 > 0 else xp.zeros((b1 - b0, n), dtype=dt)
            for x1 in range(b0, b1):
                psi = Pblk[x1 - b0] + (G1[x1, b0:x1] @ Vm[b0:x1, :] if x1 > b0 else 0)
                band = np.nonzero(np.abs(t - t[x1]) < Dl / 2)[0]
                r12 = np.linalg.norm(X[band, 1:] - X[x1, 1:], axis=1)
                S = np.zeros(len(band), dt)
                if t[x1] < 0.45:
                    S = np.where(t[band] < 0.45, np.exp(-al * mu * r12), 0.0).astype(dt)
                lk_ = np.nonzero(L[x1, :] | L[:, x1])[0]
                Vm[x1, :] = xp.asarray(S) @ G2T[band, :]
                if coupled and len(lk_):
                    Vm[x1, :] += (xp.asarray(coeff, dtype=dt) * psi[lk_]) @ G2T[lk_, :]
                vals.append(psi[band]); dists.append(r12); tims.append(0.5 * (t[x1] + t[band]))
        vals_cat = xp.concatenate(vals)
        if xp is not np: vals_cat = xp.asnumpy(vals_cat)
        return self.chan(vals_cat, np.concatenate(dists), np.concatenate(tims), nsh=4, Rmax=Rmax, dtb=dtb)
