"""КАЛИБРОВОЧНЫЕ СЕКТОРА ДВИЖКА 3+1: цвет (SU(3)/YM/море/струна/кварки) и слабое (массивный W/Z обмен)."""
import math
import numpy as np
from goldlab.world.engine.single import has_color


def gluon_vtx(m, alpha_s, CF=4.0 / 3):
    """ЕДИНАЯ глюонная вершина (§802): цветной обмен = C_F·α_s·m² (замена EM me·mp·α)."""
    return CF * alpha_s * m * m


class GaugeMixin:
    """Цветные, YM и слабые расширения ExchangeWorld."""

    def ym_field(self, beta=None, nsweep=80, seed=7, sea=False, m=0.1, nup=400, backend=None, dtype=None):
        """ДИНАМИЧЕСКОЕ YM-поле на связях кристалла из САМОДЕЙСТВИЯ (§753/§787, physics/ymcrystal)."""
        from goldlab.physics import ymcrystal as YC
        g = YC.crystal_graph(self.X, self.rho)
        if beta is None: beta, _, _ = YC.beta_from_geometry()
        if sea:
            Uu, self._sea_diag = YC.sea_metropolis(g, beta, m, nup=nup, seed=seed, nsweep=nsweep, backend=backend, dtype=dtype)
        else:
            Uu = YC.heatbath(g, beta, nsweep, seed, backend=backend, dtype=dtype); self._sea_diag = None
        return Uu, g, beta

    def static_potential(self, beta=0.2, nsweep=10, nconf=3, nhit=0, seed0=7, backend=None, dtype=None):
        """СТАТИЧЕСКИЙ ПОТЕНЦИАЛ V(R) / СТРУНА на кристалле (§790–795, C3)."""
        from goldlab.physics import ymcrystal as YC
        xp, _ = YC._ym_backend(backend, dtype, fast='cpu')
        Vs = []; Ns = []; Rmid = None; nsrc = 0; P = 0.0
        for c in range(nconf):
            Uu, g, b = self.ym_field(beta=beta, nsweep=nsweep, seed=seed0 + c, backend=backend, dtype=dtype)
            P += float(YC.plaquette(Uu, g['D'], xp).mean())
            Uu_mh = YC.multihit_links(g, Uu, b, nhit=nhit, xp=xp) if nhit > 0 else Uu
            Rm, Vc, Nc, nsrc = YC.static_potential(g, Uu_mh, self.X, seed=2 + c)
            if Rmid is None: Rmid = Rm
            Vs.append(Vc); Ns.append(Nc)
        V = np.mean(Vs, axis=0); N = np.sum(Ns, axis=0); P /= nconf
        Verr = np.std(Vs, axis=0) / np.sqrt(nconf) if nconf > 1 else np.zeros_like(V)
        sig = float('nan'); elus = float('nan'); sig_err = float('nan')
        if len(Rmid) >= 3:
            Amat = np.stack([np.ones_like(Rmid), Rmid, -1.0 / Rmid], 1)
            w = 1.0 / np.maximum(Verr, 1e-4) if nconf > 1 else np.ones_like(V)
            cc = np.linalg.lstsq(Amat * w[:, None], V * w, rcond=None)[0]; sig = float(cc[1]); elus = float(cc[2])
            if nconf > 1:
                sj = [float(np.linalg.lstsq(Amat * w[:, None], np.mean([Vs[k] for k in range(nconf) if k != i], axis=0) * w, rcond=None)[0][1]) for i in range(nconf)]
                sig_err = float(np.sqrt((nconf - 1) * np.var(sj)))
        rise = float(V[-1] - V[0]) if len(V) >= 2 else float('nan')
        return dict(R=Rmid, V=V, Verr=Verr, N=N, sigma=sig, sigma_err=sig_err, e=elus, rise=rise, nsrc=nsrc, plaquette=P)

    def single_color(self, m, h6=None, kc=0.05, raw=False, Ulink=None, eidx=None):
        """ЦВЕТНОЙ МАРШ (§752/§753, G4/C3) — неабелев перенос по связям (nonab или динамическое YM-поле)."""
        from goldlab.physics import nonab as NB
        from goldlab.instruments.so10 import gammas, spin_rep, chiral_P
        from scipy.linalg import expm
        n = self.n; X = self.X; t = self.t; rho = self.rho; c = self.c; ptr = self.ptr; lk = self.lk
        Gm, _ = gammas(6); Pp, Pm = chiral_P(Gm)
        e0 = np.zeros(8, complex); e0[0] = 1
        B = Pm if np.linalg.norm(Pm.conj().T @ e0) > 0.99 else Pp
        fock = [int(np.argmax(np.abs(B[:, j]))) for j in range(4)]; lep = fock.index(0)
        B = B[:, [j for j in range(4) if j != lep] + [lep]]; Nc = 4
        h6 = NB.make_h6(k=kc, l=kc * 0.8, a=1.5) if h6 is None else h6
        A4 = np.zeros((n, 4, Nc, Nc), complex); F4 = np.zeros((n, Nc, Nc), complex)
        for z in range(n):
            A6 = NB.conn_n(h6, X[z], 6)
            for mu in range(4): A4[z, mu] = B.conj().T @ spin_rep(A6[mu], Gm) @ B
            F4[z] = B.conj().T @ spin_rep(NB.curv_n(h6, X[z], 6, 0, 1), Gm) @ B
        Phi = np.zeros((Nc * n, Nc * n), complex)
        for x in range(n):
            for e in range(ptr[x], ptr[x + 1]):
                y = lk[e]
                if Ulink is not None:
                    U4 = np.eye(Nc, dtype=complex); U4[:3, :3] = Ulink[eidx[(int(y), int(x))]]
                else:
                    dX = X[x] - X[y]; Abar = 0.5 * (A4[x] + A4[y])
                    U4 = expm(-sum(Abar[mu] * dX[mu] for mu in range(4)))
                Phi[Nc * x:Nc * x + Nc, Nc * y:Nc * y + Nc] = c * U4.T
        Bz = np.zeros((Nc * n, Nc * n), complex)
        for z in range(n): Bz[Nc * z:Nc * z + Nc, Nc * z:Nc * z + Nc] = (-(m * m * np.eye(Nc) - F4[z]) / rho).T
        K = np.linalg.solve((np.eye(Nc * n) - Phi @ Bz).T, Phi.T).T
        iD = 1j * (K - K.conj().T); lam, V = np.linalg.eigh(iD); pos = lam > 0
        W = (V[:, pos] * lam[pos]) @ V[:, pos].conj().T
        if raw: return W, F4
        t0 = t.min() + 1.0; col = np.array([1, 1j, 0, 0]) / np.sqrt(2)
        A0 = A4[np.argmin(np.abs(t - t0))]
        f = np.zeros(Nc * n, complex)
        for z in np.nonzero(np.abs(t - t0) < 0.45)[0]:
            f[Nc * z:Nc * z + Nc] = math.exp(-self.al * m * self.r[z]) * (expm(-sum(A0[mu] * (X[z, mu] - (t0 if mu == 0 else 0)) for mu in range(4))) @ col)
        psi = (W.T @ f).reshape(n, Nc); out = []
        for s in (1.5, 3.0, 4.5):
            S = np.nonzero(np.abs(t - (t0 + s)) < 0.5)[0]
            if not len(S): out.append((np.nan, np.nan)); continue
            P = (np.abs(psi[S]) ** 2).sum(1); Fn = F4[S] / np.maximum(np.abs(F4[S]).max(axis=(1, 2)), 1e-12)[:, None, None]
            q = np.einsum('za,zab,zb->z', psi[S].conj(), Fn, psi[S]).imag
            out.append(((P * X[S, 1]).sum() / P.sum(), q.sum() / P.sum()))
        return np.array(out)

    def pair_color(self, mq, alpha_s=0.4, CF=4.0 / 3, raw=False, ref=None, backend=None, dtype=None):
        """ЦВЕТНОЙ ПАРНЫЙ МАРШ (§797, G4/C3) — кварконий q-q̄: глюонная вершина на каноническом pair_mf."""
        vtx = gluon_vtx(mq, alpha_s, CF) / self.al
        wp0 = self.pair_mf(mq, mq, False, backend=backend, dtype=dtype)
        wp1 = self.pair_mf(mq, mq, True, ref=wp0, vtx=vtx, backend=backend, dtype=dtype)
        return wp0, wp1

    def pair_weak(self, m, mw, gw, ref=None, backend=None, dtype=None):
        """СЛАБЫЙ ПАРНЫЙ МАРШ — МАССИВНЫЙ W/Z ОБМЕН (G15, §895): Юкава e^{−mw·r} на каноническом pair_mf."""
        vtx = gw * gw * m * m / self.al
        wp0 = self.pair_mf(m, m, False, backend=backend, dtype=dtype)
        wp1 = self.pair_mf(m, m, True, ref=wp0, vtx=vtx, mw=mw, backend=backend, dtype=dtype)
        return wp0, wp1


    def pair_weak_chiral(self, m, mw, gw, chirality='LL', chiral_mix=0.0, raw=False, backend=None, dtype=None):
        """ПОЛНЫЙ КИРАЛЬНЫЙ V−A СЛАБЫЙ МАРШ (G15 §905): пара киральных спиноров (L, R)⊗(L, R) на связях L
        (без плотной Vm, CUDA SDDMM). Обмен массивным W/Z бозоном Юкавы e^{−mw·r} действует СТРОГО через
        проектор P_L ⊗ P_L (только канал LL); правые компоненты LR/RR при chiral_mix=0 имеют тождественно
        нулевой слабый отклик. При включении дираковского перемешивания L↔R (`chiral_mix > 0`, аналог
        электрослабой массы) возникает спирально-подавленный отклик: resp(LL) ≫ resp(LR) ≫ resp(RR) ~ mix⁴.
        Возвращает (Y, dtb) при raw=True или dict(w, Y, dtb, resp) при raw=False."""
        from goldlab.world.compute import march_backend
        from goldlab.world.engine.fast import _sddmm
        xp, solve_tri, dt = march_backend(backend, dtype); gpu = xp is not np
        n = self.n; t = self.t; r = self.r; X = self.X; al = self.al; rho = self.rho; Dl = self.Dl
        Cb, L, TAU = self._dense_order_fast(); Ls = L | L.T
        G = xp.asarray(self._Gm_from(m, Cb, L, TAU), dtype=dt); del Cb, L, TAU
        vtx = gw * gw * m * m / al
        coeff = self._exchange_coeff(vtx)
        if chiral_mix > 0:
            M_ec = xp.eye(2 * n, dtype=dt)
            bm = xp.asarray(-chiral_mix / rho, dtype=dt)
            M_ec[0::2, 1::2] = -bm * G; M_ec[1::2, 0::2] = -bm * G
            RHS_ec = xp.zeros((2 * n, 2 * n), dtype=dt)
            RHS_ec[0::2, 0::2] = G; RHS_ec[1::2, 1::2] = G
            G_ec = solve_tri(M_ec, RHS_ec, lower=True)
            G_blk = [[xp.ascontiguousarray(G_ec[a::2, b::2]) for b in (0, 1)] for a in (0, 1)]
            del M_ec, RHS_ec, G_ec
        else:
            G_c = xp.ascontiguousarray(G)
            G_blk = [[G_c, None], [None, G_c]]
        del G

        early = np.nonzero(t < 0.45)[0]
        P_mask = Ls.copy()
        if len(early): P_mask[np.ix_(early, early)] = True
        p_rows, p_cols = np.nonzero(P_mask); p_rows = p_rows.astype(np.int32); p_cols = p_cols.astype(np.int32)
        nnz = len(p_rows)
        indptr = np.zeros(n + 1, np.int32); np.add.at(indptr[1:], p_rows, 1); np.cumsum(indptr, out=indptr)
        is_early = (t[p_rows] < 0.45) & (t[p_cols] < 0.45) & (np.abs(t[p_rows] - t[p_cols]) < Dl / 2)
        s_val = np.zeros(nnz, np.complex64 if dt == xp.complex64 else np.complex128)
        if is_early.any():
            re_r, re_c = p_rows[is_early], p_cols[is_early]
            s_val[is_early] = np.exp(-al * m * r[re_r]) * np.exp(-al * m * r[re_c])

        c_init = {'LL': (0, 0), 'LR': (0, 1), 'RL': (1, 0), 'RR': (1, 1)}[chirality]
        Q = {(a1, a2): xp.asarray(s_val if (a1, a2) == c_init else np.zeros(nnz, s_val.dtype), dtype=dt)
             for a1 in (0, 1) for a2 in (0, 1)}
        idx_x = xp.asarray(p_cols, xp.int32); ptr_x = xp.asarray(indptr, xp.int32)
        is_lk = Ls[p_rows, p_cols]
        lk_w = np.exp(-mw * np.linalg.norm(X[p_cols, 1:] - X[p_rows, 1:], axis=1)).astype(np.float32)

        if gpu:
            from cupyx.scipy.sparse import csr_matrix
        else:
            from scipy.sparse import csr_matrix

        t_q = np.round(t, 6); lbounds = np.nonzero(np.r_[True, t_q[1:] != t_q[:-1], True])[0]
        bd_lo = np.searchsorted(t, t - Dl / 2, side='right'); bd_hi = np.searchsorted(t, t + Dl / 2, side='left')

        vals = []; dists = []; tims = []
        for k in range(len(lbounds) - 1):
            b0, b1 = int(lbounds[k]), int(lbounds[k + 1]); B = b1 - b0
            H = {}
            for a1 in (0, 1):
                for b2 in (0, 1):
                    acc = None
                    if b0 > 0:
                        nnz_p = int(indptr[b0])
                        for b1_ in (0, 1):
                            Gb = G_blk[a1][b1_]
                            if Gb is None: continue
                            Qp = csr_matrix((Q[(b1_, b2)][:nnz_p], idx_x[:nnz_p], ptr_x[:b0 + 1]), shape=(b0, n))
                            term = (Qp.T @ Gb[b0:b1, :b0].T).T
                            acc = term if acc is None else (acc + term)
                    H[(a1, b2)] = xp.ascontiguousarray(acc) if acc is not None else xp.zeros((B, n), dtype=dt)
            e0, e1 = int(indptr[b0]), int(indptr[b1]); loc_lk = is_lk[e0:e1]
            if gw > 0 and loc_lk.any():
                lk_r = xp.asarray(p_rows[e0:e1][loc_lk] - b0, xp.int32)
                lk_c = xp.asarray(p_cols[e0:e1][loc_lk], xp.int32)
                psi_LL = xp.zeros(len(lk_r), dtype=dt)
                for b2 in (0, 1):
                    Gb2 = G_blk[0][b2]
                    if Gb2 is not None: psi_LL += _sddmm(H[(0, b2)], Gb2, lk_r, lk_c, xp)
                pos = xp.asarray(np.nonzero(loc_lk)[0] + e0, xp.int32)
                Q[(0, 0)][pos] += xp.asarray(coeff, dtype=dt) * xp.asarray(lk_w[e0:e1][loc_lk], dtype=dt) * psi_LL
            lens = bd_hi[b0:b1] - bd_lo[b0:b1]
            if int(lens.sum()) > 0:
                br = np.repeat(np.arange(B, dtype=np.int32), lens)
                bc = np.concatenate([np.arange(bd_lo[x1], bd_hi[x1], dtype=np.int32) for x1 in range(b0, b1)])
                br_x = xp.asarray(br, xp.int32); bc_x = xp.asarray(bc, xp.int32)
                o1, o2 = c_init
                pv = xp.zeros(len(br), dtype=dt)
                for b2 in (0, 1):
                    Gb2 = G_blk[o2][b2]
                    if Gb2 is not None: pv += _sddmm(H[(o1, b2)], Gb2, br_x, bc_x, xp)
                vals.append(pv); dists.append(np.linalg.norm(X[bc, 1:] - X[br + b0, 1:], axis=1))
                tims.append(0.5 * (t[br + b0] + t[bc]))
        vals_cat = xp.concatenate(vals)
        if gpu: vals_cat = xp.asnumpy(vals_cat)
        Y, dtb = self.chan(vals_cat, np.concatenate(dists), np.concatenate(tims))
        if raw: return Y, dtb
        w = self.read(Y, dtb, 2 * m, 'слабый V-A %s mw=%.1f' % (chirality, mw), lo=0.5, hi=1.6, verbose=False)
        return dict(w=w, Y=Y, dtb=dtb)

    def helium_color(self, mq, alpha_s=0.4, Zc=2.0, CF=4.0 / 3, blk=256, htime=False, backend=None, dtype=None):
        """ЦВЕТНОЙ ГЕЛИЙ (§801, G4/C3) — 2 кварка + цветной источник Zc."""
        vtx_ee = self._exchange_coeff(gluon_vtx(mq, alpha_s, CF) / self.al)
        return self.helium(mq, Z=Zc, ee=True, blk=blk, htime=htime, vtx_ee=vtx_ee, backend=backend, dtype=dtype)

    def helium_by_sort(self, sort, me=None, alpha_s=0.4, Zc=2.0, blk=256, htime=False, backend=None, dtype=None):
        """ГЕЛИЙ ПО СОРТУ (§802): кварк → helium_color, иначе EM-гелий."""
        from goldlab.world import particle
        if me is None: me = particle.crystal_mass(sort)
        if has_color(sort):
            return self.helium_color(me, alpha_s=alpha_s, Zc=Zc, blk=blk, htime=htime, backend=backend, dtype=dtype)
        return self.helium(me, Z=Zc, ee=True, blk=blk, htime=htime, backend=backend, dtype=dtype)

    def lithium_color(self, mq, alpha_s=0.4, Zc=3.0, CF=4.0 / 3, htime=False, backend=None, dtype=None):
        """ЦВЕТНОЙ ЛИТИЙ (§803, G4/C3) — 3 кварка + цветной источник Zc."""
        vtx_ee = self._exchange_coeff(gluon_vtx(mq, alpha_s, CF) / self.al)
        return self.lithium(mq, Z=Zc, ee=True, htime=htime, vtx_ee=vtx_ee, backend=backend, dtype=dtype)

    def lithium_by_sort(self, sort, me=None, alpha_s=0.4, Zc=3.0, htime=False, backend=None, dtype=None):
        """ЛИТИЙ ПО СОРТУ (§803): кварк → lithium_color, иначе EM-литий."""
        from goldlab.world import particle
        if me is None: me = particle.crystal_mass(sort)
        if has_color(sort):
            return self.lithium_color(me, alpha_s=alpha_s, Zc=Zc, htime=htime, backend=backend, dtype=dtype)
        return self.lithium(me, Z=Zc, ee=True, htime=htime, backend=backend, dtype=dtype)

