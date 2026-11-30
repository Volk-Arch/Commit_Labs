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

    def helium_color(self, mq, alpha_s=0.4, Zc=2.0, CF=4.0 / 3, blk=256, htime=False, backend=None, dtype=None):
        """ЦВЕТНОЙ ГЕЛИЙ (§801, G4/C3) — 2 кварка + цветной источник Zc."""
        vtx_ee = self.LS * 16 * np.pi * gluon_vtx(mq, alpha_s, CF) * 0.5 * self.c / self.rho ** 2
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
        vtx_ee = self.LS * 16 * np.pi * gluon_vtx(mq, alpha_s, CF) * 0.5 * self.c / self.rho ** 2
        return self.lithium(mq, Z=Zc, ee=True, htime=htime, vtx_ee=vtx_ee, backend=backend, dtype=dtype)

    def lithium_by_sort(self, sort, me=None, alpha_s=0.4, Zc=3.0, htime=False, backend=None, dtype=None):
        """ЛИТИЙ ПО СОРТУ (§803): кварк → lithium_color, иначе EM-литий."""
        from goldlab.world import particle
        if me is None: me = particle.crystal_mass(sort)
        if has_color(sort):
            return self.lithium_color(me, alpha_s=alpha_s, Zc=Zc, htime=htime, backend=backend, dtype=dtype)
        return self.lithium(me, Z=Zc, ee=True, htime=htime, backend=backend, dtype=dtype)

