"""ЕДИНЫЙ ОБМЕННЫЙ ДВИЖОК 3+1 (`ExchangeWorld`) И ЮЗКЕЙС ЗАПУСКА (`Run`/`launch`).
Сборка из модульных миксинов: SingleMixin (1 частица), ManyMixin (2–3 частицы), GaugeMixin (цвет/YM/слабое).
Хранилище — порядок O(N) (координаты + разреженные связи из world/order.py); чтение делегируется instruments/hinv."""
import math
from dataclasses import dataclass
import numpy as np
from scipy.special import j1

from goldlab.world.order import links, rel_bits
from goldlab.world.engine.kernels import _count_sweep
from goldlab.world.engine.single import SingleMixin, spin_of, has_color
from goldlab.world.engine.many import ManyMixin
from goldlab.world.engine.gauge import GaugeMixin, gluon_vtx
from goldlab.world.engine.fast import FastMixin


@dataclass
class Run:
    """Юзкейс запуска (§761): параметры мира/частицы/физики в одном месте."""
    rho: float = 1.0          # плотность событий
    H: float = 12.0           # высота мира
    R: float = 5.0            # радиус мира
    shape: str = 'cylinder'   # форма окна regions
    m: float = 1.0            # масса частицы
    sort: str = ''            # сорт → спин/цвет (spin_of/has_color); пусто — скалярный пробник
    field: bool = False       # ГАЛОЧКА: поле ядра count_field
    al: float = 0.8           # связь
    TAU_COUNT: bool = False   # интервал из счёта (иначе координатный)
    LAMG: float = 0.75        # масштаб счётного поля
    LS: float = 1.0           # сила обмена на связях
    Dl: float = 0.4           # полоса одновременности пары


def launch(run):
    """Запуск юзкейса (§761): мир из regions по параметрам run → единый движок ExchangeWorld."""
    from goldlab.world import regions
    X = regions.gold31(run.rho, run.shape, H=run.H, Rc=run.R, Rs=50.0).X
    return ExchangeWorld(X, run.rho, run.al, LS=run.LS, Dl=run.Dl, TAU_COUNT=run.TAU_COUNT, LAMG=run.LAMG, field=run.field)


class ExchangeWorld(SingleMixin, ManyMixin, GaugeMixin, FastMixin):
    """КАНОНИЧЕСКИЙ обменный движок 3+1 (§727–901): постоянное хранилище — порядок O(N),
    динамика разделена по миксинам (single / many / gauge / fast), чтение делегируется instruments/hinv."""

    def __init__(self, X, rho, al, LS=1.0, Dl=0.4, TAU_COUNT=False, LAMG=0.75, field=False):
        from goldlab.instruments.field import nucleus, count_field
        self.rho = rho; self.al = al; self.LS = LS; self.Dl = Dl; self.TAU_COUNT = TAU_COUNT; self.LAMG = LAMG; self.field = field
        self.c = math.sqrt(rho) / (2 * math.pi * math.sqrt(6))
        _bits = getattr(X, 'bits', None)
        if _bits is not None and getattr(X, 'ok', lambda: False)():
            X4 = np.ascontiguousarray(np.asarray(X)[:, :4]); self.X = X4; self.n = len(X4); self._path_order = True; self._bits = _bits
            self.t = X4[:, 0] - X4[:, 0].min(); self.r = np.linalg.norm(X4[:, 1:], axis=1); self.ptr = self.lk = None
        else:
            X = np.ascontiguousarray(X[np.argsort(X[:, 0], kind='stable')]); self.X = X; self.n = len(X); self._path_order = False; self._bits = None
            self.t = X[:, 0] - X[:, 0].min(); self.r = np.linalg.norm(X[:, 1:], axis=1)
            self.ptr, self.lk = links(X, rho)
        if not field:
            self.UL = np.zeros(self.n)
        elif self._path_order or TAU_COUNT:
            g, _ = nucleus(self.X, 1.0)
            Cb, L, TAU = self._dense_order(); self.UL = count_field(self.X, Cb, TAU, rho, al, LAMG); del Cb, L, TAU
        else:
            g, _ = nucleus(self.X, 1.0)
            self.UL = self._count_field_mf(g, LAMG)

    def _dense_order(self):
        """Cb/L/TAU ПО ТРЕБОВАНИЮ (временные N², не хранятся)."""
        n = self.n; X = self.X; rho = self.rho
        if self._path_order:
            Cb = rel_bits(self._bits, n, np.arange(n), np.arange(n)).T
        else:
            Cb = np.zeros((n, n), bool)
            for i0 in range(0, n, 2000):
                d = X[i0:i0 + 2000, None, :] - X[None, :, :]
                Cb[i0:i0 + 2000] = ((d[..., 0] > 0) & (d[..., 0] ** 2 - (d[..., 1:] ** 2).sum(-1) > 1e-12))
        Cf = Cb.astype(np.float32); L = Cb & ((Cf @ Cf) == 0); del Cf
        TAU = np.zeros((n, n), np.float32)
        for i0 in range(0, n, 2000):
            d = X[i0:i0 + 2000, None, :] - X[None, :, :]
            TAU[i0:i0 + 2000] = np.sqrt(np.maximum(d[..., 0] ** 2 - (d[..., 1:] ** 2).sum(-1), 0))
        if self.TAU_COUNT:
            Ncnt = (Cb.astype(np.float32) @ Cb.astype(np.float32))
            TAU = (24 * (Ncnt + 0.5) / (math.pi * rho)) ** 0.25; TAU[~Cb] = 0; del Ncnt
        return Cb, L, TAU

    def _Gm_from(self, m, Cb, L, TAU):
        G = np.where(Cb, -m * j1(m * TAU) / (4 * np.pi * np.maximum(TAU, 1e-12)), 0.0); G[L] += self.c; return G

    def Gm(self, m):
        """Пропагатор ПО ТРЕБОВАНИЮ (временная N²-матрица): хвост Бесселя + конус c на связях."""
        Cb, L, TAU = self._dense_order(); return self._Gm_from(m, Cb, L, TAU)

    def _count_field_mf(self, g, lamg, r_n=1.0):
        """Каноническое счётное поле count_field (§724/728/765) БЕЗ N²-матриц: сумма по трубке ядра r<r_n."""
        nuc = np.nonzero(self.r < r_n)[0].astype(np.int64)
        return self._count_field_at(g, nuc, lamg)

    def _count_field_at(self, g, nuc, lamg):
        """Счётное поле от произвольной трубки источника nuc (§808 H₂)."""
        t = self.t; rho = self.rho; al = self.al
        nuc = np.ascontiguousarray(nuc, np.int64); lam = lamg * rho ** 0.25
        gn = np.ascontiguousarray(g[nuc])
        umax = (t.max() - t.min()) ** 2 + 1; du = umax / 200000
        ug = np.arange(200001) * du; tau = np.sqrt(ug) + 1e-9
        kg = np.ascontiguousarray(lam * j1(lam * tau) / tau)
        return _count_sweep(np.ascontiguousarray(self.X), nuc, gn, kg, du, al, rho)

    def count_field_pv(self, lam_list=(1.2, 2.0), r_n=1.0):
        """СЧЁТНОЕ ПОЛЕ ЯДРА С ПАУЛИ–ВИЛЛАРС СЖАТИЕМ ЭКРАНА (A4 §913):
        ядро K_PV(τ) = Σ c_i Λ_i J₁(Λ_i τ)/τ при Σ c_i = 1, Σ c_i Λ_i^{2k} = 0 (k=1..p−1)
        обнуляет вес на световом конусе (O(τ^{2p−2})), что позволяет поднять Λ_i = lam_i·ρ^{1/4}
        без конусного алиасинга и сжать экран у ядра (на r~1.2 экран падает вдвое, на r~2.4 — 99.7% от −α/r)."""
        from goldlab.instruments.field import nucleus
        g, _ = nucleus(self.X, r_n)
        nuc = np.nonzero(self.r < r_n)[0].astype(np.int64)
        ms = np.asarray(lam_list, float) * (self.rho ** 0.25); p = len(ms)
        A = np.array([ms ** (2 * k) for k in range(p)])
        rhs = np.zeros(p); rhs[0] = 1.0
        cs = np.linalg.solve(A, rhs)
        umax = (self.t.max() - self.t.min()) ** 2 + 1; du = umax / 200000
        tau = np.sqrt(np.arange(200001) * du) + 1e-9
        kg = np.zeros_like(tau)
        for ci, mi in zip(cs, ms):
            kg += ci * mi * j1(mi * tau) / tau
        return _count_sweep(np.ascontiguousarray(self.X), np.ascontiguousarray(nuc, np.int64),
                            np.ascontiguousarray(g[nuc]), np.ascontiguousarray(kg), du, self.al, self.rho)

    def _exchange_coeff(self, vtx, sign=1.0):
        """ЕДИНЫЙ коэффициент обменной вершины на связях (§727/§904): sign·LS·8π·c·α·vtx / ρ²."""
        return sign * self.LS * 16 * np.pi * vtx * self.al * 0.5 * self.c / (self.rho ** 2)

    @staticmethod
    def source_u_from_order(X_src):
        """ВЫВОД 4-СКОРОСТИ ИСТОЧНИКА u_s ЧИСТО ИЗ ПРИЧИННОГО ПОРЯДКА (A7 §909):
        по событиям трубки источника строятся высоты L_past и глубины L_fut; порядковое время s = L_past − L_fut
        определяет собственную ось источника (регрессия по внутренней 70%-области, нормировка u² = 1)."""
        n = len(X_src)
        if n < 4: return np.array([1.0, 0.0, 0.0, 0.0]), 0
        o = np.argsort(X_src[:, 0], kind='stable'); Y = np.asarray(X_src[o], float)
        L_p = np.zeros(n, dtype=np.int32); L_f = np.zeros(n, dtype=np.int32)
        for j in range(1, n):
            d = Y[j] - Y[:j]
            ok = (d[:, 0] > 1e-9) & (d[:, 0] ** 2 - (d[:, 1:] ** 2).sum(1) > 1e-12)
            if ok.any(): L_p[j] = int(L_p[:j][ok].max()) + 1
        for j in range(n - 2, -1, -1):
            d = Y[j + 1:] - Y[j]
            ok = (d[:, 0] > 1e-9) & (d[:, 0] ** 2 - (d[:, 1:] ** 2).sum(1) > 1e-12)
            if ok.any(): L_f[j] = int(L_f[j + 1:][ok].max()) + 1
        s_ord = (L_p - L_f).astype(float)
        lo, hi = np.percentile(s_ord, [15, 85])
        mid = (s_ord >= lo) & (s_ord <= hi)
        if mid.sum() < 2: mid = np.ones(n, bool)
        sm = s_ord[mid] - s_ord[mid].mean(); Ym = Y[mid] - Y[mid].mean(0)
        slope = (sm[:, None] * Ym).sum(0) / max(float((sm * sm).sum()), 1e-12)
        u_s = slope / math.sqrt(max(slope[0] ** 2 - (slope[1:] ** 2).sum(), 1e-12))
        if u_s[0] < 0: u_s = -u_s
        return u_s, int(L_p.max()) + 1

    def moving_field(self, vel=(0.0, 0.0, 0.0), r_tube=1.0, lamg=None):
        """ЗАПАЗДЫВАЮЩЕЕ СЧЁТНОЕ ПОЛЕ ДВИЖУЩЕГОСЯ ИСТОЧНИКА ИЗ ПРОШЛОГО КОНУСА (A7 §909):
        трубка собственного радиуса r_tube вдоль x_s(t) = v·(t − t_mid) → u_s из порядка (`source_u_from_order`) →
        лоренц-скаляр Φ_sc (с весом Δτ) и 4-потенциал A^μ = u_s^μ·Φ_sc (Лиенар–Вихерт A⁰ = γ·Φ_sc)."""
        v = np.asarray(vel, float); v2 = float(v @ v); gam = 1.0 / math.sqrt(max(1.0 - v2, 1e-6))
        t_c = self.X[:, 0] - float(self.X[:, 0].mean())
        dx = self.X[:, 1:] - np.outer(t_c, v)
        if v2 > 1e-12:
            vn = v / math.sqrt(v2); dx_par = dx @ vn
            r_prop = np.sqrt((gam * dx_par) ** 2 + np.maximum((dx ** 2).sum(1) - dx_par ** 2, 0.0))
        else:
            r_prop = np.linalg.norm(dx, axis=1)
        nuc = np.nonzero(r_prop < r_tube)[0]
        u_ord, ch_len = self.source_u_from_order(self.X[nuc])
        t_nuc = self.X[nuc, 0]; gam_ord = float(u_ord[0])
        tau_span = float(t_nuc.max() - t_nuc.min()) / max(gam_ord, 1.0) if len(nuc) >= 2 else 1.0
        g_sc = np.zeros(self.n); g_sc[nuc] = self.rho * tau_span / max(len(nuc), 1)
        Phi_sc = self._count_field_at(g_sc, nuc, self.LAMG if lamg is None else lamg)
        return dict(Phi_sc=Phi_sc, A0=gam_ord * Phi_sc, A_vec=np.outer(Phi_sc, u_ord[1:]), u_ord=u_ord,
                    chain_len=ch_len, nuc=nuc, r_prop=r_prop, dx=dx, t_c=t_c)

    def capture_emit(self, m=1.0, k0=0.9, E_1s=None, z_in=-2.8, sig_r=1.8):
        """ДИНАМИЧЕСКИЙ РАДИАЦИОННЫЙ ЗАХВАТ e⁻ + p⁺ → H(1s) + γ НА КРИСТАЛЛЕ 3+1 (A5 §909):
        1. Связанный уровень 1s `E_1s = self.level(m)` в счётном поле ядра `self.UL`;
        2. Налетающий пучок импульса k₀ (`E_in = √(k₀²+m²)`) маршируется `packet_march(m, src, B_nuc)`;
        3. Дипольный ток перехода j_E1 = z·ψ*_{1s}·φ_in → число фотонов (M=0) причинным PV-3 (`emission.pair_spectrum_pv`)
           и прямым интегралом по оболочке k⁰ = |k|; пик ω_γ = E_in − E_1s, эмиссия ≫ поглощение."""
        from goldlab.instruments import emission
        if E_1s is None: E_1s = float(self.level(m))
        E_in = math.hypot(k0, m); om_exp = E_in - E_1s
        a_1s = max(math.sqrt(max(m * m - E_1s * E_1s, 0.05)), 0.4)
        psi_1s = np.exp(-a_1s * self.r - 1j * E_1s * self.t)
        H_tot = float(self.t.max())
        beam_env = np.sin(np.pi * np.clip(self.t / max(H_tot, 1e-6), 0.0, 1.0)) ** 2
        src_beam = beam_env * np.exp(-((self.X[:, 3] - z_in) ** 2) / (2 * 0.5 ** 2)
                                     - (self.X[:, 1] ** 2 + self.X[:, 2] ** 2) / (2 * sig_r ** 2)
                                     + 1j * k0 * self.X[:, 3] - 1j * E_in * self.t)
        B_nuc = -(2 * E_in * self.UL - self.UL ** 2) / self.rho
        phi_in = self.packet_march(m, src_beam, B=B_nuc)
        supp = (self.t > 0.2 * H_tot) & (self.t < 0.95 * H_tot) & (self.r < 2.6)
        t_mid = 0.575 * H_tot; T_w = 0.75 * H_tot
        win_t = np.cos(np.pi * np.clip((self.t - t_mid) / T_w, -0.5, 0.5)) ** 2
        phi_n = phi_in / max(float(np.linalg.norm(phi_in[supp])), 1e-30) * math.sqrt(int(supp.sum()))
        j_dip = self.X[:, 3] * np.conj(psi_1s) * phi_n * win_t
        X_s = self.X[supp]; j_s = j_dip[supp]
        N_pv, npairs = emission.pair_spectrum_pv(X_s, self.rho, j_s, [0.0])
        oms = np.linspace(0.05, 1.5, 146)
        rng = np.random.default_rng(1)
        dirs = rng.normal(size=(48, 3)); dirs /= np.linalg.norm(dirs, axis=1)[:, None]
        sq_t = np.array([abs(np.sum(j_s * np.exp(1j * om * X_s[:, 0]))) ** 2 for om in oms])
        dN_em = np.empty(len(oms)); dN_ab = np.empty(len(oms))
        for i, om in enumerate(oms):
            ph_p = np.exp(1j * om * (X_s[:, 0:1] - X_s[:, 1:] @ dirs.T))
            dN_em[i] = float(om / (4 * math.pi ** 2) * np.mean(np.abs((j_s[:, None] * ph_p).sum(0) / self.rho) ** 2))
            ph_m = np.exp(-1j * om * (X_s[:, 0:1] - X_s[:, 1:] @ dirs.T))
            dN_ab[i] = float(om / (4 * math.pi ** 2) * np.mean(np.abs((j_s[:, None] * ph_m).sum(0) / self.rho) ** 2))
        N_em = float(np.trapezoid(dN_em, oms)); N_ab = float(np.trapezoid(dN_ab, oms))
        return dict(E_1s=E_1s, B_1s=m - E_1s, E_in=E_in, om_exp=om_exp, om_peak=float(oms[np.argmax(sq_t)]),
                    N_pv=float(N_pv[0]), N_em=N_em, N_ab=N_ab, N_net=N_em - N_ab,
                    em_ab_ratio=N_em / max(N_ab, 1e-12), oms=oms, dN_em=dN_em, npairs=npairs)

    def chan(self, vals, dist, tim, nsh=5, Rmax=5.0, dtb=0.5):
        """Тонкий делегат прибора биннинга (эволюция ⊥ чтение → instruments.hinv.bin_shells)."""
        from goldlab.instruments import hinv as Hv
        return Hv.bin_shells(vals, dist, tim, nsh, Rmax, dtb)

    def read(self, Y, dtb, target, tag, lo=0.7, hi=2.0, verbose=True):
        """Тонкий делегат прибора чтения мод (эволюция ⊥ чтение → instruments.hinv.read_mode)."""
        from goldlab.instruments import hinv as Hv
        return Hv.read_mode(Y, dtb, target, tag, lo, hi, verbose)

