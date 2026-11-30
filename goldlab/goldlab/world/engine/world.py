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

    def _exchange_coeff(self, vtx, sign=1.0):
        """ЕДИНЫЙ коэффициент обменной вершины на связях (§727/§904): sign·LS·8π·c·α·vtx / ρ²."""
        return sign * self.LS * 16 * np.pi * vtx * self.al * 0.5 * self.c / (self.rho ** 2)

    def chan(self, vals, dist, tim, nsh=5, Rmax=5.0, dtb=0.5):
        """Тонкий делегат прибора биннинга (эволюция ⊥ чтение → instruments.hinv.bin_shells)."""
        from goldlab.instruments import hinv as Hv
        return Hv.bin_shells(vals, dist, tim, nsh, Rmax, dtb)

    def read(self, Y, dtb, target, tag, lo=0.7, hi=2.0, verbose=True):
        """Тонкий делегат прибора чтения мод (эволюция ⊥ чтение → instruments.hinv.read_mode)."""
        from goldlab.instruments import hinv as Hv
        return Hv.read_mode(Y, dtb, target, tag, lo, hi, verbose)

