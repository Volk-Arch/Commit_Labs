# СТАТУС: ЕДИНЫЙ ОБМЕННЫЙ ДВИЖОК 3+1 (ExchangeWorld, §727–814). Старый World+марши (legacy31) и связанные архивные опыты УДАЛЕНЫ (§814),
# геометрия порядка в orderobs.py (§812); ниже — общие numba-ядра + ExchangeWorld + Run/launch + re-export геометрии для совместимости.
"""Единые правила 3+1 (dirac-doc §33). Только сравнимые пары. Старый канон World удалён (§814), замены — ExchangeWorld.level/single; здесь единый движок ExchangeWorld.
 1. Свет (край конуса) — один шаг по связям: y ⋖ x (в интервале пусто), вес c = √ρ/(2π√6).
 2. Частица — вес пары = край + внутренность −m J1(mτ)/(4πτ) по всем y ≺ x (масса в весе, а не повторением шага).
 3. Остановка — вставка V = 2EU − U² при энергии E (энергия в полюсе), цепочка только по V.
 4. Спин — σ·∇U на остановках (член Паули).
 5. Поле — счёт событий источника по связям: U(x) = −α·4πc/ρ·Σ_{y ⋖ x} g(y) (тот же шаг, что свет).
Связи ищутся точно по порядку (пустой интервал); координаты — только для ускорения поиска (ячейки по направлению) и, ПОКА, для τ
внутренних пар (τ из объёма = средний счёт; поштучный счёт для 10⁵ событий дорог — см. §32–33)."""
import math, numpy as np, numba
SX = np.array([[0, 1], [1, 0]], complex); SY = np.array([[0, -1j], [1j, 0]]); SZ = np.array([[1, 0], [0, -1]], complex)   # Паули (вынесено из atom31f §813)

def _resolve_backend(backend=None, fast='gpu'):
    """ЕДИНЫЙ переключатель (§848): backend=None → env GOLDLAB_BACKEND (default 'auto'); 'auto' → fast (быстрый путь
    метода: марши/море 'gpu', стохастическая баня/струна 'cpu'); 'gpu'/'cpu' — явное переопределение всех. GPU→cpu
    fallback если cupy не установлен. Один env на все опыты; дефолт 'auto' = быстрый способ per-method."""
    import os
    if backend is None:
        backend = os.environ.get('GOLDLAB_BACKEND', 'auto')
    if backend == 'auto':
        backend = fast
    if backend == 'gpu':
        try:
            import cupy  # noqa: F401
        except ImportError:
            backend = 'cpu'
    return backend

def _march_backend(backend=None, dtype=None, fast='gpu'):
    """REUSABLE backend марша (§839/§848): возвращает (xp, solve_triangular, dtype) — xp=numpy (CPU) или cupy (GPU).
    backend=None/auto → единый переключатель GOLDLAB_BACKEND (auto=быстрый путь fast, §848). GPU complex64 по умолчанию
    (FP64 на consumer GPU ~30× медленнее FP32); CPU complex128 (точная сверка) / complex64 для больших миров (rel err 4e-7).
    Марш memory-bound (перечитывание Vm), рычаг GPU — пропускная способность памяти + FP32, не numba (§839)."""
    backend = _resolve_backend(backend, fast)
    if backend == 'gpu':
        import cupy as xp
        from cupyx.scipy.linalg import solve_triangular
        return xp, solve_triangular, (dtype or xp.complex64)
    from scipy.linalg import solve_triangular
    return np, solve_triangular, (dtype or np.complex128)

@numba.njit(parallel=True)
def _links(X, uc, s0, h, cnt_only, ptr, out):
    n = X.shape[0]; tot = np.zeros(n, np.int64); G = int(2.0 / h) + 1
    for x in numba.prange(n):
        # кандидаты: y ≺ x, τ² < uc
        cy = np.empty(x, np.int64); cu = np.empty(x); q = 0
        for y in range(x):
            dt = X[x, 0] - X[y, 0]
            if dt <= 0: continue
            dx = X[y, 1] - X[x, 1]; dy = X[y, 2] - X[x, 2]; dz = X[y, 3] - X[x, 3]; u = dt * dt - dx * dx - dy * dy - dz * dz
            if u > 1e-12 and u < uc: cy[q] = y; cu[q] = u; q += 1
        o = np.argsort(cu[:q]); cy = cy[:q][o]
        # ячейки по направлению (для далёких) и ближний список
        head = np.full(G * G * G, -1, np.int64); nxt = np.full(q, -1, np.int64); cell = np.empty(q, np.int64); s = np.empty(q)
        near = np.empty(q, np.int64); nn = 0; w = 0
        for p in range(q):
            y = cy[p]; dx = X[y, 1] - X[x, 1]; dy = X[y, 2] - X[x, 2]; dz = X[y, 3] - X[x, 3]; d = math.sqrt(dx * dx + dy * dy + dz * dz) + 1e-12
            s[p] = d; a = min(G - 1, int((dx / d + 1) / h)); b = min(G - 1, int((dy / d + 1) / h)); c = min(G - 1, int((dz / d + 1) / h)); cell[p] = (a * G + b) * G + c
            # проверка «пусто ли между y и x»: k среди уже пройденных (τ²(k, x) < τ²(y, x))
            found = False
            for r in range(nn):
                k = near[r]; dtk = X[k, 0] - X[y, 0]
                if dtk > 0 and dtk * dtk - (X[k, 1] - X[y, 1]) ** 2 - (X[k, 2] - X[y, 2]) ** 2 - (X[k, 3] - X[y, 3]) ** 2 > 1e-12: found = True; break
            if not found:
                for da in range(-2, 3):
                    if found: break
                    aa = a + da
                    if aa < 0 or aa >= G: continue
                    for db in range(-2, 3):
                        if found: break
                        bb = b + db
                        if bb < 0 or bb >= G: continue
                        for dc in range(-2, 3):
                            cc = c + dc
                            if cc < 0 or cc >= G: continue
                            e = head[(aa * G + bb) * G + cc]
                            while e >= 0:
                                k = cy[e]; dtk = X[k, 0] - X[y, 0]
                                if dtk > 0 and dtk * dtk - (X[k, 1] - X[y, 1]) ** 2 - (X[k, 2] - X[y, 2]) ** 2 - (X[k, 3] - X[y, 3]) ** 2 > 1e-12: found = True; break
                                e = nxt[e]
                            if found: break
            if not found:
                if not cnt_only: out[ptr[x] + w] = y
                w += 1
            # занести y в структуры
            if d < s0: near[nn] = y; nn += 1
            else: nxt[p] = head[cell[p]]; head[cell[p]] = p
        tot[x] = w
    return tot

def links(X, rho=1.0, vmax=4.0, s0=3.0, h=0.2):
    """CSR связей: для каждого x — все y ⋖ x (ρV(y, x) < vmax = 4: на кристалле связей с бóльшим объёмом нет — сверено с плотным счётом)."""
    X = np.ascontiguousarray(X, np.float64); n = len(X); uc = math.sqrt(24 * vmax / (math.pi * rho))
    tot = _links(X, uc, s0, h, True, np.zeros(1, np.int64), np.zeros(1, np.int32))
    ptr = np.zeros(n + 1, np.int64); ptr[1:] = np.cumsum(tot); out = np.empty(ptr[-1], np.int32); _links(X, uc, s0, h, False, ptr, out); return ptr, out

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
    dx2 = ((X[:, 1:][:, :, None] - X[sup, 1:].T[None, :, :]) ** 2).sum(1); u = dt * dt - dx2   # (n,ns)
    w = xp.where((dt > 0) & (u > 0), _wtab_xp(u, wg, du, xp), 0.0).astype(wg.dtype)
    return w @ source[sup] + Asp @ source

# ---------------- ЕДИНЫЙ ОБМЕННЫЙ ДВИЖОК (§727, унификация G4/A7): плотный порядок + пропагатор + марш 1..N частиц ----------------
from scipy.special import j1
from dataclasses import dataclass

# ---------------- ЗАПУСК ЮЗКЕЙСА (§761): все параметры в одном месте, физика — галочки/модули ----------------
@dataclass
class Run:
    """Юзкейс запуска (§761): параметры мира/частицы/физики в одном месте. Опыт задаёт начальные данные
    (мир через regions/core, сорт/место/импульс) и галочки физики; движок и приборы — модули, работают независимо.
    Мир работает от ядра и без поля/спина/цвета — это способы читать/считать мир, не требования для его работы."""
    rho: float = 1.0          # плотность событий
    H: float = 12.0           # высота мира (длинная история нужна полю count, чтобы установиться §759)
    R: float = 5.0            # радиус мира
    shape: str = 'cylinder'   # форма окна regions
    m: float = 1.0            # масса частицы
    sort: str = ''            # сорт → спин/цвет (spin_of/has_color); пусто — скалярный пробник
    field: bool = False     # ГАЛОЧКА: поле ядра count_field (True — дороже, длинная история; False — без поля, дёшево)
    al: float = 0.8           # связь
    TAU_COUNT: bool = False   # интервал из счёта (иначе координатный)
    LAMG: float = 0.75        # масштаб счётного поля
    LS: float = 1.0           # сила обмена на связях
    Dl: float = 0.4           # полоса одновременности пары

def spin_of(sort):
    """Спин из сорта (§761): фермионы (все SORTS) — спин 1/2 (pauli=1), бозоны γ/D и пустой пробник — 0.
    Спин — свойство сорта (биты тени), не ручка опыта: опыт кладёт сорт, движок применяет спин сам."""
    from goldlab.world import particle
    if sort in ('', particle.LIGHT, particle.DARK): return 0.0
    return 1.0

def has_color(sort):
    """Цвет из сорта (§761): кварки u/c/t/d/s/b — цветные (SU(3) из нормального расслоения), лептоны/бозоны — бесцветные.
    Цвет — свойство сорта (цветовые биты), не ручка опыта: опыт кладёт сорт, движок применяет цвет сам."""
    return sort in ('u', 'c', 't', 'd', 's', 'b')

def gluon_vtx(m, alpha_s, CF=4.0 / 3):
    """ЕДИНАЯ глюонная вершина (§802): цветной обмен = C_F·α_s·m² (замена EM me·mp·α). Один механизм цвета для
    всех опытов (pair/helium/lithium): вершина одна, марши разные по числу частиц. Цвет по сорту (has_color),
    не отдельные _color методы — единый подход (§761 single_by_sort)."""
    return CF * alpha_s * m * m

def launch(run):
    """Запуск юзкейса (§761): мир из regions по параметрам run → единый движок ExchangeWorld (галочки физики).
    Опыт = юзкейс: задаёт параметры мира и частицы, импортирует приборы; физику не конфигурирует вручную."""
    from goldlab.world import regions
    X = regions.gold31(run.rho, run.shape, H=run.H, Rc=run.R, Rs=50.0).X
    return ExchangeWorld(X, run.rho, run.al, LS=run.LS, Dl=run.Dl, TAU_COUNT=run.TAU_COUNT, LAMG=run.LAMG, field=run.field)

class ExchangeWorld:
    """КАНОНИЧЕСКИЙ обменный движок (перенос марша из two_body_wc.py, §727 — чтобы не было других реализаций).
    Плотный причинный порядок Cb, интервал TAU (счёт TAU_COUNT/координата), связи L, пропагатор Gm (хвост+конус),
    поле ядра — каноническое счётное count_field (ρ-ковариантно §724/728; костыль field_links ∝1/√ρ убран §760),
    марш single (1 частица, спин pauli) / pair (2) / helium (2e+ядро) / lithium / single_color (цвет/КХД).
    Обмен светом по связям K=λ·½c·([x2⋖x1]+[x1⋖x2])/ρ², λ=16π·m1·m2·α (Вик–Каткоски). Все опыты обмена вызывают ЭТОТ движок.
    ФИЗИКА — МОДУЛЬ (§760/§761): поле/спин/цвет — свойства движка; опыт — юзкейс (задаёт мир через regions/core, импортирует
    приборы hinv). Поле/спин/цвет — ГАЛОЧКИ запуска (§761): field=True считает поле ядра (count, дороже — длинная история),
    field=False — без поля (дёшево); спин/цвет следуют из сорта частицы (spin_of/has_color). Мир работает от ядра и без них."""
    def __init__(self, X, rho, al, LS=1.0, Dl=0.4, TAU_COUNT=False, LAMG=0.75, field=False):
        from goldlab.instruments.field import nucleus, count_field
        # ЕДИНЫЙ БЭКЕНД (§734): постоянное хранилище — ПОРЯДОК O(N) (координаты + разреженные связи; изогнутый — упакованные bits n²/8).
        # N²-матрицы Cb/TAU/L/G постоянно НЕ хранятся — по требованию (_dense_order/Gm). single — matrix-free O(N);
        # pair/helium/lithium — точный марш, временная G для BLAS (освобождается). Флага matrix_free нет (§733 развилка убрана).
        self.rho = rho; self.al = al; self.LS = LS; self.Dl = Dl; self.TAU_COUNT = TAU_COUNT; self.LAMG = LAMG; self.field = field
        self.c = math.sqrt(rho) / (2 * math.pi * math.sqrt(6))
        _bits = getattr(X, 'bits', None)
        if _bits is not None and getattr(X, 'ok', lambda: False)():
            # ИЗОГНУТЫЙ path-order (§527): порядок = упакованные bits, события по времени НЕ пересортировывать (порядок привязан к массиву).
            X4 = np.ascontiguousarray(np.asarray(X)[:, :4]); self.X = X4; self.n = len(X4); self._path_order = True; self._bits = _bits
            self.t = X4[:, 0] - X4[:, 0].min(); self.r = np.linalg.norm(X4[:, 1:], axis=1); self.ptr = self.lk = None
        else:
            X = np.ascontiguousarray(X[np.argsort(X[:, 0], kind='stable')]); self.X = X; self.n = len(X); self._path_order = False; self._bits = None
            self.t = X[:, 0] - X[:, 0].min(); self.r = np.linalg.norm(X[:, 1:], axis=1)
            self.ptr, self.lk = links(X, rho)   # разреженный CSR связей y⋖x, O(N)
        # ПОЛЕ — ГАЛОЧКА (§761): field=True → каноническое счётное count_field (ρ-ковариантен §724/728; запаздывание
        # снимается длинной историей §759). field=False → поля нет (UL=0, дёшево): мир/обмен работают и без него.
        if not field:
            self.UL = np.zeros(self.n)
        elif self._path_order or TAU_COUNT:
            g, _ = nucleus(self.X, 1.0)
            Cb, L, TAU = self._dense_order(); self.UL = count_field(self.X, Cb, TAU, rho, al, LAMG); del Cb, L, TAU   # поле из порядка (временные матрицы)
        else:
            g, _ = nucleus(self.X, 1.0)
            self.UL = self._count_field_mf(g, LAMG)   # O(N) счётное поле по трубке ядра, интервал из координат
    def _dense_order(self):
        """Cb/L/TAU ПО ТРЕБОВАНИЮ (временные N², не хранятся): плоский — конус из координат, изогнутый — rel_bits(bits).T.
        TAU координатный √(dt²−dx²) / счётный (TAU_COUNT: (24(Ncnt+0.5)/(πρ))^¼). Возвращает (Cb, L, TAU)."""
        from goldlab.world import bent
        n = self.n; X = self.X; rho = self.rho
        if self._path_order:
            Cb = bent.rel_bits(self._bits, n, np.arange(n), np.arange(n)).T   # rel_bits[a,b]=a≺b → транспон Cb[x,y]=y≺x (нижне, как марш)
        else:
            Cb = np.zeros((n, n), bool)
            for i0 in range(0, n, 2000):
                d = X[i0:i0+2000, None, :] - X[None, :, :]; Cb[i0:i0+2000] = ((d[..., 0] > 0) & (d[..., 0]**2 - (d[..., 1:]**2).sum(-1) > 1e-12))
        Cf = Cb.astype(np.float32); L = Cb & ((Cf @ Cf) == 0); del Cf
        TAU = np.zeros((n, n), np.float32)
        for i0 in range(0, n, 2000):
            d = X[i0:i0+2000, None, :] - X[None, :, :]; TAU[i0:i0+2000] = np.sqrt(np.maximum(d[..., 0]**2 - (d[..., 1:]**2).sum(-1), 0))
        if self.TAU_COUNT:
            Ncnt = (Cb.astype(np.float32) @ Cb.astype(np.float32)); TAU = (24 * (Ncnt + 0.5) / (math.pi * rho))**0.25; TAU[~Cb] = 0; del Ncnt
        return Cb, L, TAU
    def _Gm_from(self, m, Cb, L, TAU):
        G = np.where(Cb, -m * j1(m * TAU) / (4 * np.pi * np.maximum(TAU, 1e-12)), 0.0); G[L] += self.c; return G
    def Gm(self, m):
        """Пропагатор ПО ТРЕБОВАНИЮ (временная N²-матрица, не хранится): хвост Бесселя + конус c на связях."""
        Cb, L, TAU = self._dense_order(); return self._Gm_from(m, Cb, L, TAU)
    def _count_field_mf(self, g, lamg, r_n=1.0):
        """Каноническое счётное поле count_field (§724/728) БЕЗ N²-матриц: сумма по трубке ядра r<r_n (мало событий),
        интервал τ̂ из координат по требованию. U(x)=−α/ρ·Σ_{y≺x} g(y)·ΛJ₁(Λτ̂)/τ̂, Λ=lamg·ρ^¼. O(N·N_ядра), память O(N).
        §765: numba-проход _count_sweep (таблица ядра по τ², тот же паттерн, что _sweep) — вместо питоновского цикла."""
        nuc = np.nonzero(self.r < r_n)[0].astype(np.int64)
        return self._count_field_at(g, nuc, lamg)
    def _count_field_at(self, g, nuc, lamg):
        """Счётное поле от ПРОИЗВОЛЬНОЙ трубки источника nuc (§808 H₂: второе ядро на разносе Rsep).
        Тот же _count_sweep, что _count_field_mf, но центр задаётся маской nuc (не обязательно r=0)."""
        from scipy.special import j1
        t = self.t; rho = self.rho; al = self.al
        nuc = np.ascontiguousarray(nuc, np.int64); lam = lamg * rho**0.25
        gn = np.ascontiguousarray(g[nuc])
        umax = (t.max() - t.min()) ** 2 + 1; du = umax / 200000
        ug = np.arange(200001) * du; tau = np.sqrt(ug) + 1e-9
        kg = np.ascontiguousarray(lam * j1(lam * tau) / tau)
        return _count_sweep(np.ascontiguousarray(self.X), nuc, gn, kg, du, al, rho)
    def _single_mf(self, m, coupled, ref=None, U=None, raw=False, pauli=0.0):
        """Matrix-free марш одной частицы (§733): phi[x]=Σ_{y≺x} −m·j1(mτ̂)/(4πτ̂)·src[y] + c·Σ_{y⋖x} src[y]; src[x]+=B[x]·phi[x].
        Пропагатор применяется к вектору по требованию с координат + связей, N²-матриц нет. Память O(N). Сверено с плотным single (B_μ diff 1e-4).
        pauli≠0 → спинорный марш _single_spin (член Паули σ·∇U, канон World/atom31f §36, §735)."""
        if pauli: return self._single_spin(m, coupled, ref, self.UL if U is None else U, raw, pauli)
        n = self.n; t = self.t; r = self.r; X = self.X; al = self.al; rho = self.rho; c = self.c; ptr = self.ptr; lk = self.lk
        V = self.UL if U is None else U
        src = np.where(t < 0.45, np.exp(-al * m * r), 0).astype(complex); phi = np.zeros(n, complex)
        for x in range(n):
            dt = t[x] - t[:x]; dx2 = ((X[x, 1:] - X[:x, 1:])**2).sum(1); u = dt * dt - dx2
            ok = (dt > 0) & (u > 1e-12); tau = np.sqrt(u[ok])
            w = -m * j1(m * tau) / (4 * np.pi * np.maximum(tau, 1e-12))
            lk_x = lk[ptr[x]:ptr[x + 1]]
            if coupled:
                # ФАЗОВЫЙ механизм (канон run_phase §711, векторная связь, Уорд≈1): поле = фаза e^{−iŪΔT} на шагах,
                # НЕ скалярная вставка B=−2mV/ρ (та даёт Уорд≈0.7, §680). Ū=(V_x+V_y)/2, ΔT=t_x−t_y.
                a = (w * np.exp(-0.5j * (V[x] + V[:x][ok]) * dt[ok]) * src[:x][ok]).sum()
                a += c * (np.exp(-0.5j * (V[x] + V[lk_x]) * (t[x] - t[lk_x])) * src[lk_x]).sum()
            else:
                a = (w * src[:x][ok]).sum() + c * src[lk_x].sum()
            phi[x] = a
        if raw: return phi
        Y, dtb = self.chan(phi, r, t); return self.read(Y, dtb, ref or m, 'одна μ=%.3f%s' % (m, ' +поле' if coupled else ''), *((0.6, 0.999) if ref else (0.7, 2.0)))
    def _single_spin(self, m, coupled, ref, V, raw, pauli):
        """СПИН НА ДВИЖКЕ (§735): существующий канонический член Паули σ·∇U (World/atom31f §36, НЕ новый пропагатор Дирака).
        2-компонентный спинор: B[x]=−2mV/ρ·eye + pauli·i·U'(r)·(σ·r̂); пропагатор скалярный×eye в спинор-пространстве.
        Спин-орбита сдвигает уровень (atom31f.measure spin>0, §34 сходимость 99.5% при ρ→∞). matrix-free O(N)."""
        n = self.n; t = self.t; r = self.r; X = self.X; al = self.al; rho = self.rho; c = self.c; ptr = self.ptr; lk = self.lk
        rh = X[:, 1:] / np.maximum(r, 1e-9)[:, None]
        sr = rh[:, 0, None, None] * SX + rh[:, 1, None, None] * SY + rh[:, 2, None, None] * SZ   # σ·r̂
        nb = 30; rb = np.linspace(0, r.max(), nb + 1); ib = np.clip(np.digitize(r, rb) - 1, 0, nb - 1)   # U'(r): гладкий радиальный профиль поля
        rc = 0.5 * (rb[:-1] + rb[1:])
        Vb = np.array([V[ib == k].mean() if (ib == k).any() else np.nan for k in range(nb)])
        gok = ~np.isnan(Vb); Vb = np.interp(rc, rc[gok], Vb[gok])   # пустые бины интерполируем (не 0 — иначе артефакт градиента)
        dUdr = np.interp(r, rc, np.gradient(Vb, rc))
        Bm = pauli * 1j * dUdr[:, None, None] * sr   # только Паули-вставка; поле — в фазе (векторная связь, §737)
        kick = np.where(t < 0.45, np.exp(-al * m * r), 0)
        src = np.zeros((n, 2), complex); src[t < 0.45, 0] = kick[t < 0.45]   # спинор вверх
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
        Y, dtb = self.chan(phi[:, 0], r, t); return self.read(Y, dtb, ref or m, 'одна μ=%.3f спин' % m, *((0.6, 0.999) if ref else (0.7, 2.0)))
    def _spinor_Bm(self, V, B, pauli):
        """REUSABLE одно-частичная спинорная вставка (§838): Bm = B·eye + pauli·i·U'(r)·(σ·r̂) — канонический член Паули
        σ·∇U (§36/§735). B — скалярная вставка (−2mV/ρ счётного порядка или 0 для фазового механизма), V — поле для
        радиального градиента U'(r) (бинный гладкий профиль). Возвращает (n,2,2). Общий для single/helium/lithium/pair."""
        r = self.r; X = self.X
        rh = X[:, 1:] / np.maximum(r, 1e-9)[:, None]
        sr = rh[:, 0, None, None] * SX + rh[:, 1, None, None] * SY + rh[:, 2, None, None] * SZ   # σ·r̂
        nb = 30; rb = np.linspace(0, r.max(), nb + 1); ib = np.clip(np.digitize(r, rb) - 1, 0, nb - 1)
        rc = 0.5 * (rb[:-1] + rb[1:])
        Vb = np.array([V[ib == k].mean() if (ib == k).any() else np.nan for k in range(nb)])
        gok = ~np.isnan(Vb); Vb = np.interp(rc, rc[gok], Vb[gok])
        dUdr = np.interp(r, rc, np.gradient(Vb, rc))
        return B[:, None, None] * np.eye(2, dtype=complex)[None] + pauli * 1j * dUdr[:, None, None] * sr
    def _dress_spinor(self, G, Bm, xp=None, solve_tri=None):
        """REUSABLE спинорный одетый пропагатор (§838/§839): GN_s = (I − G·Bm)⁻¹·G, блочный (n,2,n,2) — обобщение
        GN=(I−G·BN)⁻¹·G на спинорную вставку Bm (n,2,2). G нижнетреугольный (причинный), диагональные блоки eye2
        (G[x,x]=0) → блочная 2n×2n нижнетреугольная система, solve_triangular (CPU scipy / GPU cupyx). Каждая частица
        одевается своим Bm (спин-орбита). Общий для multi-particle марша (helium/lithium/pair): GN_s[x,sx,y,sy].
        xp/solve_tri — backend (§839); dtype наследуется от G (complex64 GPU / complex128 CPU)."""
        if xp is None: xp = np
        if solve_tri is None:
            from scipy.linalg import solve_triangular as solve_tri
        n = G.shape[0]; dt = G.dtype; eye2 = xp.eye(2, dtype=dt)
        GB = xp.einsum('xy,ysa->xysa', G, Bm)                                   # G[x,y]·Bm[y,s,a]
        M = xp.eye(2 * n, dtype=dt) - GB.transpose(0, 2, 1, 3).reshape(2 * n, 2 * n)
        RHS = (G[:, :, None, None] * eye2[None, None, :, :]).transpose(0, 2, 1, 3).reshape(2 * n, 2 * n)
        return solve_tri(M, RHS, lower=True).reshape(n, 2, n, 2)
    def _single_spin_dense(self, m, coupled, ref, U, raw, pauli, backend=None, dtype=None):
        """СПИН НА СЧЁТНОМ/ИЗОГНУТОМ ПОРЯДКЕ (§735 закрыт, §837; backend §843): 2-компонентный спинорный марш с временно́й
        G=Gm(m) (dense, count-order), вставка Bm=B·eye + pauli·i·U'(r)·(σ·r̂) — канонический член Паули σ·∇U (как _single_spin
        §735, но пропагатор Gm вместо matrix-free Джонстона; поле — вставка B=−2mV/ρ, механизм счётного порядка). Спин-орбита
        сдвигает уровень. O(N²) dense. backend='cpu'|'gpu' (§839 _march_backend, общий с helium/lithium/pair). Замена NotImplementedError §735."""
        xp, solve_tri, dt = _march_backend(backend, dtype)
        n = self.n; t = self.t; r = self.r; X = self.X; al = self.al; rho = self.rho
        V = self.UL if U is None else U; B = -2 * m * V / rho if coupled else np.zeros(n)
        G = xp.asarray(self.Gm(m), dtype=dt); Bm = xp.asarray(self._spinor_Bm(V, B, pauli), dtype=dt)
        src_t = np.abs(t - t.max() / 2) < 0.45 if self._path_order else t < 0.45
        kick = np.where(src_t, np.exp(-al * m * r), 0)
        src = xp.zeros((n, 2), dtype=dt); src[src_t, 0] = xp.asarray(kick[src_t], dtype=dt)   # спинор вверх
        phi = xp.zeros((n, 2), dtype=dt)
        for x in range(n):
            phi[x] = G[x, :x] @ src[:x]; src[x] += Bm[x] @ phi[x]
        if xp is not np: phi = xp.asnumpy(phi)
        if raw: return phi
        Y, dtb = self.chan(phi[:, 0], r, t); return self.read(Y, dtb, ref or m, 'одна μ=%.3f спин (счётный)' % m, *((0.6, 0.999) if ref else (0.7, 2.0)))
    def spinor_free(self, m, p0, x0=None, sigma=2.0, hel=+1, strip=0.0):
        """СВОБОДНЫЙ СПИНОРНЫЙ ПАКЕТ С ИНЕРЦИЕЙ (консолидация C5/G13 §832): направленный источник
        (гаусс × фаза e^{ip0·x}, спинор — собственное состояние спиральности σ·p̂0=hel) + марш Джонстона
        (верная инерция ω=√(k²+m²), C8 ✓) БЕЗ поля/вставки. Спинор 2-комп, пропагатор скалярный×eye —
        спиральность сохраняется (спин-импульс связь в начальном состоянии, свободный полёт не крутит спин).
        strip>0 — источник-полоса t<strip с множителем e^{−iωt} (положительная частота → бегущий пакет, как
        mir31-проекция 0.5(f+Hk/eps) и принцип G3 «источник-полоса»); strip=0 — начальный срез (минимальные события).
        Возвращает phi (n,2). Построения пакет/инерция/спин/импульс — в движке (не mir31-решётка/weyl4-архив)."""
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
        else: early = np.diff(ptr) == 0; drive = np.ones(n)   # начальный срез (как level §738)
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
        """(⟨x⟩(3), ⟨Σ⟩(3)) спинорного поля в окне [tlo,thi] — место/спин из движка (консолидация C5/G13)."""
        t = self.t; msk = np.ones(self.n, bool)
        if tlo is not None: msk &= t >= tlo
        if thi is not None: msk &= t < thi
        rho = (np.abs(phi) ** 2).sum(1) * msk; R = rho.sum()
        if R < 1e-30: return np.zeros(3), np.zeros(3)
        pos = np.array([(rho * self.X[:, j]).sum() / R for j in (1, 2, 3)])
        spin = np.array([np.real(np.einsum('xa,ab,xb->', phi[msk].conj(), S, phi[msk])) / R for S in (SX, SY, SZ)])
        return pos, spin
    def level(self, m, pauli=0.0, U=None, E0=None, nsh=6, R=None, H=None):
        """КАНОН атома из порядка (§33–39, порт atomorder31/World.level_order на единый движок, §738):
        самосогласованная вставка при энергии E: b=−(2EU−U²)/ρ (векторная связь), неподвижная точка ω(E)=E (_fixed_point).
        Источник — минимальные события (diff(ptr)==0); прибор — шаровые слои shell_channels + гармоническая инверсия level_hinv.
        pauli≠0 → спин σ·∇U (2-компонентный спинор). Поле V=self.UL (каноническое счётное) или внешнее U."""
        from goldlab.instruments import hinv as Hv
        from goldlab.instruments.hinv import _fixed_point
        n = self.n; t = self.t; r = self.r; X = self.X; rho = self.rho; c = self.c; ptr = self.ptr; lk = self.lk
        V = self.UL if U is None else U
        # matrix-free O(N): таблица Бесселя wg(τ²) (как World._acc), propagator по требованию — без N²-матрицы G (большой мир атома)
        umax = t.max()**2 + 1; du = umax / 200000; ug = np.arange(200001) * du; tau = np.sqrt(ug) + 1e-9
        wg = -m * j1(m * tau) / (4 * np.pi * tau)
        Rmax = r.max() if R is None else R; Hh = t.max() if H is None else H   # прибор как shell_channels: R/H цилиндра (не r.max/t.max)
        shells = np.linspace(0, Rmax, nsh + 1); sh = np.digitize(r, shells) - 1
        ed = np.arange(1.5, Hh - 0.3 + 1e-9, 0.5); kb = np.digitize(t, ed) - 1
        sv = (4 / 3 * np.pi * (shells[1:]**3 - shells[:-1]**3))
        def read(phi):
            Y = []
            for cc in range(nsh):
                ok = (sh == cc) & (kb >= 0) & (kb < len(ed) - 1); cnt = np.bincount(kb[ok], minlength=len(ed) - 1)
                v = (np.bincount(kb[ok], phi[ok].real, minlength=len(ed) - 1) + 1j * np.bincount(kb[ok], phi[ok].imag, minlength=len(ed) - 1)) / np.maximum(cnt, 1)
                Y.append(v * sv[cc])
            return Hv.level(np.array(Y), 0.5, 0.05, m)[0]
        # numba-марш _sweep (таблица Бесселя + связи + вставка, 2-компонентный) — как World._sweep, O(N·deg) быстро (§739)
        lw = np.full(ptr[-1], c)   # вес связей (однородная плотность ρ)
        f2 = np.zeros((n, 2), complex); f2[np.diff(ptr) == 0, 0] = 1.0   # минимальные события, спинор вверх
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
    def chan(self, vals, dist, tim, nsh=5, Rmax=5.0, dtb=0.5):
        from goldlab.instruments import hinv as Hv
        return Hv.bin_shells(vals, dist, tim, nsh, Rmax, dtb)   # ЕДИНЫЙ бинning читателя (§728)
    def read(self, Y, dtb, target, tag, lo=0.7, hi=2.0, verbose=True):
        from goldlab.instruments import hinv as Hv
        k0 = int(1.5 / dtb); om, ga, w = Hv.pencil(Y[:, k0:-1], dtb, 10); ok = (np.abs(om) > lo * target) & (np.abs(om) < hi * target) & (np.abs(ga) < 0.3)
        if verbose: print('      %s моды: ' % tag + ' '.join('%+.3f/%+.2f/%.2g' % (o, g, a_) for o, g, a_ in zip(om, ga, w)), flush=True)
        return abs(om[np.nonzero(ok)[0][0]]) if ok.any() else np.nan
    def single(self, m, coupled, ref=None, U=None, raw=False, pauli=0.0, backend=None, dtype=None):
        """1 частица массы m в поле V (self.UL ядра или внешнее U). B=−2mV/ρ — фаза на шагах (механизм G1).
        raw=True → амплитуда phi на событиях (для плотности |phi|², самосогласованность F §729). U override — для unified F.
        pauli≠0 → спин-орбита σ·∇U (канон Паули §36, §735), 2-компонентный спинор.
        Плоский координатный мир → matrix-free O(N)-марш _single_mf (пропагатор по требованию, §733/734); изогнутый path-order / счётный TAU → временная G."""
        if not self._path_order and not self.TAU_COUNT: return self._single_mf(m, coupled, ref, U, raw, pauli)
        if pauli: return self._single_spin_dense(m, coupled, ref, U, raw, pauli, backend, dtype)   # §735 закрыт (§837): спинорный dense-G марш; backend §843
        xp, solve_tri, dt = _march_backend(backend, dtype)   # §844: скалярный dense-G марш на общем backend
        n = self.n; t = self.t; r = self.r; al = self.al; rho = self.rho
        V = self.UL if U is None else U; B = -2 * m * V / rho if coupled else np.zeros(n)
        G = xp.asarray(self.Gm(m), dtype=dt); B = xp.asarray(B, dtype=dt)
        src_t = np.abs(t - t.max() / 2) < 0.45 if self._path_order else t < 0.45   # изогнутый diamond: источник в центре (t≈h), не в нижнем tip (§731)
        src = xp.asarray(np.where(src_t, np.exp(-al * m * r), 0), dtype=dt); phi = xp.zeros(n, dtype=dt)
        for x in range(n): phi[x] = G[x, :x] @ src[:x]; src[x] += B[x] * phi[x]
        if xp is not np: phi = xp.asnumpy(phi)
        if raw: return phi
        Y, dtb = self.chan(phi, r, t); return self.read(Y, dtb, ref or m, 'одна μ=%.3f%s' % (m, ' +поле' if coupled else ''), *((0.6, 0.999) if ref else (0.7, 2.0)))
    def single_by_sort(self, sort, m=None, coupled=None, ref=None, raw=False):
        """СПИН/ЦВЕТ ИЗ СОРТА (§761): опыт кладёт сорт (начальные данные), движок САМ применяет нужную физику —
        фермион → спин (Паули), кварк → цвет (single_color), бозон/свет → скаляр. Не ручка pauli и не выбор метода опытом.
        Масса m — с кристалла (particle.crystal_mass), если не задана. coupled — по галочке поля (self.field)."""
        from goldlab.world import particle
        if m is None: m = particle.crystal_mass(sort)
        if coupled is None: coupled = self.field
        if has_color(sort):
            return self.single_color(m, raw=raw)
        return self.single(m, coupled, ref=ref, raw=raw, pauli=spin_of(sort))
    def ym_field(self, beta=None, nsweep=80, seed=7, sea=False, m=0.1, nup=400, backend=None, dtype=None):
        """ДИНАМИЧЕСКОЕ YM-поле на связях кристалла из САМОДЕЙСТВИЯ (§753, physics/ymcrystal): тепловая баня по причинным ромбам,
        β из геометрии (§746) если не задан. Поле живёт по своим уравнениям (действие Вильсона), не фиксированный фон — для марша.
        sea=True (§787, C3→G4): ансамбль весится фермионным det M[U] (море, det-Metropolis ymcrystal.sea_metropolis) —
        полная КХД = самодействие + динамические кварки; diag (плакет квенч/динам/сдвиг/принятие) в self._sea_diag.
        backend='cpu'|'gpu' + dtype (§846): GPU cupy complex64 / CPU complex128/64 (heatbath/море)."""
        from goldlab.physics import ymcrystal as YC
        g = YC.crystal_graph(self.X, self.rho)
        if beta is None: beta, _, _ = YC.beta_from_geometry()
        if sea:
            Uu, self._sea_diag = YC.sea_metropolis(g, beta, m, nup=nup, seed=seed, nsweep=nsweep, backend=backend, dtype=dtype)
        else:
            Uu = YC.heatbath(g, beta, nsweep, seed, backend=backend, dtype=dtype); self._sea_diag = None
        return Uu, g, beta
    def static_potential(self, beta=0.2, nsweep=10, nconf=3, nhit=0, seed0=7, backend=None, dtype=None):
        """СТАТИЧЕСКИЙ ПОТЕНЦИАЛ V(R) / СТРУНА на кристалле (§790–795, C3) — метод движка: заселённые цветовые источники
        + времениподобные линии Вильсона (причинные цепи вверх), коррелятор ⟨TrL1·TrL2*⟩/9 по разносу R → V(R), Корнелл A+σR−e/R.
        Build-then-read (§778): nconf конфигураций ym_field (стоимость) → усреднение чтения V(R), jackknife-ошибка σ.
        Конфайнящий режим β≈0.2 (⟨P⟩≈0.67); β=0.5 — слабая связь, струна мала (§793). Мир-цилиндр (постоянное сечение) для источников.
        numba-scatter баня (§795). Возвращает dict(R, V, Verr, N, sigma, sigma_err, e, rise, nsrc, plaquette)."""
        from goldlab.physics import ymcrystal as YC
        xp, _ = YC._ym_backend(backend, dtype, fast='cpu')   # струна: баня-доминирована, быстрый путь CPU (§846/§848)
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
        """ЦВЕТНОЙ МАРШ (§752, G4/C3) — механизм color31.build_W на движке: цветная фаза на связях = неабелев обобщение
        ЭМ-фазы e^{−iŪΔT}. Поле из закрутки нормалей кристалла (nonab, 6 тонких → so(6)≅su(4), цветной блок 4):
        A4=B†spin_rep(A6)B, перенос по связи U4=expm(−Σ Ā4·ΔX) (Ā4=(A4[I]+A4[J])/2 — как ЭМ Ū), Phi=c·U4 на связях,
        вставка Bz=−(m²−F4)/ρ, одетый propagator K=(I−Phi·Bz)⁻¹·Phi, частица = положительная часть iΔ.
        Ulink (E×3×3 SU(3)) + eidx — ДИНАМИЧЕСКОЕ YM-поле из самодействия (§753, ym_field): перенос по связям берётся из него
        (SU(3) цветной блок SU(4), лептон расцеплен), поле живёт по своим уравнениям, не фиксированный фон.
        Наблюдаемое — заряд Вонга q(t)=Im⟨ψ,F̂ψ⟩/|ψ|² (цвет прецессирует относительно поля). Не новый марш — перенос color31 в движок."""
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
                    U4 = np.eye(Nc, dtype=complex); U4[:3, :3] = Ulink[eidx[(int(y), int(x))]]   # динамическое YM-поле (SU(3) цветной блок)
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
        t0 = t.min() + 1.0; x0 = 0.0; col = np.array([1, 1j, 0, 0]) / np.sqrt(2)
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
    def pair(self, m1, m2, coupled, kap=1j, blk=256, ref=None, vtx=None, raw=False, backend=None, dtype=None):
        """P×P-пара (свободная/обмен на связях). backend='cpu'|'gpu' (§844, общий _march_backend): GPU cupy complex64
        resident Vm, CPU complex128/64. matrix-free вариант — pair_mf (§766, numba, не хранит G)."""
        xp, solve_tri, dt = _march_backend(backend, dtype)
        n = self.n; t = self.t; r = self.r; X = self.X; al = self.al; rho = self.rho; c = self.c; LS = self.LS; Dl = self.Dl
        vtx = m1 * m2 if vtx is None else vtx
        Cb, L, TAU = self._dense_order(); G1 = self._Gm_from(m1, Cb, L, TAU); G2T = self._Gm_from(m2, Cb, L, TAU).T.copy(); del Cb, TAU   # временные G/L для BLAS-марша (§734)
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
                if coupled: Vm[x1, :] += (LS * 16 * np.pi * vtx * al * 0.5 * c / rho**2 * psi[lk_]) @ G2T[lk_, :]
                vals.append(psi[band]); dists.append(r12); tims.append(0.5 * (t[x1] + t[band]))
        vals_cat = xp.concatenate(vals)
        if xp is not np: vals_cat = xp.asnumpy(vals_cat)
        Y, dtb = self.chan(vals_cat, np.concatenate(dists), np.concatenate(tims))
        if raw: return Y, dtb
        return self.read(Y, dtb, ref or (m1 + m2), 'пара %.3f+%.3f%s' % (m1, m2, ' +поле' if coupled else ''), *((0.6, 0.999) if ref else (0.7, 2.0)))
    def pair_mf(self, m1, m2, coupled, ref=None, vtx=None, raw=False, backend=None, dtype=None, mw=None):
        """MATRIX-FREE пара (§766): пропагаторы G1/G2 НЕ хранятся — функция интервала, по таблице на лету
        (_grow_row строка G1 O(N) × Vm через BLAS; _prop_apply применение G2 к источнику по носителю). Память: Vm N²
        + соседи/таблицы O(N), без G1/G2/Cb/TAU (~5 N² → ~1 N²) — больший мир не OOM. Время N³ — кубическая природа
        обмена (BLAS); для малого N плотный pair быстрее, pair_mf — ради памяти/большего мира. Сверка с pair (rel 8e-8).
        backend='cpu'|'gpu' (§847): CPU numba _grow_row/_prop_apply; GPU cupy complex64 Vm resident + векторные
        _grow_row_xp/_prop_apply_xp (связи — cupyx sparse CSR) — memory-bound row@Vm на GPU, больший мир без OOM.
        mw≠None — МАССИВНЫЙ обменный бозон (W/Z, G15): обмен подавляется множителем Юкавы e^{−mw·r} (короткодействие ~1/mw),
        статический предел массивного пропагатора; mw=None — прежний безмассовый обмен, обратная совместимость."""
        from scipy.special import j1
        xp, _, dt = _march_backend(backend, dtype); gpu = xp is not np
        n = self.n; t = self.t; r = self.r; X = np.ascontiguousarray(self.X); al = self.al; rho = self.rho; c = self.c; LS = self.LS; Dl = self.Dl
        vtx = m1 * m2 if vtx is None else vtx
        umax = (t.max() - t.min()) ** 2 + 1; du = umax / 200000
        ug = np.arange(200001) * du; tau = np.sqrt(ug) + 1e-9
        wg1 = np.ascontiguousarray(-m1 * j1(m1 * tau) / (4 * np.pi * tau)); wg2 = np.ascontiguousarray(-m2 * j1(m2 * tau) / (4 * np.pi * tau))
        lw = np.full(len(self.lk), c)
        nbr = [[] for _ in range(n)]                       # соседи по связям (обе стороны), разреженно O(N)
        for x in range(n):
            for e in range(self.ptr[x], self.ptr[x + 1]):
                y = self.lk[e]; nbr[x].append(y); nbr[y].append(x)
        nbr = [np.array(sorted(set(v)), dtype=np.int64) for v in nbr]
        if gpu:
            Xg = xp.asarray(X, dtype=xp.float32); wg1g = xp.asarray(wg1, dtype=dt); wg2g = xp.asarray(wg2, dtype=dt)   # координаты вещественные (интервал u real)
            lk_g = xp.asarray(self.lk); lw_g = xp.asarray(lw, dtype=dt)
            from cupyx.scipy.sparse import csr_matrix
            Asp = csr_matrix((lw_g, lk_g, xp.asarray(self.ptr)), shape=(n, n))   # связи: Asp@source = Σ lw·source[lk]
            Vm = xp.zeros((n, n), dtype=dt)
        else:
            Vm = np.zeros((n, n), complex)
        vals = []; dists = []; tims = []
        coeff = LS * 16 * np.pi * vtx * al * 0.5 * c / rho**2
        for x1 in range(n):
            if gpu:
                psi = _grow_row_xp(Xg, x1, wg1g, du, self.ptr, lk_g, lw_g, xp) @ Vm   # строка G1 на GPU × Vm resident
            else:
                psi = _grow_row(X, x1, wg1, du, self.ptr, self.lk, lw) @ Vm   # строка G1 на лету O(N) × Vm через BLAS
            band = np.nonzero(np.abs(t - t[x1]) < Dl / 2)[0]
            r12 = np.linalg.norm(X[band, 1:] - X[x1, 1:], axis=1); S = np.zeros(len(band), dt)
            if t[x1] < 0.45: S += np.exp(-al * m1 * r[x1]) * np.where(t[band] < 0.45, np.exp(-al * m2 * r[band]), 0)
            if gpu:
                source = xp.zeros(n, dtype=dt); source[band] = xp.asarray(S)
                if coupled:
                    if mw is None:
                        lk_ = nbr[x1]; source[lk_] += coeff * psi[lk_]
                        sup = np.union1d(band, lk_).astype(np.int64)
                    else:                                    # массивный W/Z: Юкава-подавление e^{−mw·r}
                        lk_ = nbr[x1]
                        rlk = xp.linalg.norm(Xg[lk_, 1:] - Xg[x1, 1:], axis=1)
                        source[lk_] += coeff * xp.exp(-mw * rlk) * psi[lk_]
                        sup = np.union1d(band, lk_).astype(np.int64)
                else:
                    sup = band.astype(np.int64)
                Vm[x1, :] = _prop_apply_xp(Xg, sup, source, wg2g, du, Asp, xp)
            else:
                source = np.zeros(n, complex); source[band] = S
                if coupled:
                    if mw is None:
                        lk_ = nbr[x1]; source[lk_] += coeff * psi[lk_]
                        sup = np.union1d(band, lk_).astype(np.int64)
                    else:                                    # массивный W/Z: Юкава-подавление обмена e^{−mw·r} (короткодействие ~1/mw)
                        lk_ = nbr[x1]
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
    def pair_color(self, mq, alpha_s=0.4, CF=4.0 / 3, raw=False, ref=None, backend=None, dtype=None):
        """ЦВЕТНОЙ ПАРНЫЙ МАРШ (§797, G4/C3) — кварконий q-q̄: глюонный обмен = цветной Кулон −C_F·α_s/r.
        Обобщение pair_mf (§766): та же P×P-лестница обмена на связях, вершина ЦВЕТНАЯ (C_F·α_s вместо EM α),
        цветной синглет q-q̄. Связь цветного Кулона B=(C_F·α_s)²·μ/2, μ=mq/2; струна (конфайнмент) — статический
        потенциал static_potential (§790–795) отдельно. НЕ новый марш — цветная вершина на каноническом pair_mf
        (vtx·al = C_F·α_s·mq² заменяет EM me·mp·α). Прежний кварконий на СРЕЗЕ — mol31s (§6, K⁻²+K⁻⁴); здесь МАРШ.
        backend='cpu'|'gpu' (§847, pair_mf): GPU выгоден на большом мире (memory-bound), малый N — CPU."""
        vtx = gluon_vtx(mq, alpha_s, CF) / self.al                   # ЕДИНАЯ глюонная вершина (§802): vtx·al = C_F·α_s·mq²
        wp0 = self.pair_mf(mq, mq, False, backend=backend, dtype=dtype)   # свободная пара: ref=None → широкое окно (порог/разрез, не полюс §718)
        wp1 = self.pair_mf(mq, mq, True, ref=wp0, vtx=vtx, backend=backend, dtype=dtype)   # связана цветным обменом, окно от свободного порога
        return wp0, wp1                                              # B = wp0 − wp1 (как two_body_wc §45)
    def pair_weak(self, m, mw, gw, ref=None, backend=None, dtype=None):
        """СЛАБЫЙ ПАРНЫЙ МАРШ — МАССИВНЫЙ W/Z ОБМЕН (G15): обобщение pair_mf (mw≠None), обмен подавлен множителем
        Юкавы e^{−mw·r} — короткодействие ~1/mw (статический предел массивного пропагатора). Слабая вершина gw²·m²
        (vtx·al = gw²·m², как цветная C_F·α_s·mq²). V−A (§443/§66): W несёт левый слабый изоспин — обмен идёт по левой
        киральной половине (слабый заряд левого фермиона), правый W не чувствует; скалярный марш несёт векторную (зарядовую)
        часть V−A, полная киральная структура — спинорный слой. НЕ новый марш — массивная вершина на каноническом pair_mf.
        Возвращает (wp0, wp1), B=wp0−wp1; при большом mw связь мала (предел pencil §771)."""
        vtx = gw * gw * m * m / self.al                            # слабая вершина: vtx·al = gw²·m²
        wp0 = self.pair_mf(m, m, False, backend=backend, dtype=dtype)
        wp1 = self.pair_mf(m, m, True, ref=wp0, vtx=vtx, mw=mw, backend=backend, dtype=dtype)
        return wp0, wp1
    def pair_by_sort(self, sort1, sort2, m1=None, m2=None, alpha_s=0.4, ref=None, backend=None, dtype=None):
        """ПАРА ПО СОРТУ (§802, единый цвет): опыт кладёт сорта, движок САМ применяет цвет — оба кварка → глюонный
        обмен (единая вершина gluon_vtx), иначе EM-пара. Единый механизм цвета по сорту (паттерн single_by_sort §761),
        не отдельные _color методы. Возвращает (wp0, wp1), B=wp0−wp1."""
        from goldlab.world import particle
        if m1 is None: m1 = particle.crystal_mass(sort1)
        if m2 is None: m2 = particle.crystal_mass(sort2)
        if has_color(sort1) and has_color(sort2):
            return self.pair_color(m1, alpha_s=alpha_s, ref=ref, backend=backend, dtype=dtype)   # цветной обмен (единая вершина)
        wp0 = self.pair_mf(m1, m2, False, backend=backend, dtype=dtype)
        wp1 = self.pair_mf(m1, m2, True, ref=wp0, backend=backend, dtype=dtype)
        return wp0, wp1
    def pair_spin(self, m1, m2, coupled=True, pauli=0.0, blk=128, ref=None, vtx=None, htime=False, backend=None, dtype=None, spin_proj=None, source='triplet+', ss=-1.0, U=None):
        """СПИНОВАЯ ПАРА (§842, многокварковый спин G13) — 2 частицы КАЖДЫЙ 2-спинор, P×P БЕЗ ядра (свободная пара/
        кварконий). Спин связывает ОБМЕН: фермионная антисимметрия direct−swap (ss=−1) даёт синглет S=0 ниже триплета
        S=1 (как H₂ §807/FCI δσ+детерминанты). Reusable-ядро: свободные спинорные пропагаторы G1_s/G2_s (scalar×eye,
        спин-орбита опционально pauli через _dress_spinor), Vm[x1,s1,x2,s2], источник singlet/triplet (§840).
        Обменная вершина coeff·(direct + ss·swap): direct=psi[l,s1,s2]·G2[x2,l], swap=psi[l,s2,s1]·G2[x2,l] (перестановка
        спинов). ss=−1 (фермион): синглет coeff 2× триплета → синглет ниже (связаннее). spin_proj='all' → каналы
        {up,singlet,triplet0,+,-}. backend='cpu'|'gpu' (§839). pauli=0 без спин-орбиты (спин-обмен чистый)."""
        import time
        from goldlab.instruments import hinv as Hv
        xp, solve_tri, dt = _march_backend(backend, dtype)
        n = self.n; t = self.t; r = self.r; X = self.X; al = self.al; rho = self.rho; c = self.c; LS = self.LS; Dl = self.Dl
        vtx = m1 * m2 if vtx is None else vtx
        Cb, L, TAU = self._dense_order(); G1 = self._Gm_from(m1, Cb, L, TAU); G2 = self._Gm_from(m2, Cb, L, TAU); del Cb, TAU
        G1 = xp.asarray(G1, dtype=dt); G2 = xp.asarray(G2, dtype=dt); eye2 = xp.eye(2, dtype=dt)
        if pauli:
            V = self.UL if U is None else U
            G1_s = self._dress_spinor(G1, xp.asarray(self._spinor_Bm(V, np.zeros(n), pauli), dtype=dt), xp, solve_tri)
            G2_s = self._dress_spinor(G2, xp.asarray(self._spinor_Bm(V, np.zeros(n), pauli), dtype=dt), xp, solve_tri)
        else:
            G1_s = xp.einsum('xy,ab->xayb', G1, eye2); G2_s = xp.einsum('xy,ab->xayb', G2, eye2)   # свободные спин-диагональ
        Vm = xp.zeros((n, 2, n, 2), dtype=dt); vals = []; dists = []; tims = []
        coeff = LS * 16 * np.pi * vtx * al * 0.5 * c / rho**2; _tm = time.time()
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
                    psi = Pblk[x1 - b0]   # (x2,s1,s2)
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
                        Vm[x1] += coeff * (direct + ss * swap)   # ss=−1 фермионная антисимметрия: синглет ниже триплета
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
    def helium(self, me, Z=2.0, ee=True, blk=256, ref=None, htime=False, vtx_ee=None, U=None, backend=None, dtype=None):
        """2 электрона + ядро Z: e–N фаза из счёта (одетый пропагатор GN=(I−G·diag(BN))⁻¹·G), e–e обмен на связях (−).
        Основная мода = наименьшая |ω| ниже порога 2me (§724). ee=False → 2 независимых H-подобных.
        vtx_ee — переопределение вершины обмена (цвет §801: helium_color задаёт глюонную +C_F·α_s); None → EM (−me²·al).
        U — переопределение поля ядра (H₂ §808: 2-центровое поле); None → self.UL (одно ядро).
        backend='cpu'|'gpu' (§844, общий _march_backend): GPU cupy complex64 resident Vm (~28×), CPU complex128/64."""
        import time
        from goldlab.instruments import hinv as Hv
        xp, solve_tri, dt = _march_backend(backend, dtype)
        n = self.n; t = self.t; r = self.r; X = self.X; al = self.al; rho = self.rho; c = self.c; LS = self.LS; Dl = self.Dl
        Cb, L, TAU = self._dense_order(); G = self._Gm_from(me, Cb, L, TAU); del Cb, TAU   # временные G/L для BLAS (§734)
        BN = -2 * me * Z * (self.UL if U is None else U) / rho
        G = xp.asarray(G, dtype=dt); BN = xp.asarray(BN, dtype=dt)
        _ts = time.time(); GN = solve_tri(xp.eye(n, dtype=dt) - G * BN[None, :], G, lower=True); _tsolve = time.time() - _ts
        G1 = GN; G2T = GN.T.copy(); Vm = xp.zeros((n, n), dtype=dt); vals = []; dists = []; tims = []
        coeff_ee = vtx_ee if vtx_ee is not None else -LS * 16 * np.pi * me * me * al * 0.5 * c / rho**2; _tm = time.time()
        for b0 in range(0, n, blk):
            b1 = min(n, b0 + blk); Pblk = G1[b0:b1, :b0] @ Vm[:b0, :] if b0 > 0 else xp.zeros((b1 - b0, n), dtype=dt)
            for x1 in range(b0, b1):
                psi = Pblk[x1 - b0] + (G1[x1, b0:x1] @ Vm[b0:x1, :] if x1 > b0 else 0)
                band = np.nonzero(np.abs(t - t[x1]) < Dl / 2)[0]
                r12 = np.linalg.norm(X[band, 1:] - X[x1, 1:], axis=1); S = np.zeros(len(band), dt)
                if t[x1] < 0.45: S += np.exp(-al * me * r[x1]) * np.where(t[band] < 0.45, np.exp(-al * me * r[band]), 0)
                lk_ = np.nonzero(L[x1, :] | L[:, x1])[0]; Vm[x1, :] = xp.asarray(S) @ G2T[band, :]
                if ee: Vm[x1, :] += (coeff_ee * psi[lk_]) @ G2T[lk_, :]
                vals.append(psi[band]); dists.append(r12); tims.append(0.5 * (t[x1] + t[band]))
        _tmarch = time.time() - _tm
        if htime: print('      [тайминг %s %s] solve e–N=%.2f с, марш P×P=%.2f с (N=%d)' % (backend, dt.__name__, _tsolve, _tmarch, n), flush=True)
        vals_cat = xp.concatenate(vals)
        if xp is not np: vals_cat = xp.asnumpy(vals_cat)
        Y, dtb = self.chan(vals_cat, np.concatenate(dists), np.concatenate(tims))
        k0 = int(1.5 / dtb); om, ga, w = Hv.pencil(Y[:, k0:-1], dtb, 10); target = 2 * me
        ok = (np.abs(om) > 0.5 * target) & (np.abs(om) < 0.999 * target) & (np.abs(ga) < 0.5)
        tag = 'гелий 2e+ядро%s' % (' +e–e' if ee else ' без e–e')
        if ok.any():
            idx = np.nonzero(ok)[0]; j = idx[np.argmin(np.abs(om[idx]))]
            print('      %s основная мода: ω=%+.3f γ=%+.2f (все: %s)' % (tag, om[j], ga[j], ' '.join('%+.3f/%+.2f' % (o, g_) for o, g_ in zip(om, ga))), flush=True)
            return abs(om[j])
        print('      %s: связанных мод ниже порога нет' % tag, flush=True); return np.nan
    def helium_spin(self, me, Z=2.0, ee=True, pauli=1.0, blk=128, ref=None, htime=False, vtx_ee=None, U=None, backend=None, dtype=None, spin_proj=None, source='triplet+'):
        """СПИНОВЫЙ ГЕЛИЙ (§838/§839, многокварковый спин G13) — 2 электрона + ядро Z, КАЖДЫЙ электрон 2-спинор.
        Reusable-ядро: _spinor_Bm (одно-частичная вставка Bm=B·eye+pauli·i·U'·σ·r̂) + _dress_spinor (спинорный одетый
        пропагатор GN_s=(I−G·Bm)⁻¹·G, блочный). Марш P×P со спинорными индексами Vm[x1,s1,x2,s2]: e–N одевание обоих
        электронов через GN_s, e–e обмен на связях связывает спины. Основная мода ниже порога 2me; спин-орбита
        расщепляет синглет/триплет (S=0→сдвиг 0, S=1→расщепление). pauli=0 → скалярный helium (проверка).
        backend='cpu'|'gpu' (§839): GPU cupy resident Vm + complex64 (memory-bound марш, пропускная способность VRAM);
        CPU numpy complex128 (точно) / complex64 (большие миры). dtype override. Ядро reusable для lithium_spin/pair_spin.
        spin_proj (§840): None → основная мода канала «электрон1 вверх» (float, как §838/839); 'all' → dict спиновых
        каналов {up, singlet(S=0), triplet0/+/- (S=1)} → (om,ga,w) моды каждого (проекция 2-спинорной амплитуды psi[s1,s2]
        на синглет (↑↓−↓↑)/√2 / триплет (↑↓+↓↑)/√2, ↑↑, ↓↓ — много-фермионная спиновая структура, S=0→спин-орбита 0).
        source (§840): 'triplet+' (default §838, оба спина вверх ↑↑) | 'singlet' ((↑↓−↓↑)/√2 — основная 1s² S=0,
        спин-орбита L·S=0 при L=0 → сдвиг ≈0). Синглетный источник готовит S=0 для чистой проверки S=0→спин-орбита 0."""
        import time
        from goldlab.instruments import hinv as Hv
        xp, solve_tri, dt = _march_backend(backend, dtype)
        n = self.n; t = self.t; r = self.r; X = self.X; al = self.al; rho = self.rho; c = self.c; LS = self.LS; Dl = self.Dl
        Cb, L, TAU = self._dense_order(); G = self._Gm_from(me, Cb, L, TAU); del Cb, TAU
        V = self.UL if U is None else U; BN = -2 * me * Z * V / rho
        G = xp.asarray(G, dtype=dt); Bm = xp.asarray(self._spinor_Bm(V, BN, pauli), dtype=dt)
        _ts = time.time(); GN_s = self._dress_spinor(G, Bm, xp, solve_tri); _tsolve = time.time() - _ts
        G1_s = GN_s   # GN_s[x,sx,y,sy]: амплитуда частицы y,sy → x,sx (причинный, нижнетреугольный)
        Vm = xp.zeros((n, 2, n, 2), dtype=dt)   # layout (x1,s1,x2,s2) — смежный для BLAS matmul; GPU резидентно в VRAM
        Psi_full = xp.zeros((n, 2, n, 2), dtype=dt) if spin_proj == 'antisym' else None   # §849: распространённая psi[x1,x2] для антисимметризации
        vals = []; dists = []; tims = []
        coeff_ee = vtx_ee if vtx_ee is not None else -LS * 16 * np.pi * me * me * al * 0.5 * c / rho**2; _tm = time.time()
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
                    psi = Pblk[x1 - b0]   # (x2,s1,s2)
                band = np.nonzero(np.abs(t - t[x1]) < Dl / 2)[0]
                r12 = np.linalg.norm(X[band, 1:] - X[x1, 1:], axis=1); S = np.zeros(len(band), dt)
                if t[x1] < 0.45: S += np.exp(-al * me * r[x1]) * np.where(t[band] < 0.45, np.exp(-al * me * r[band]), 0)
                lk_ = np.nonzero(L[x1, :] | L[:, x1])[0]
                if source == 'singlet':   # §840: синглетный источник (↑↓−↓↑)/√2 — e1 вверх/e2 вниз (+) и e1 вниз/e2 вверх (−)
                    Vm[x1, 0, :, :] = xp.einsum('b,xsb->xs', xp.asarray(S), G1_s[:, :, band, 1], optimize=True)    # e1↑ e2↓
                    Vm[x1, 1, :, :] = -xp.einsum('b,xsb->xs', xp.asarray(S), G1_s[:, :, band, 0], optimize=True)   # e1↓ e2↑ (−)
                else:   # triplet+ (default §838): e1 вверх s1=0, e2 вверх sy=0; s1=1 — из e–e обмена
                    Vm[x1, 0, :, :] = xp.einsum('b,xsb->xs', xp.asarray(S), G1_s[:, :, band, 0], optimize=True)   # GN_s[x2,s2,band,0]
                if ee: Vm[x1] += coeff_ee * xp.einsum('lsa,xtla->sxt', psi[lk_], G1_s[:, :, lk_, :], optimize=True)   # (s1,x2,s2)
                vals.append(psi[band]); dists.append(r12); tims.append(0.5 * (t[x1] + t[band]))   # (nb,2,2) полная спин-матрица (§840 проекция)
                if Psi_full is not None: Psi_full[x1, :, band, :] = psi[band]   # §849: Psi[x1,s1,x2=band,s2] = psi[band] (nb,2,2)
        _tmarch = time.time() - _tm
        if htime: print('      [тайминг %s %s] dress spinor=%.2f с, марш P×P×spin=%.2f с (N=%d)' % (backend, dt.__name__, _tsolve, _tmarch, n), flush=True)
        vals_cat = xp.concatenate(vals)
        if xp is not np: vals_cat = xp.asnumpy(vals_cat)   # синхронизация с CPU только на выходе марша
        dists_cat = np.concatenate(dists); tims_cat = np.concatenate(tims); target = 2 * me
        def _modes(v):
            Y, dtb = self.chan(v, dists_cat, tims_cat); k0 = int(1.5 / dtb)
            return Hv.pencil(Y[:, k0:-1], dtb, 10)
        if spin_proj == 'all':   # §840: спиновые каналы — синглет S=0 / триплет S=1 (проекция psi[s1,s2])
            s2 = np.sqrt(2.0)
            chans = {'up': vals_cat[:, 0, :].sum(axis=1),
                     'singlet': (vals_cat[:, 0, 1] - vals_cat[:, 1, 0]) / s2,
                     'triplet0': (vals_cat[:, 0, 1] + vals_cat[:, 1, 0]) / s2,
                     'triplet+': vals_cat[:, 0, 0], 'triplet-': vals_cat[:, 1, 1]}
            return {name: _modes(v) for name, v in chans.items()}
        if spin_proj == 'antisym':   # §849: ПОЛНАЯ антисимметризация распространённой psi: A=Psi[x1,x2]−Psi[x2,x1] (оба порядка, отложенное чтение)
            A = Psi_full - Psi_full.transpose(2, 3, 0, 1)   # A[x1,s1,x2,s2] = Psi[x1,s1,x2,s2] − Psi[x2,s2,x1,s1]
            if xp is not np: A = xp.asnumpy(A)
            s2 = np.sqrt(2.0); va = {k: [] for k in ('singlet', 'triplet0', 'triplet+', 'triplet-')}; da = []; ta = []
            for x1 in range(n):
                band = np.nonzero(np.abs(t - t[x1]) < Dl / 2)[0]
                Ab = A[x1][:, band, :]   # numpy (s1,nb,s2)
                va['singlet'].append((Ab[0, :, 1] - Ab[1, :, 0]) / s2)
                va['triplet0'].append((Ab[0, :, 1] + Ab[1, :, 0]) / s2)
                va['triplet+'].append(Ab[0, :, 0]); va['triplet-'].append(Ab[1, :, 1])
                da.append(np.linalg.norm(X[band, 1:] - X[x1, 1:], axis=1)); ta.append(0.5 * (t[x1] + t[band]))
            da = np.concatenate(da); ta = np.concatenate(ta)
            def _modes_a(v):
                Y, dtb = self.chan(np.concatenate(v), da, ta); k0 = int(1.5 / dtb)
                return Hv.pencil(Y[:, k0:-1], dtb, 10)
            return {k: _modes_a(v) for k, v in va.items()}
        om, ga, w = _modes(vals_cat[:, 0, :].sum(axis=1))   # канал «электрон1 вверх» (как §838/839)
        ok = (np.abs(om) > 0.5 * target) & (np.abs(om) < 0.999 * target) & (np.abs(ga) < 0.5)
        tag = 'гелий спин 2e+ядро%s pauli=%.2f' % (' +e–e' if ee else ' без e–e', pauli)
        if ok.any():
            idx = np.nonzero(ok)[0]; j = idx[np.argmin(np.abs(om[idx]))]
            print('      %s основная мода: ω=%+.3f γ=%+.2f (все: %s)' % (tag, om[j], ga[j], ' '.join('%+.3f/%+.2f' % (o, g_) for o, g_ in zip(om, ga))), flush=True)
            return abs(om[j])
        print('      %s: связанных мод ниже порога нет' % tag, flush=True); return np.nan
    def helium_color(self, mq, alpha_s=0.4, Zc=2.0, CF=4.0 / 3, blk=256, htime=False, backend=None, dtype=None):
        """ЦВЕТНОЙ ГЕЛИЙ (§801, G4/C3) — многокварковый: 2 кварка + цветной источник Zc, глюонный обмен (цветной
        синглет, притяжение +C_F·α_s). Обобщение helium (§724): та же фаза из счёта (одетый GN) + обмен на связях,
        вершина ЦВЕТНАЯ (vtx_ee=+LS·16π·C_F·α_s·mq²·0.5·c/rho² вместо EM −me²·al). НЕ новый марш — цветная вершина
        на helium. Основная мода ниже порога 2mq. Кварконий (2 тела) — pair_color §797; здесь 3 тела (2q+источник)."""
        vtx_ee = self.LS * 16 * np.pi * gluon_vtx(mq, alpha_s, CF) * 0.5 * self.c / self.rho**2   # ЕДИНАЯ вершина (§802)
        return self.helium(mq, Z=Zc, ee=True, blk=blk, htime=htime, vtx_ee=vtx_ee, backend=backend, dtype=dtype)
    def helium_by_sort(self, sort, me=None, alpha_s=0.4, Zc=2.0, blk=256, htime=False, backend=None, dtype=None):
        """ГЕЛИЙ ПО СОРТУ (§802, единый цвет): опыт кладёт сорт, движок САМ применяет цвет — кварк → глюонный обмен
        (helium_color, единая вершина gluon_vtx), иначе EM-гелий. Единый механизм цвета по сорту (single_by_sort §761)."""
        from goldlab.world import particle
        if me is None: me = particle.crystal_mass(sort)
        if has_color(sort):
            return self.helium_color(me, alpha_s=alpha_s, Zc=Zc, blk=blk, htime=htime, backend=backend, dtype=dtype)
        return self.helium(me, Z=Zc, ee=True, blk=blk, htime=htime, backend=backend, dtype=dtype)
    def h2(self, me, Rsep, ee=True, blk=256, htime=False, r_n=1.0, backend=None, dtype=None):
        """МОЛЕКУЛА H₂ — 2 ядра + 2 электрона, марш P×P (§808, G25). Второе ядро — трубка |x−x2|<r_n,
        x2=(Rsep,0,0) на разносе Rsep; поле 2 центров UL_h2=UL+UL2 (count_field из порядка, каждый заряд единица,
        та же трубковая сумма §724). Марш helium с 2-центровым полем (Z=1 на ядро, e–e обмен −). Основная мода
        ниже порога 2me; энергия диссоциации E(H₂)−2E(H) — против одиночного H тем же маршем. Кристалл-нативно."""
        from goldlab.instruments.field import nucleus
        x2 = np.array([Rsep, 0.0, 0.0])
        nuc2 = np.nonzero(np.linalg.norm(self.X[:, 1:] - x2, axis=1) < r_n)[0]
        T = np.ptp(self.X[:, 0]); rho_bar = self.n / (np.pi * 4 / 3 * (self.r.max() ** 3) * T)
        g2 = np.zeros(self.n); g2[nuc2] = rho_bar * T / max(len(nuc2), 1)   # единица заряда/время, как nucleus
        UL2 = self._count_field_at(g2, nuc2, self.LAMG)
        return self.helium(me, Z=1.0, ee=ee, blk=blk, htime=htime, U=self.UL + UL2, backend=backend, dtype=dtype)
    def lithium(self, me, Z=3.0, ee=True, htime=False, vtx_ee=None, backend=None, dtype=None):
        """ЛИТИЙ 4 тела (§732): 3 электрона + ядро Z, e–N фаза из счёта (одетый GN), e–e обмен попарно (−).
        Марш P³ (амплитуда psi[x1,x2,x3], O(n⁴)) — малый мир; оптимальная иерархия/полоса — далее (§726).
        ee=False → 3 независимых H-подобных. Основная мода ниже порога 3me.
        vtx_ee — переопределение вершины обмена (цвет §803: lithium_color задаёт глюонную +C_F·α_s); None → EM (−me²·al).
        backend='cpu'|'gpu' (§844, общий _march_backend): GPU cupy complex64 resident Vm, CPU complex128/64."""
        import time
        from goldlab.instruments import hinv as Hv
        xp, solve_tri, dt = _march_backend(backend, dtype)
        n = self.n; t = self.t; r = self.r; X = self.X; al = self.al; rho = self.rho; c = self.c; LS = self.LS; Dl = self.Dl
        Cb, L, TAU = self._dense_order(); G = self._Gm_from(me, Cb, L, TAU); del Cb, TAU   # временные G/L для BLAS (§734)
        BN = -2 * me * Z * self.UL / rho
        G = xp.asarray(G, dtype=dt); BN = xp.asarray(BN, dtype=dt)
        GN = solve_tri(xp.eye(n, dtype=dt) - G * BN[None, :], G, lower=True)
        G1 = GN; G2 = GN; G3 = GN
        Vm = xp.zeros((n, n, n), dtype=dt); coeff_ee = vtx_ee if vtx_ee is not None else -LS * 16 * np.pi * me * me * al * 0.5 * c / rho**2
        nsh = 5; Rmax = 5.0; dtb = 0.5; nb = int(t.max() / dtb) + 1; sh = np.linspace(0, Rmax, nsh + 1)
        Y = np.zeros((nsh, nb), complex); Cnt = np.zeros((nsh, nb)); _tm = time.time()
        for x1 in range(n):
            psi = (G1[x1, :] @ Vm.reshape(n, n * n)).reshape(n, n)               # электрон 1 распространяет Vm[:,x2,x3]
            band = np.nonzero(np.abs(t - t[x1]) < Dl / 2)[0]
            w2 = np.where(t[band] < 0.45, np.exp(-al * me * r[band]), 0) if t[x1] < 0.45 else np.zeros(len(band))
            S = np.exp(-al * me * r[x1]) * np.outer(w2, w2) if t[x1] < 0.45 else np.zeros((len(band), len(band)))
            Vm[x1, :, :] = G2[:, band] @ xp.asarray(S, dtype=dt) @ G3[:, band].T   # электроны 2,3 распространяют источник
            if ee:
                lk_ = np.nonzero(L[x1, :] | L[:, x1])[0]
                if len(lk_):                                                     # e–e обмен 1–2 и 1–3 (§803, G2): структура КАК helium ee — пропагатор ОТ соседа y1 (G[:,lk_]@psi[lk_,:]), зритель — 3-й электрон; прежняя (sb,wu)-аппроксимация (пропагатор от band) давала неверный знак (EM притягивал). Векторизован, без gate t<0.45 (иначе расцеплен с модой)
                    Vm[x1, :, :] += coeff_ee * (G2[:, lk_] @ psi[lk_, :] + psi[:, lk_] @ G3[:, lk_].T)
            bb = psi[np.ix_(band, band)]
            if xp is not np: bb = xp.asnumpy(bb)
            rm = (r[x1] + r[band][:, None] + r[band][None, :]) / 3   # 2D каналы: средний радиус × время центра
            tc = (t[x1] + t[band][:, None] + t[band][None, :]) / 3
            bsh = np.digitize(rm, sh) - 1; kb = np.minimum((tc / dtb).astype(int), nb - 1); ok = (bsh >= 0) & (bsh < nsh)
            np.add.at(Y, (bsh[ok], kb[ok]), bb[ok]); np.add.at(Cnt, (bsh[ok], kb[ok]), 1)
        _tmarch = time.time() - _tm
        if htime: print('      [тайминг %s %s] литий марш P³=%.2f с (N=%d)' % (backend, dt.__name__, _tmarch, n), flush=True)
        Yv = Y / np.maximum(Cnt, 1) * (4 / 3 * np.pi * (sh[1:]**3 - sh[:-1]**3))[:, None]
        k0 = int(1.5 / dtb); om, ga, w = Hv.pencil(Yv[:, k0:-1], dtb, 10); target = 3 * me
        print('      литий все моды: %s' % ' '.join('%+.3f/%+.2f' % (o, g_) for o, g_ in zip(om, ga)), flush=True)
        ok = (np.abs(om) > 0.2 * target) & (np.abs(om) < 0.999 * target) & (np.abs(ga) < 0.5)
        tag = 'литий 3e+ядро%s' % (' +e–e' if ee else ' без e–e')
        if ok.any():
            idx = np.nonzero(ok)[0]; j = idx[np.argmin(np.abs(om[idx]))]
            print('      %s основная мода: ω=%+.3f γ=%+.2f (все: %s)' % (tag, om[j], ga[j], ' '.join('%+.3f/%+.2f' % (o, g_) for o, g_ in zip(om, ga))), flush=True)
            return abs(om[j])
        print('      %s: связанных мод ниже порога нет' % tag, flush=True); return np.nan
    def lithium_color(self, mq, alpha_s=0.4, Zc=3.0, CF=4.0 / 3, htime=False, backend=None, dtype=None):
        """ЦВЕТНОЙ ЛИТИЙ (§803, G4/C3) — многокварковый: 3 кварка + цветной источник Zc, глюонный обмен (цветной
        синглет, притяжение +C_F·α_s). Обобщение lithium (§732): та же фаза из счёта (одетый GN) + попарный обмен
        на связях, вершина ЦВЕТНАЯ (vtx_ee=+LS·16π·C_F·α_s·mq²·0.5·c/rho² вместо EM −me²·al). НЕ новый марш — цветная
        вершина на lithium. Основная мода ниже порога 3mq. Кварконий (2 тела) — pair_color §797; цветной гелий
        (2q+источник) — helium_color §801; здесь 4 тела (3q+источник). Марш P³ O(n⁴) — малый мир (H=8 R=2.5)."""
        vtx_ee = self.LS * 16 * np.pi * gluon_vtx(mq, alpha_s, CF) * 0.5 * self.c / self.rho**2   # ЕДИНАЯ вершина (§802)
        return self.lithium(mq, Z=Zc, ee=True, htime=htime, vtx_ee=vtx_ee, backend=backend, dtype=dtype)
    def lithium_by_sort(self, sort, me=None, alpha_s=0.4, Zc=3.0, htime=False, backend=None, dtype=None):
        """ЛИТИЙ ПО СОРТУ (§803, единый цвет): опыт кладёт сорт, движок САМ применяет цвет — кварк → глюонный обмен
        (lithium_color, единая вершина gluon_vtx), иначе EM-литий. Единый механизм цвета по сорту (single_by_sort §761)."""
        from goldlab.world import particle
        if me is None: me = particle.crystal_mass(sort)
        if has_color(sort):
            return self.lithium_color(me, alpha_s=alpha_s, Zc=Zc, htime=htime, backend=backend, dtype=dtype)
        return self.lithium(me, Z=Zc, ee=True, htime=htime, backend=backend, dtype=dtype)
    def lithium_spin(self, me, Z=3.0, ee=True, pauli=1.0, ref=None, htime=False, vtx_ee=None, U=None, backend=None, dtype=None):
        """СПИНОВЫЙ ЛИТИЙ (§841, многокварковый спин G13) — 3 электрона + ядро Z, КАЖДЫЙ 2-спинор, марш P³.
        Reusable-ядро helium_spin (§838/§839): _spinor_Bm + _dress_spinor (GN_s=(I−G·Bm)⁻¹·G блочный), e–N одевание
        всех трёх через GN_s, e–e обмен 1–2/1–3 на связях (структура КАК скалярный lithium §803 + спинорные индексы).
        Амплитуда Vm[x1,s1,x2,s2,x3,s3] (8n³ complex; complex64 N=594 ~13.4 ГБ влезает в GPU 16 ГБ / CPU 32 ГБ — FP32
        снимает стену 27 ГБ complex128). Источник все спины вверх (s1=s2=s3=0); чтение канал «все вверх». pauli=0 →
        ТОЧНО скалярный lithium (проверка); pauli=1 → спин-орбита сдвигает моды. backend='cpu'|'gpu' (§839)."""
        import time
        from goldlab.instruments import hinv as Hv
        xp, solve_tri, dt = _march_backend(backend, dtype)
        n = self.n; t = self.t; r = self.r; X = self.X; al = self.al; rho = self.rho; c = self.c; LS = self.LS; Dl = self.Dl
        Cb, L, TAU = self._dense_order(); G = self._Gm_from(me, Cb, L, TAU); del Cb, TAU
        V = self.UL if U is None else U; BN = -2 * me * Z * V / rho
        G = xp.asarray(G, dtype=dt); Bm = xp.asarray(self._spinor_Bm(V, BN, pauli), dtype=dt)
        _ts = time.time(); GN_s = self._dress_spinor(G, Bm, xp, solve_tri); _tsolve = time.time() - _ts
        G1_s = G2_s = G3_s = GN_s   # (n,2,n,2) одетый спинорный пропагатор (все электроны одинаковы)
        Vm = xp.zeros((n, 2, n, 2, n, 2), dtype=dt)   # (x1,s1,x2,s2,x3,s3) 8n³; GPU резидентно в VRAM
        coeff_ee = vtx_ee if vtx_ee is not None else -LS * 16 * np.pi * me * me * al * 0.5 * c / rho**2
        nsh = 5; Rmax = 5.0; dtb = 0.5; nb = int(t.max() / dtb) + 1; sh = np.linspace(0, Rmax, nsh + 1)
        Y = np.zeros((nsh, nb), complex); Cnt = np.zeros((nsh, nb)); _tm = time.time()
        for x1 in range(n):
            # psi[x2,s1,s2,x3,s3] = G1_s[x1,s1,y,sy]·Vm[y,sy,x2,s2,x3,s3] (электрон 1 распространяет Vm)
            if x1 > 0:
                psi = (G1_s[x1, :, :x1, :].reshape(2, 2 * x1) @ Vm[:x1].reshape(2 * x1, 4 * n * n)).reshape(2, n, 2, n, 2).transpose(1, 0, 2, 3, 4)
            else:
                psi = xp.zeros((n, 2, 2, n, 2), dtype=dt)
            band = np.nonzero(np.abs(t - t[x1]) < Dl / 2)[0]
            w2 = np.where(t[band] < 0.45, np.exp(-al * me * r[band]), 0) if t[x1] < 0.45 else np.zeros(len(band))
            S = np.exp(-al * me * r[x1]) * np.outer(w2, w2) if t[x1] < 0.45 else np.zeros((len(band), len(band)))
            S = xp.asarray(S, dtype=dt)
            # источник электроны 2,3 спин вверх (s2=s3=0), электрон 1 вверх (s1=0): GN_s[x,0,band,0]
            G2up = G2_s[:, 0, :, 0]; G3up = G3_s[:, 0, :, 0]   # (n,n) спин-диагональ вверх-вниз
            Vm[x1, 0, :, 0, :, 0] = G2up[:, band] @ S @ G3up[:, band].T
            if ee:
                lk_ = np.nonzero(L[x1, :] | L[:, x1])[0]
                if len(lk_):
                    # обмен 1–2: GN_s[x2,s2,l,a]·psi[l,s1,a,x3,s3] (электрон 2 от соседа, электрон 3 зритель)
                    Vm[x1] += coeff_ee * xp.einsum('XSLA,LTAYZ->TXSYZ', G2_s[:, :, lk_, :], psi[lk_], optimize=True)
                    # обмен 1–3: GN_s[x3,s3,l,a]·psi[x2,s1,s2,l,a] (электрон 3 от соседа, электрон 2 зритель)
                    Vm[x1] += coeff_ee * xp.einsum('YZLA,XTSLA->TXSYZ', G3_s[:, :, lk_, :], psi[:, :, :, lk_, :], optimize=True)
            bb = psi[band, 0, 0, :, :][:, band, 0]   # канал «все спины вверх» (x2,x3 в band)
            if xp is not np: bb = xp.asnumpy(bb)
            rm = (r[x1] + r[band][:, None] + r[band][None, :]) / 3; tc = (t[x1] + t[band][:, None] + t[band][None, :]) / 3
            bsh = np.digitize(rm, sh) - 1; kb = np.minimum((tc / dtb).astype(int), nb - 1); ok = (bsh >= 0) & (bsh < nsh)
            np.add.at(Y, (bsh[ok], kb[ok]), bb[ok]); np.add.at(Cnt, (bsh[ok], kb[ok]), 1)
        _tmarch = time.time() - _tm
        if htime: print('      [тайминг %s %s] dress spinor=%.2f с, литий марш P³×spin=%.2f с (N=%d)' % (backend, dt.__name__, _tsolve, _tmarch, n), flush=True)
        Yv = Y / np.maximum(Cnt, 1) * (4 / 3 * np.pi * (sh[1:]**3 - sh[:-1]**3))[:, None]
        k0 = int(1.5 / dtb); om, ga, w = Hv.pencil(Yv[:, k0:-1], dtb, 10); target = 3 * me
        ok = (np.abs(om) > 0.2 * target) & (np.abs(om) < 0.999 * target) & (np.abs(ga) < 0.5)
        tag = 'литий спин 3e+ядро%s pauli=%.2f' % (' +e–e' if ee else ' без e–e', pauli)
        if ok.any():
            idx = np.nonzero(ok)[0]; j = idx[np.argmin(np.abs(om[idx]))]
            print('      %s основная мода: ω=%+.3f γ=%+.2f (все: %s)' % (tag, om[j], ga[j], ' '.join('%+.3f/%+.2f' % (o, g_) for o, g_ in zip(om, ga))), flush=True)
            return abs(om[j])
        print('      %s: связанных мод ниже порога нет' % tag, flush=True); return np.nan


# ---------------- ГЕОМЕТРИЯ ПОРЯДКА (§812, G14): вынесена в orderobs, re-export для совместимости (frame_symmetry31) ----------------
# Старый движок World+марши (legacy31) и связанные архивные опыты УДАЛЕНЫ (§814): замены — ExchangeWorld/contref/orderobs.
from goldlab.world.orderobs import (retina_world, nucleus, kick, axis_chain, radar, order_channels, modes_any,
    dt_stencil, nv_of, observer_chain, chain_clock, radar_dist, anchor_frame, gps, procrustes_check, radar_channels)

