"""ПЕСОЧНИЦА И КОЛЛАЙДЕР НА ПОРЯДКЕ — «берёшь частицы и складываешь в мир» (журнал track31-doc §588).
Мир — тот же кристалл (world/core.crystal), но не хранится: события строятся потоком — только кусок у каждой частицы в каждый момент (как world/stream).
Частица — цепочка событий мира: в каждый кадр она переходит на событие в будущем конусе своего прошлого события, ближайшее к её ходу; если такого нет —
стоит (остановка — это и есть поворот массы). Сумма всех цепочек частицы — ровно её классический путь (§584), поэтому ход считается классически.
Закон один — счёт (world/law.py), в установившемся виде:
  заряды — −α·q₁q₂·(1 − e^{−Λr})/r (static31); цвет — нить σ·c·r с казимиром пары (colour11: кварк и антикварк того же цвета 4/3, два кварка разного цвета 2/3);
  тяготение — один знак у всех, −κ·m₁m₂·(1 − e^{−Λr})/r (темп от масс). Связи α, σ, κ — условия опыта (как в конструкторе).
Вершина (pair_vertex: событие забирает квант и выпускает два; биты сохраняются):
  частица + своя античастица в одном месте → два света (биты в сумме — ноль); свет с энергией выше 2m_e у заряда → пара e⁻e⁺;
  распады μ, τ → e/μ + νν̄ (поворот поколения — время жизни ∝ m⁻⁵, масштаб — условие опыта).
Массы фермионов — с кристалла (instruments.masses); W, Z, H, составные (протон, нейтрон, π, ядро гелия) — массы опыта, помечены.
Коллайдер: два пучка → каналы из битов (вершина сохраняет биты: f f̄ → f′ f̄′ через свет, вес — заряд² × число цветов, угол 1 + cos²θ) и пороги — массы кристалла;
адроны — струна цвета рвётся парами (scenes: разрыв струны целой парой). Отношение R = σ(адроны)/σ(μμ) = N_c·ΣQ² — проверка счёта вершины против опыта."""
import math
import numpy as np
from scipy.spatial import cKDTree
from goldlab.world.core import crystal, TAU, r_for_density
from goldlab.world.particle import SORTS, FAMILY, from_bits, crystal_mass
from goldlab.instruments.masses import use_in_world as _masses, dark_mass
from goldlab.physics.pdg import PARTICLES, LIFE, DECAY   # опытные массы/времена жизни/распады — единый справочник (A9, §646)
_masses()

MEV = 1000.0
COLORS = ['r', 'g', 'b']

def _cat():
    out = {}
    for s, (fam, gen) in SORTS.items():
        q = from_bits(FAMILY[fam]); m = crystal_mass(s) * MEV; kind = 'кварк' if q['colour'] else 'лептон'
        out[s] = dict(name=s, kind=kind, Q=float(q['Q']), colour=bool(q['colour']), mass=m, src='кристалл', gen=gen, bits=''.join(map(str, FAMILY[fam])), spin=0.5)
    for s, src in [('γ', 'поворот кадра тени'), ('g', 'поворот кадра тени (цвет)')]:   # безмассовые: поворот кадра тени (геометрия), не PDG
        out[s] = dict(name=s, kind='бозон', Q=0.0, colour=(s == 'g'), mass=0.0, src=src, gen=0, bits='—', spin=1.0, life=LIFE.get(s))
    for s, d in PARTICLES.items():                                                    # опытные массы W/Z/H/адроны/ядра — единый справочник physics/pdg (A9)
        out[s] = dict(name=s, kind=d['kind'], Q=float(d['Q']), colour=False, mass=d['mass'] * MEV, src=d['src'], gen=0, bits='—', spin=1.0 if d['kind'] == 'бозон' else 0.5, life=LIFE.get(s))
    out['D'] = dict(name='D', kind='тёмное', Q=0.0, colour=False, mass=dark_mass() * MEV,
                    src='майорановский фермион 0-формы (1, s=½); P_R=−1, масса 2·MG·τ⁻²⁰ (§616, §914)', gen=0, bits='—', spin=0.5, life=None)
    # Выращенные квантовые атомы 1–2 периодов Менделеева (H..Ne) + H₂ на 3+1 кристалле (resolvent K⁻² + FCI):
    mp = out['p']['mass']; me = out['e']['mass']
    _ATOM_SPEC = [
        ('H_atom',  'p',  1, 'atom_H',   'resolvent K⁻² (1s¹)'),
        ('He_atom', 'He', 2, 'helium',   'resolvent FCI (1s²)'),
        ('Li_atom', 'Li', 3, 'lithium',  'resolvent FCI (1s² 2s¹)'),
        ('Be_atom', 'Be', 4, 'beryllium','resolvent FCI (1s² 2s²)'),
        ('B_atom',  'B',  5, 'boron',    'resolvent FCI (1s² 2s² 2p¹)'),
        ('C_atom',  'C',  6, 'carbon',   'resolvent FCI (1s² 2s² 2p²)'),
        ('N_atom',  'N',  7, 'nitrogen', 'resolvent FCI (1s² 2s² 2p³)'),
        ('O_atom',  'O',  8, 'oxygen',   'resolvent FCI (1s² 2s² 2p⁴)'),
        ('F_atom',  'F',  9, 'fluorine', 'resolvent FCI (1s² 2s² 2p⁵)'),
        ('Ne_atom', 'Ne',10, 'neon',     'resolvent FCI (1s² 2s² 2p⁶)'),
        ('Na_atom', 'Na',11, 'sodium',   'resolvent FCI ([Ne] 3s¹)'),
        ('Mg_atom', 'Mg',12, 'magnesium','resolvent FCI ([Ne] 3s²)'),
        ('Al_atom', 'Al',13, 'aluminum', 'resolvent FCI ([Ne] 3s² 3p¹)'),
        ('Si_atom', 'Si',14, 'silicon',  'resolvent FCI ([Ne] 3s² 3p²)'),
        ('P_atom',  'P', 15, 'phosphorus','resolvent FCI ([Ne] 3s² 3p³)'),
        ('S_atom',  'S', 16, 'sulfur',   'resolvent FCI ([Ne] 3s² 3p⁴)'),
        ('Cl_atom', 'Cl',17, 'chlorine', 'resolvent FCI ([Ne] 3s² 3p⁵)'),
        ('Ar_atom', 'Ar',18, 'argon',    'resolvent FCI ([Ne] 3s² 3p⁶)'),
        ('K_atom',  'K', 19, 'potassium','resolvent FCI ([Ar] 4s¹)'),
        ('Ca_atom', 'Ca',20, 'calcium',  'resolvent FCI ([Ar] 4s²)'),
    ]
    for aname, nuc, Z_a, ckind, src_a in _ATOM_SPEC:
        out[aname] = dict(name=aname, kind='атом', Q=0.0, colour=False, mass=out[nuc]['mass'] + Z_a * me,
                          src=f'выращен ({src_a})', gen=0, bits='—', spin=0.5 if Z_a % 2 else 0.0, life=None, cloud_kind=ckind)
    out['H2_mol'] = dict(name='H2_mol', kind='атом', Q=0.0, colour=False, mass=2 * (mp + me) - 4.5e-6, src='выращена (resolvent FCI)', gen=0, bits='—', spin=0.0, life=None, cloud_kind='h2')
    for s in SORTS: out[s]['life'] = LIFE.get(s)
    return out

# LIFE/DECAY — единый справочник physics/pdg (импорт выше, A9); CAT = биты (фермионы, кристалл) + pdg.PARTICLES (опыт) + D (вывод)
CAT = _cat()

def catalog():
    return [dict(v) for v in CAT.values()]

# ---------- мир потоком: 3D-вид ----------
def world_view(mode='2+1', H=8.0, rho=1.0, cap=60000, shift=None, chain=True):
    """3D-вид мира. '2+1' — ромб |t| + |x| < H, ось t вверх; цвет — тень события (|тень|/r: 0 — центр окна, глубоко, 1 — край, «точка» §235).
    '3+1' — пространство в один момент (тонкий слой времени). Плюс самая длинная цепочка ромба (свободное падение)."""
    if mode == '2+1':
        r = r_for_density(rho, 3); X, S = crystal([(-H, H)] * 3, r, shift=shift, shadow=True); k = np.abs(X[:, 0]) + np.hypot(X[:, 1], X[:, 2]) < H
        X, S = X[k], S[k]
    else:
        r = r_for_density(rho, 4); X, S = crystal([(0.0, 0.35)] + [(-H, H)] * 3, r, shift=shift, shadow=True); k = np.linalg.norm(X[:, 1:], axis=1) < H; X, S = X[k], S[k]
    sh = np.linalg.norm(S, axis=1) / r; n = len(X)
    if n > cap:
        idx = np.random.default_rng(0).choice(n, cap, replace=False); X, sh = X[idx], sh[idx]
    out = dict(mode=mode, n=int(n), shown=int(len(X)), r=r, H=H, rho=rho, pts=np.round(X, 3).tolist(), shadow=np.round(sh, 3).tolist())
    if chain and mode == '2+1':
        ch = _longest_dp(X); out['chain'] = np.round(X[ch], 3).tolist() if len(ch) else []
    return out

def world_show(H=20.0, rho=1.0, cap=120000, t0=None, t1=None):
    """БОЛЬШОЙ МИР ДЁШЕВО В 3D (§780/G6): только формула кристалла (событие ⟺ тень в шаре), БЕЗ приборов/марша/чтения.
    Перечисление O(N) дёшево; дорогое чтение корреляций (N³) не нужно чтобы ПОКАЗАТЬ мир (§777/§778: мир считается и
    показывается быстро, эксперименты — отдельный запрос по требованию). ВСЕ события в диапазоне времени [t0,t1] → 3D (x,y,z),
    цвет — тень (глубина окна): постоянные структуры, живущие СКВОЗЬ время, проявляются плотными кластерами (§816).
    Узкий диапазон (t1≈t0+1) — срез момента; широкий — объём «вне времени». cap>0 — выборка для скорости (миллионы точек);
    cap=0 — целиком. Ползунок t1 + «▶ набрать» в студии — события набираются во времени от t0."""
    import time
    r4 = r_for_density(rho, 4); lo = -H if t0 is None else float(t0); hi = H if t1 is None else float(t1)
    te = time.time(); X, S = crystal([(-H, H)] * 4, r4, shadow=True); t_enum = time.time() - te
    te = time.time(); k = (X[:, 0] >= lo) & (X[:, 0] <= hi); Xs, Ss = X[k], S[k]; ns = int(len(Xs))
    if cap > 0 and ns > cap:
        idx = np.random.default_rng(0).choice(ns, cap, replace=False); Xs, Ss = Xs[idx], Ss[idx]
    sh = np.linalg.norm(Ss, axis=1) / r4; t_slice = time.time() - te
    return dict(n=int(len(X)), ns=ns, shown=int(len(Xs)), H=H, rho=rho, r=r4, t0=lo, t1=hi,
                pts=np.round(Xs[:, 1:], 3).tolist(), shadow=np.round(sh, 3).tolist(),
                t_enum=round(t_enum, 3), t_slice=round(t_slice, 3))

def _longest_dp(X, maxn=12000):
    """самая длинная цепочка от нижней вершины к верхней (ДП по времени; порядок — конус)."""
    if len(X) > maxn: return []
    o = np.argsort(X[:, 0]); Y = X[o]; n = len(Y); L = np.full(n, -10 ** 9); P = -np.ones(n, int); L[0] = 0
    for j in range(1, n):
        d = Y[j] - Y[:j]; ok = (d[:, 0] > 0) & (d[:, 0] ** 2 > (d[:, 1:] ** 2).sum(1)) & (L[:j] >= 0)
        if ok.any(): i = np.nonzero(ok)[0]; k = i[np.argmax(L[i])]; L[j] = L[k] + 1; P[j] = k
    j = n - 1; ch = []
    while j >= 0: ch.append(o[j]); j = P[j]
    return ch[::-1]

def light_cone(pt, H=8.0, rho=1.0):
    """события ромба 2+1 в будущем и прошлом выбранной точки (порядок — конус)."""
    r = r_for_density(rho, 3); X = crystal([(-H, H)] * 3, r); X = X[np.abs(X[:, 0]) + np.hypot(X[:, 1], X[:, 2]) < H]
    d = X - np.asarray(pt, float); tl = d[:, 0] ** 2 > (d[:, 1:] ** 2).sum(1)
    return dict(future=np.round(X[tl & (d[:, 0] > 0)], 3).tolist(), past=np.round(X[tl & (d[:, 0] < 0)], 3).tolist())

# ---------- песочница ----------
class Body:
    __slots__ = ('sort', 'anti', 'colour', 'm', 'q', 'x', 'p', 'alive', 'ev', 'trail', 'id', 'born', 'died', 'stops', 'steps')
    def __init__(self, sort, x, v=(0, 0, 0), anti=False, colour=None, pid=0, t=0.0):
        c = CAT[sort]; self.sort, self.anti, self.id = sort, bool(anti) and sort != 'D', pid; self.m = c['mass']; self.q = -c['Q'] if self.anti else c['Q']
        self.colour = (colour or 'r') if c['colour'] and sort != 'g' else ('g8' if sort == 'g' else None)
        self.x = np.array(x, float); v = np.array(v, float); sp = np.linalg.norm(v)
        if self.m == 0: v = v / sp if sp > 0 else np.array([1.0, 0, 0]); self.p = v * 1.0
        else:
            sp = min(sp, 0.995); v = v / max(np.linalg.norm(v), 1e-12) * sp if np.linalg.norm(v) > 0 else v; g = 1 / math.sqrt(1 - sp * sp); self.p = g * self.m * v
        self.alive = True; self.ev = np.array([t, *self.x]); self.trail = [[round(t, 3), *np.round(self.x, 3).tolist()]]; self.born = t; self.died = None; self.stops = 0; self.steps = 0
    def vel(self):
        if self.m == 0: return self.p / max(np.linalg.norm(self.p), 1e-12)
        return self.p / math.sqrt(self.m ** 2 + self.p @ self.p)
    def energy(self): return math.sqrt(self.m ** 2 + self.p @ self.p)
    def label(self):
        _ALBL = {
            'H_atom': 'атом H', 'He_atom': 'гелий He', 'Li_atom': 'литий Li', 'Be_atom': 'бериллий Be',
            'B_atom': 'бор B', 'C_atom': 'углерод C', 'N_atom': 'азот N', 'O_atom': 'кислород O',
            'F_atom': 'фтор F', 'Ne_atom': 'неон Ne', 'Na_atom': 'натрий Na', 'Mg_atom': 'магний Mg',
            'Al_atom': 'алюминий Al', 'Si_atom': 'кремний Si', 'P_atom': 'фосфор P', 'S_atom': 'сера S',
            'Cl_atom': 'хлор Cl', 'Ar_atom': 'аргон Ar', 'K_atom': 'калий K', 'Ca_atom': 'кальций Ca',
            'H2_mol': 'молекула H₂',
        }
        if self.sort in _ALBL: return _ALBL[self.sort]
        return ('анти-' if self.anti and self.sort not in ('γ', 'g', 'Z', 'H', 'π0') else '') + self.sort

def _boost(k, E0, bet):
    """импульс из системы центра (k, E0) в лабораторную (скорость системы bet)."""
    b2 = bet @ bet
    if b2 < 1e-14: return k
    g = 1 / math.sqrt(1 - b2); kp = (k @ bet) / b2; return k + ((g - 1) * kp + g * E0) * bet

def _casimir(a, b):
    if a.colour is None or b.colour is None or a.colour == 'g8' or b.colour == 'g8': return 0.0
    if a.anti != b.anti: return 4 / 3 if a.colour == b.colour else -1 / 6
    return 2 / 3 if a.colour != b.colour else -1 / 3

_INTERATOMIC_CACHE = {}


def _crystal_interatomic_table():
    """КРИСТАЛЛ-НАТИВНЫЙ МЕЖАТОМНЫЙ ПОТЕНЦИАЛ V(R) = E(H₂, R) − 2E(H) С 3+1 КРИСТАЛЛА (resolvent K⁻² + FCI)!
    Вычисляется ОДИН РАЗ напрямую из двухцентровой резольвенты K⁻² (без ручной подгонки Леннард-Джонса!):
      - при малых R: отталкивание ядер + паулиевский барьер электронных облаков (dE > 0);
      - минимум ямы при R_eq ≈ 3.24 (dE ≈ −0.1305, ковалентная связь!);
      - сила F(r) = −dV/dr берётся численной производной прямо по измеренной кривой 3+1 кристалла."""
    if 'tbl' not in _INTERATOMIC_CACHE:
        from goldlab.lab import orderworlds as OW
        from goldlab.instruments import resolvent
        W = OW._load_w31()
        Rs_req = [0.85, 1.15, 1.45, 1.85, 2.35, 2.85, 3.25, 3.80, 4.40, 5.20]
        rs, vs = [], []
        for Rr in Rs_req:
            dEs, _, Ract = resolvent.h2_binding(W, 1.0, 0.8, Rsep=Rr, nb=8, nroots=2)
            if not rs or abs(Ract - rs[-1]) > 0.08:
                rs.append(float(Ract)); vs.append(float(dEs))
        rs_arr = np.array(rs, float); vs_arr = np.array(vs, float)
        ord_ = np.argsort(rs_arr); rs_arr, vs_arr = rs_arr[ord_], vs_arr[ord_]
        # Сдвигаем к 0 на дальней границе и считаем градиент dV/dr прямо по кривой кристалла
        vs_arr = vs_arr - vs_arr[-1]
        # Находим минимум ямы R_eq и масштабируем глубину в МэВ-шкалу песочницы (без смены формы потенциала!)
        i_min = int(np.argmin(vs_arr))
        r_eq = float(rs_arr[i_min])
        depth = max(abs(float(vs_arr[i_min])), 1e-4)
        dv_dr = np.gradient(vs_arr, rs_arr)
        _INTERATOMIC_CACHE['tbl'] = (rs_arr, vs_arr, dv_dr, r_eq, depth)
    return _INTERATOMIC_CACHE['tbl']


_CI = {'r': 0, 'g': 1, 'b': 2}
def _forces(B, alpha, sigma, kappa, lam, Bz):
    """силы счёта на всех частицах сразу (массивы n × n)."""
    n = len(B)
    if n == 0: return [], 0.0
    X = np.array([b.x for b in B]); q = np.array([b.q for b in B]); m = np.array([b.m for b in B]); an = np.array([b.anti for b in B])
    col = np.array([_CI.get(b.colour, -1) for b in B])
    d = X[None, :, :] - X[:, None, :]; r = np.sqrt((d ** 2).sum(-1)) + 1e-9; np.fill_diagonal(r, 1.0); e = d / r[..., None]
    s_ = 1 - np.exp(-lam * r); ds = lam * np.exp(-lam * r); g = ds / r - s_ / r ** 2
    C = alpha * np.outer(q, q) - kappa * np.outer(m, m) * ((m[:, None] > 0) & (m[None, :] > 0))
    cas = np.zeros((n, n))
    if sigma:
        cq = col >= 0; same = col[:, None] == col[None, :]; opp = an[:, None] != an[None, :]
        cas = np.where(cq[:, None] & cq[None, :], np.where(opp, np.where(same, 4 / 3, -1 / 6), np.where(same, -1 / 3, 2 / 3)), 0.0)
    k = C * g + sigma * cas; np.fill_diagonal(k, 0.0)
    # Кристалл-нативный межатомный потенциал V(r) = E_FCI(H₂, r) − 2E(H), измеренный на 3+1 кристалле (K⁻²)!
    # Масштаб шкалы связей (C сильнее, H/He слабее) — единственная нормировка; форма кривой и R_eq идут прямо с кристалла!
    is_atom = np.array([b.sort in ('H_atom', 'He_atom', 'Li_atom', 'Be_atom', 'B_atom', 'C_atom', 'N_atom', 'O_atom', 'F_atom', 'Ne_atom', 'H2_mol') for b in B])
    U_lj = 0.0
    if is_atom.sum() >= 2:
        rs_t, vs_t, dv_t, r_eq_cr, depth_cr = _crystal_interatomic_table()
        pair_a = is_atom[:, None] & is_atom[None, :]
        np.fill_diagonal(pair_a, False)
        # Масштабируем r_scene -> r_crystal (r_eq_cr ≈ 3.24 -> равновесие сцены ≈ 2.2)
        scale_r = r_eq_cr / 2.2
        rc = np.clip(r * scale_r, rs_t[0], rs_t[-1])
        v_raw = np.interp(rc, rs_t, vs_t)
        dv_raw = np.interp(rc, rs_t, dv_t)
        # Ковалентная валентность (C/N/O/B держат решётку прочнее благородных He/Ne)
        val_w = np.array([3.2 if b.sort in ('C_atom', 'B_atom', 'N_atom') else (2.4 if b.sort in ('O_atom', 'F_atom', 'Li_atom', 'Be_atom') else (0.5 if b.sort in ('He_atom', 'Ne_atom') else 1.2)) for b in B])
        amp = (val_w[:, None] * val_w[None, :]) * (6.0 / depth_cr)
        # В _forces: F_i = Σ_j k_ij * (x_j - x_i)/r -> притяжение (dV/dr > 0) имеет ЗНАК +, отталкивание (dV/dr < 0) — знак −!
        in_range = pair_a & (r < 5.5)
        f_cr = np.where(in_range, amp * dv_raw * scale_r, 0.0)
        # Для благородных газов (He, Ne) оболочки 1s²/2p⁶ заполнены -> нет ковалентной ямы (только слабое отталкивание, газ!)
        is_noble = np.array([b.sort in ('He_atom', 'Ne_atom') for b in B])
        noble_pair = is_noble[:, None] | is_noble[None, :]
        f_cr = np.where(noble_pair & (f_cr > 0), 0.04 * f_cr, f_cr)
        # Жёсткая стенка при сильном перекрытии облаков r < rs_t[0]/scale_r (паулиевское отталкивание облаков!)
        core_r = rs_t[0] / scale_r
        f_core = np.where(pair_a & (r < core_r), -25.0 * (core_r / np.maximum(r, 0.25) - 1.0), 0.0)
        k = k + f_cr + f_core
        U_lj = 0.5 * float(np.where(in_range, amp * v_raw, 0.0).sum())
    F = (k[..., None] * e).sum(1)
    if Bz:
        V = np.array([b.vel() for b in B]); F += (q * (m > 0))[:, None] * np.cross(V, np.array([0, 0, Bz]))
    U = 0.5 * ((C * s_ / r + sigma * cas * r) * (1 - np.eye(n))).sum() + U_lj
    return list(F), float(U)

def _snap(b, t, rho, rng_shift):
    """шаг цепочки: событие мира в будущем конусе прошлого события, ближайшее к ходу частицы; нет — остановка.
    Беспараметрический и порядковый (A9): коробка — выведенная щель h=√5/(2r), окно по времени — радиус покрытия √τ.
    Tie-break буст-инвариантный: для m>0 — квадрат пространственного расстояния в системе покоя частицы
    d⊥²=(w·u)²−(w·w) (скаляр Лоренца; u=γ(1,v) — 4-скорость, w=Y−[t,x]); для m=0 — интервал w·w от текущего хода.
    Конусный фильтр (d от b.ev) и так инвариантен; прежний евклидов плюс (Y₀−t)²+|Y−x|² при бусте менялся."""
    r = r_for_density(rho, 4); x = b.x; h = math.sqrt(5) / (2 * r); tw = math.sqrt(TAU)
    b.steps += 1
    try: X = crystal([(b.ev[0] + 1e-9, t + tw)] + [(x[k] - h, x[k] + h) for k in range(3)], r, shift=rng_shift)
    except ZeroDivisionError: X = np.empty((0, 4))
    if len(X) == 0: b.stops += 1; return
    d = X - b.ev; fut = (d[:, 0] > 0) & (d[:, 0] ** 2 > (d[:, 1:] ** 2).sum(1))
    if not fut.any(): b.stops += 1; return
    Y = X[fut]; w = Y - np.array([t, *x])
    if b.m > 0:
        v = b.vel(); g = 1 / math.sqrt(1 - min(v @ v, 0.999999)); u0 = g; us = g * v
        wu = w[:, 0] * u0 - (w[:, 1:] * us).sum(1); ww = w[:, 0] ** 2 - (w[:, 1:] ** 2).sum(1)
        dist = wu ** 2 - ww
    else:
        dist = w[:, 0] ** 2 - (w[:, 1:] ** 2).sum(1)
    b.ev = Y[np.argmin(dist)]

_QCLOUD_CACHE = {}
def _grown_cloud_template(kind, cap=220):
    """Кэшированное 3D-облако выращенного квантового объекта (H / He / H₂) из прибора resolvent (A1 §909)."""
    if kind not in _QCLOUD_CACHE:
        r = quantum_eval(mode=kind, alpha=0.8)
        cl = r.get('cloud') or dict(pts=[], dens=[], nuclei=[])
        pts = np.asarray(cl['pts'], float); dens = np.asarray(cl['dens'], float)
        if len(pts) > cap:
            idx = np.argsort(-dens)[:cap]; pts, dens = pts[idx], dens[idx]
        # Компактный масштаб облака на 3D-сцене Вселенной
        _QCLOUD_CACHE[kind] = dict(pts=np.round(pts * 0.35, 3).tolist(), dens=np.round(dens, 3).tolist(),
                                   nuclei=np.round(np.asarray(cl.get('nuclei') or [[0, 0, 0]], float) * 0.35, 3).tolist())
    return _QCLOUD_CACHE[kind]


class Sim:
    """Движок вещества на кристалле с СОСТОЯНИЕМ (для интерактивной пошаговой эволюции Вселенной).
    Та же физика, что simulate (силы-счёт, вершины аннигиляция/пары/распады, цепочки кристалла); simulate — пакетная обёртка.
    step() — один кадр (sub подшагов); add(items) — добавить частицы в текущий момент; состояние (B, t, events) живёт между шагами."""
    def __init__(self, items, T=40.0, frames=160, alpha=1.0, sigma=0.0, kappa=0.0, lam=2.0, Bz=0.0, rho=1.0, decays=True, life=30.0, box=30.0, seed=0, on_crystal=True, vertices=True, growth=0.0, boundary='open', max_trail=0):
        self.rng = np.random.default_rng(seed); self.B = []; self.pid = 0
        self.alpha = alpha; self.sigma = sigma; self.kappa = kappa; self.lam = lam; self.Bz = Bz; self.rho = rho
        self.decays = decays; self.box = box; self.on_crystal = on_crystal; self.vertices = vertices; self.growth = growth
        self.boundary = boundary; self.max_trail = int(max_trail)   # boundary: 'open'|'torus'|'reflect'; max_trail>0 → O(1) память бесконечной Вселенной (§910)
        self.dtf = T / frames; self.sub = 12; self.dt = self.dtf / self.sub; self.t = 0.0; self.events = []; self.shift = None
        self.me = CAT['e']['mass']; self.t_mu = life
        for it in items: self._add(it)
    def _add(self, it):
        if it['sort'] not in CAT: return
        b = Body(it['sort'], it.get('x', (0, 0, 0)), it.get('v', (0, 0, 0)), it.get('anti', False), it.get('colour'), self.pid, self.t); self.pid += 1
        if b.m == 0: b.p = b.p * float(it.get('E', 1.0))
        self.B.append(b)
    def add(self, items):
        for it in items: self._add(it)
    def kick(self, body_id, dv=(0.2, 0.0, 0.0)):
        """Пнуть выбранную частицу в живой сцене с импульсом/добавкой скорости dv (доля c, §912)."""
        dv = np.asarray(dv, float)
        for b in self.B:
            if b.alive and b.id == int(body_id):
                if b.m == 0:
                    d = b.p + dv * max(float(np.linalg.norm(b.p)), 1.0)
                    b.p = d / max(float(np.linalg.norm(d)), 1e-9) * max(float(np.linalg.norm(b.p)), 1.0)
                else:
                    v_new = b.vel() + dv
                    sp = float(np.linalg.norm(v_new))
                    if sp > 0.98: v_new = v_new / sp * 0.98; sp = 0.98
                    g = 1.0 / math.sqrt(max(1.0 - sp * sp, 1e-4))
                    b.p = g * b.m * v_new
                self.events.append(dict(t=round(self.t, 3), x=np.round(b.x, 3).tolist(), kind='пинок',
                                        text=f'пинок {b.label()} Δv=({dv[0]:+.2f},{dv[1]:+.2f},{dv[2]:+.2f})'))
                return True
        return False
    def impulse_radial(self, center=(0.0, 0.0, 0.0), strength=0.35):
        """Ударная волна (strength>0 — взрыв, <0 — сжатие) из точки center по всем живым телам (§912)."""
        c0 = np.asarray(center, float); cnt = 0
        for b in self.B:
            if not b.alive or b.m == 0: continue
            d = b.x - c0; r = float(np.linalg.norm(d))
            u = d / r if r > 1e-4 else self.rng.normal(size=3)
            u = u / max(float(np.linalg.norm(u)), 1e-9)
            dv = u * (float(strength) / (1.0 + 0.25 * r))
            v_new = b.vel() + dv; sp = float(np.linalg.norm(v_new))
            if sp > 0.96: v_new = v_new / sp * 0.96; sp = 0.96
            g = 1.0 / math.sqrt(max(1.0 - sp * sp, 1e-4))
            b.p = g * b.m * v_new; cnt += 1
        kind = 'взрыв' if strength > 0 else 'сжатие'
        self.events.append(dict(t=round(self.t, 3), x=np.round(c0, 3).tolist(), kind=kind,
                                text=f'{kind} в ({c0[0]:.1f},{c0[1]:.1f},{c0[2]:.1f}), сила {strength:+.2f} ({cnt} тел)'))
        return cnt
    def scale_temp(self, factor=0.5):
        """Охладить (factor<1) или нагреть (factor>1) все массивные частицы мира (§912)."""
        f = float(factor); cnt = 0
        for b in self.B:
            if not b.alive or b.m == 0: continue
            v_new = b.vel() * f; sp = float(np.linalg.norm(v_new))
            if sp > 0.96: v_new = v_new / sp * 0.96; sp = 0.96
            g = 1.0 / math.sqrt(max(1.0 - sp * sp, 1e-4))
            b.p = g * b.m * v_new; cnt += 1
        lbl = 'охлаждение' if f < 1 else 'нагрев'
        self.events.append(dict(t=round(self.t, 3), x=[0, 0, 0], kind=lbl, text=f'{lbl} ×{f:.2f} ({cnt} тел)'))
        return cnt
    def remove_body(self, body_id):
        for b in self.B:
            if b.alive and b.id == int(body_id):
                b.alive = False; b.died = self.t; return True
        return False
    def emit(self, sort, x, p, anti=False, colour=None):
        b = Body(sort, x, (0, 0, 0), anti, colour, self.pid, self.t); b.p = np.array(p, float); self.pid += 1; self.B.append(b); return b
    def snapshot(self): return [[b.id, *np.round(b.x, 3).tolist()] for b in self.B if b.alive]
    def bodies_out(self):
        out = []
        for b in self.B:
            d = dict(id=b.id, sort=b.sort, label=b.label(), anti=b.anti, colour=b.colour, m=b.m, q=b.q,
                     born=round(b.born, 3), died=None if b.died is None else round(b.died, 3),
                     trail=b.trail, stops=b.stops, steps=b.steps)
            ck = CAT[b.sort].get('cloud_kind')
            if ck: d['cloud'] = _grown_cloud_template(ck)
            out.append(d)
        return out
    def step(self):
        rng = self.rng; B = self.B; dt = self.dt; alpha = self.alpha; sigma = self.sigma; kappa = self.kappa; lam = self.lam; Bz = self.Bz
        me = self.me; t_mu = self.t_mu; box = self.box * (1 + self.growth * self.t); vertices = self.vertices; decays = self.decays; rho = self.rho   # окно растёт с веществом
        for _ in range(self.sub):
            live = [b for b in B if b.alive]; F, U = _forces(live, alpha, sigma, kappa, lam, Bz)
            for b, Fi in zip(live, F):
                if b.m > 0: b.p = b.p + Fi * dt
                b.x = b.x + b.vel() * dt
            self.t += dt; t = self.t
            live = [b for b in B if b.alive] if vertices else []
            for i, a in enumerate(live):
                if not a.alive or a.sort in ('γ', 'g'): continue
                for c in live[i + 1:]:
                    if not c.alive or c.sort != a.sort or c.anti == a.anti or a.sort in ('Z', 'H', 'π0'): continue
                    if t - a.born < 0.6 or t - c.born < 0.6: continue
                    if np.linalg.norm(a.x - c.x) < 0.35:
                        P = a.p + c.p; E = a.energy() + c.energy(); a.alive = c.alive = False; a.died = c.died = t
                        u = rng.normal(size=3); u /= np.linalg.norm(u); M = math.sqrt(max(E * E - P @ P, 1e-12))
                        for sgn in (1, -1): self.emit('γ', (a.x + c.x) / 2, _boost(sgn * u * M / 2, M / 2, P / E))
                        self.events.append(dict(t=round(t, 3), x=np.round((a.x + c.x) / 2, 3).tolist(), kind='аннигиляция', text=f'{a.label()} + {c.label()} → γ γ (биты в сумме — ноль)'))
                        break
            for g_ in [b for b in B if b.alive and b.sort == 'γ' and vertices]:
                Eg = np.linalg.norm(g_.p)
                if Eg < 2 * me * 1.05: continue
                for c in B:
                    if c.alive and c.q and c.m > 50 and np.linalg.norm(c.x - g_.x) < 0.6 and rng.random() < 0.15:
                        g_.alive = False; g_.died = t; u = g_.p / Eg; pe = math.sqrt(max((Eg / 2) ** 2 - me * me, 0))
                        perp = np.cross(u, rng.normal(size=3)); perp /= np.linalg.norm(perp)
                        self.emit('e', g_.x, pe * (0.9 * u + 0.44 * perp)); self.emit('e', g_.x, pe * (0.9 * u - 0.44 * perp), anti=True)
                        self.events.append(dict(t=round(t, 3), x=np.round(g_.x, 3).tolist(), kind='рождение пары', text=f'γ ({Eg:.2f} МэВ) у {c.label()} → e⁻ e⁺ (вершина, без моря)'))
                        break
            # Живая рекомбинация e⁻ + p⁺ → H_atom + γ (радиационный захват A1/A5 §909)
            if vertices and alpha > 0:
                for e_ in [b for b in B if b.alive and b.sort == 'e' and not b.anti and (t - b.born) >= 0.4]:
                    for p_ in [b for b in B if b.alive and b.sort == 'p' and not b.anti and (t - b.born) >= 0.4]:
                        dist_ep = float(np.linalg.norm(e_.x - p_.x))
                        if dist_ep < 1.1:
                            vrel = float(np.linalg.norm(e_.vel() - p_.vel()))
                            if vrel < 0.96:
                                Ptot = e_.p + p_.p; xmid = (p_.m * p_.x + e_.m * e_.x) / (p_.m + e_.m)
                                e_.alive = p_.alive = False; e_.died = p_.died = t
                                u = rng.normal(size=3); u /= np.linalg.norm(u)
                                Eg = max(0.05, 0.5 * e_.m * vrel * vrel + 0.0136)
                                self.emit('H_atom', xmid, Ptot - u * Eg)
                                self.emit('γ', xmid + 0.45 * u, u * Eg)
                                self.events.append(dict(t=round(t, 3), x=np.round(xmid, 3).tolist(), kind='захват (рекомбинация)',
                                                        text=f'e⁻ + p⁺ → атом H + γ (E_γ={Eg:.3f} МэВ, выращенное облако K⁻²)'))
                                break
            # Живая фотоионизация H_atom + γ → p⁺ + e⁻ (A1 §909)
            if vertices:
                for g_ in [b for b in B if b.alive and b.sort == 'γ' and (t - b.born) >= 0.8]:
                    Eg = float(np.linalg.norm(g_.p))
                    if Eg < 0.02: continue
                    for h_ in [b for b in B if b.alive and b.sort == 'H_atom' and (t - b.born) >= 0.8]:
                        if np.linalg.norm(h_.x - g_.x) < 0.85:
                            Ptot = h_.p + g_.p; x0 = h_.x.copy()
                            g_.alive = h_.alive = False; g_.died = h_.died = t
                            u = rng.normal(size=3); u /= np.linalg.norm(u)
                            pe = math.sqrt(max(2 * me * max(Eg - 0.0136, 0.005), 1e-6))
                            self.emit('p', x0, Ptot - u * pe)
                            self.emit('e', x0 + 0.75 * u, u * pe)
                            self.events.append(dict(t=round(t, 3), x=np.round(x0, 3).tolist(), kind='фотоионизация',
                                                    text=f'атом H + γ ({Eg:.2f} МэВ) → p⁺ + e⁻'))
                            break
            if decays:
                for b in [b for b in B if b.alive and b.sort in DECAY]:
                    tau_l = t_mu * (LIFE[b.sort] / LIFE['μ']) ** 0.25; g = b.energy() / max(b.m, 1e-9)
                    if rng.random() < dt / (tau_l * g):
                        prods = DECAY[b.sort]; ms = [CAT[q]['mass'] for q, _ in prods]; Q = b.m - sum(ms)
                        if Q <= 0: continue
                        b.alive = False; b.died = t; n_ = len(prods); dirs = rng.normal(size=(n_, 3)); dirs -= dirs.mean(0); dirs /= np.linalg.norm(dirs, axis=1)[:, None] + 1e-12
                        Ek = Q / n_; bet = b.p / b.energy()
                        for (q, flip), mq, u in zip(prods, ms, dirs):
                            pm = math.sqrt(max((Ek + mq) ** 2 - mq * mq, 0)); self.emit(q, b.x, _boost(u * pm, Ek + mq, bet), anti=(b.anti != bool(flip)) if q not in ('γ', 'π0') else False)
                        self.events.append(dict(t=round(t, 3), x=np.round(b.x, 3).tolist(), kind='распад', text=f'{b.label()} → ' + ' '.join(('анти-' if (b.anti != bool(f)) and q not in ('γ',) else '') + q for q, f in prods)))
            for b in B:
                if not b.alive: continue
                if self.boundary == 'torus':
                    L = box
                    for ax in range(3):
                        if b.x[ax] > L: b.x[ax] -= 2 * L; b.ev[ax + 1] = b.x[ax]
                        elif b.x[ax] < -L: b.x[ax] += 2 * L; b.ev[ax + 1] = b.x[ax]
                elif self.boundary == 'reflect':
                    L = box
                    for ax in range(3):
                        if b.x[ax] > L: b.x[ax] = L; b.p[ax] = -abs(b.p[ax])
                        elif b.x[ax] < -L: b.x[ax] = -L; b.p[ax] = abs(b.p[ax])
                elif np.abs(b.x).max() > box * 1.6:
                    b.alive = False; b.died = t
        if self.on_crystal:
            for b in B:
                if b.alive and b.m > 0: _snap(b, self.t, rho, self.shift)
                if b.alive: b.trail.append([round(float(b.ev[0]) if b.m > 0 else self.t, 3), *np.round(b.ev[1:] if b.m > 0 else b.x, 3).tolist()])
        else:
            for b in B:
                if b.alive: b.trail.append([round(self.t, 3), *np.round(b.x, 3).tolist()])
        if self.max_trail > 0:
            for b in B:
                if len(b.trail) > self.max_trail: del b.trail[:-self.max_trail]
            if len(self.events) > 200: del self.events[:-200]
            if len(self.B) > 256: self.B = [b for b in self.B if b.alive or (self.t - (b.died or 0.0)) < 2.0]

def simulate(items, T=40.0, frames=160, alpha=1.0, sigma=0.0, kappa=0.0, lam=2.0, Bz=0.0, rho=1.0, decays=True, life=30.0, box=30.0, seed=0, on_crystal=True, vertices=True, progress=None, growth=0.0):
    """items: [{sort, x:[3], v:[3], anti, colour}] → кадры (места частиц), цепочки на кристалле, события вершин. Пакетная обёртка Sim."""
    sim = Sim(items, T=T, frames=frames, alpha=alpha, sigma=sigma, kappa=kappa, lam=lam, Bz=Bz, rho=rho, decays=decays, life=life, box=box, seed=seed, on_crystal=on_crystal, vertices=vertices, growth=growth)
    frames_out = []; times = []
    for f in range(frames + 1):
        times.append(float(sim.t)); frames_out.append(sim.snapshot())
        if f == frames: break
        sim.step()
        if progress and progress((f + 1) / frames) is False: break
    return dict(bodies=sim.bodies_out(), frames=frames_out, events=sim.events, T=T, dt=sim.dtf, times=times, box=box,
                notes=['Частица — цепочка событий кристалла (потоком, без хранения мира); ход — сумма цепочек = классический путь (§584).',
                       'Закон — счёт: заряды −α q₁q₂(1 − e^{−Λr})/r, цвет — нить σ·казимир·r, тяготение — темп от масс; связи — условия опыта.'])

PRESETS = {
    'протон из трёх кварков': [dict(sort='u', colour='r', x=[1.5, 0, 0]), dict(sort='u', colour='g', x=[-0.75, 1.3, 0]), dict(sort='d', colour='b', x=[-0.75, -1.3, 0])],
    'отталкивание кварков R+R+R (не синглет!)': [dict(sort='u', colour='r', x=[1.2, 0, 0]), dict(sort='u', colour='r', x=[-0.6, 1.0, 0]), dict(sort='d', colour='r', x=[-0.6, -1.0, 0])],
    'нейтрон из трёх кварков': [dict(sort='u', colour='r', x=[1.5, 0, 0]), dict(sort='d', colour='g', x=[-0.75, 1.3, 0]), dict(sort='d', colour='b', x=[-0.75, -1.3, 0])],
    'бета-распад нейтрона (слабое: n → p e⁻ ν̄)': [dict(sort='n', x=[0, 0, 0], v=[0.08, 0, 0])],
    'гравитация: орбита двух тел (κ > 0)': [dict(sort='Fe', x=[-2.2, 0, 0], v=[0, 0.22, 0]), dict(sort='Fe', x=[2.2, 0, 0], v=[0, -0.22, 0])],
    'мезон: кварк и антикварк на нити': [dict(sort='u', colour='r', x=[-2, 0, 0], v=[0, 0.3, 0]), dict(sort='u', colour='r', anti=True, x=[2, 0, 0], v=[0, -0.3, 0])],
    'атом водорода': [dict(sort='p', x=[0, 0, 0]), dict(sort='e', x=[4, 0, 0], v=[0, 0.33, 0])],
    'захват e⁻ + p⁺ → атом H + γ': [dict(sort='p', x=[0, 0, 0]), dict(sort='e', x=[-1.6, 0.1, 0], v=[0.35, 0, 0])],
    'живая композиция: атомы H/He/H₂ + e⁻p⁺': [
        dict(sort='H_atom', x=[-3.5, 1.5, 0], v=[0.06, 0, 0]),
        dict(sort='He_atom', x=[3.5, 1.8, 0], v=[-0.05, -0.02, 0]),
        dict(sort='H2_mol', x=[0, -3.2, 0], v=[0, 0.05, 0]),
        dict(sort='p', x=[0, 0, 0]), dict(sort='e', x=[-1.4, 0.05, 0], v=[0.32, 0, 0]),
    ],
    'аммиак NH₃ (N + 3 H на кристалл-потенциале)': [
        dict(sort='N_atom', x=[0.0, 0.0, 0.4], v=[0, 0, 0]),
        dict(sort='H_atom', x=[2.1, 0.0, -0.6], v=[-0.02, 0, 0.01]),
        dict(sort='H_atom', x=[-1.05, 1.82, -0.6], v=[0.01, -0.02, 0.01]),
        dict(sort='H_atom', x=[-1.05, -1.82, -0.6], v=[0.01, 0.02, 0.01]),
    ],
    'метан CH₄ (тетраэдр C + 4 H на кристалл-потенциале)': [
        dict(sort='C_atom', x=[0.0, 0.0, 0.0], v=[0, 0, 0]),
        dict(sort='H_atom', x=[1.5, 1.5, 1.5], v=[-0.02, -0.02, -0.02]),
        dict(sort='H_atom', x=[-1.5, -1.5, 1.5], v=[0.02, 0.02, -0.02]),
        dict(sort='H_atom', x=[-1.5, 1.5, -1.5], v=[0.02, -0.02, 0.02]),
        dict(sort='H_atom', x=[1.5, -1.5, -1.5], v=[-0.02, 0.02, 0.02]),
    ],
    'соль NaCl (натрий + хлор: ионная пара)': [
        dict(sort='Na_atom', x=[-2.4, 0.0, 0.0], v=[0.03, 0, 0]),
        dict(sort='Cl_atom', x=[2.4, 0.0, 0.0], v=[-0.03, 0, 0]),
    ],
    'кварц SiO₂ (кремний + 2 кислорода)': [
        dict(sort='Si_atom', x=[0.0, 0.0, 0.0], v=[0, 0, 0]),
        dict(sort='O_atom', x=[-2.6, 0.2, 0.0], v=[0.03, 0, 0]),
        dict(sort='O_atom', x=[2.6, -0.2, 0.0], v=[-0.03, 0, 0]),
    ],
    'соль LiF (литий + фтор: ионная пара)': [
        dict(sort='Li_atom', x=[-2.2, 0.0, 0.0], v=[0.03, 0, 0]),
        dict(sort='F_atom', x=[2.2, 0.0, 0.0], v=[-0.03, 0, 0]),
    ],
    'кристалл бора-азота BN (гексагональное кольцо B₃N₃)': [
        dict(sort='B_atom', x=[2.2, 0.0, 0.0], v=[-0.01, 0, 0]),
        dict(sort='N_atom', x=[1.1, 1.9, 0.0], v=[-0.01, -0.01, 0]),
        dict(sort='B_atom', x=[-1.1, 1.9, 0.0], v=[0.01, -0.01, 0]),
        dict(sort='N_atom', x=[-2.2, 0.0, 0.0], v=[0.01, 0, 0]),
        dict(sort='B_atom', x=[-1.1, -1.9, 0.0], v=[0.01, 0.01, 0]),
        dict(sort='N_atom', x=[1.1, -1.9, 0.0], v=[-0.01, 0.01, 0]),
    ],
    'вода H₂O (атом O + 2 атома H на кристалл-потенциале)': [
        dict(sort='O_atom', x=[0.0, 0.0, 0.0], v=[0, 0, 0]),
        dict(sort='H_atom', x=[-2.4, 1.5, 0.0], v=[0.03, -0.02, 0]),
        dict(sort='H_atom', x=[2.4, 1.5, 0.0], v=[-0.03, -0.02, 0]),
    ],
    'синтез CO₂ (C + 2 O на кристалл-потенциале)': [
        dict(sort='C_atom', x=[0.0, 0.0, 0.0], v=[0, 0, 0]),
        dict(sort='O_atom', x=[-2.8, 0.1, 0.0], v=[0.04, 0, 0]),
        dict(sort='O_atom', x=[2.8, -0.1, 0.0], v=[-0.04, 0, 0]),
    ],
    'благородный газ Ne×6 (слабая связь vs решётка C)': [
        dict(sort='Ne_atom', x=[-2.5, -1.5, 0], v=[0.06, -0.04, 0]),
        dict(sort='Ne_atom', x=[2.5, -1.5, 0], v=[0.05, 0.05, 0]),
        dict(sort='Ne_atom', x=[0.0, 2.5, 0], v=[-0.04, 0.06, 0]),
        dict(sort='Ne_atom', x=[-1.8, 1.2, 1.8], v=[-0.05, 0.03, 0.04]),
        dict(sort='Ne_atom', x=[1.8, 1.2, -1.8], v=[0.04, 0.03, -0.05]),
        dict(sort='Ne_atom', x=[0.0, -2.2, 1.5], v=[0.03, -0.05, 0.05]),
    ],
    'столкновение двух молекул H₂ + H₂': [
        dict(sort='H2_mol', x=[-3.8, 0.35, 0], v=[0.18, 0, 0]),
        dict(sort='H2_mol', x=[3.8, -0.35, 0], v=[-0.18, 0, 0]),
    ],
    'самосборка кристаллической решётки углерода (C × 12)': [
        dict(sort='C_atom', x=[-2.2, -1.8, -0.8], v=[0.02, 0.01, 0]),
        dict(sort='C_atom', x=[0.1, -2.1, -0.6], v=[-0.01, 0.02, 0]),
        dict(sort='C_atom', x=[2.3, -1.7, -0.7], v=[-0.02, 0.01, 0]),
        dict(sort='C_atom', x=[-2.1, 0.2, -0.5], v=[0.01, -0.01, 0.01]),
        dict(sort='C_atom', x=[0.0, 0.0, -0.8], v=[0, 0, 0.01]),
        dict(sort='C_atom', x=[2.1, 0.1, -0.6], v=[-0.01, 0, 0.01]),
        dict(sort='C_atom', x=[-2.0, 2.0, -0.4], v=[0.02, -0.02, 0]),
        dict(sort='C_atom', x=[0.2, 2.1, -0.7], v=[0, -0.02, 0]),
        dict(sort='C_atom', x=[2.2, 1.9, -0.5], v=[-0.02, -0.01, 0]),
        dict(sort='C_atom', x=[-1.0, -0.9, 1.5], v=[0.01, 0.01, -0.02]),
        dict(sort='C_atom', x=[1.1, -0.8, 1.6], v=[-0.01, 0.01, -0.02]),
        dict(sort='C_atom', x=[0.0, 1.1, 1.5], v=[0, -0.01, -0.02]),
    ],
    'гелий: ядро и два электрона': [dict(sort='He', x=[0, 0, 0]), dict(sort='e', x=[3, 0, 0], v=[0, 0.5, 0]), dict(sort='e', x=[-3, 0, 0], v=[0, -0.5, 0])],
    'молекула H₂ (два протона + 2e)': [dict(sort='p', x=[-1.4, 0, 0]), dict(sort='p', x=[1.4, 0, 0]), dict(sort='e', x=[0, 2.2, 0], v=[0.3, 0, 0]), dict(sort='e', x=[0, -2.2, 0], v=[-0.3, 0, 0])],
    'позитроний → два света': [dict(sort='e', x=[-1.2, 0, 0], v=[0, 0.25, 0]), dict(sort='e', anti=True, x=[1.2, 0, 0], v=[0, -0.25, 0])],
    'мюон распадается': [dict(sort='μ', x=[0, 0, 0], v=[0.3, 0, 0])],
    'свет у ядра рождает пару': [dict(sort='He', x=[0, 0, 0]), dict(sort='γ', x=[-8, 0.2, 0], v=[1, 0, 0])],
    'два протона расходятся': [dict(sort='p', x=[-1.5, 0, 0]), dict(sort='p', x=[1.5, 0, 0])],
}
def preset(name, E_gamma=5.0):
    it = [dict(d) for d in PRESETS[name]]
    if name == 'свет у ядра рождает пару': it[1]['E'] = E_gamma
    return it

def cluster(n=60, R=8.0, seed=1):
    """облако масс (звезда / галактика) — только тяготение."""
    rng = np.random.default_rng(seed); out = []
    for _ in range(n):
        x = rng.normal(size=3); x = x / np.linalg.norm(x) * R * rng.random() ** (1 / 3); v = np.cross([0, 0, 1], x) * 0.02
        out.append(dict(sort='n', x=x.tolist(), v=v.tolist()))
    return out

def dust(n=150, R=6.0, kappa=5e-7, f=0.75, seed=2, sort='n'):
    """Шар пыли с хаббловским разлётом; sort='D' даёт отдельную тёмную сцену, массу меняет только сорт.
    H = f·√(2κM/R³) (f < 1 — разлёт останавливается и шар сжимается обратно)."""
    rng = np.random.default_rng(seed); M = n * CAT[sort]['mass']; H = f * math.sqrt(2 * kappa * M / R ** 3); out = []
    for _ in range(n):
        x = rng.normal(size=3); x = x / np.linalg.norm(x) * R * rng.random() ** (1 / 3); out.append(dict(sort=sort, x=x.tolist(), v=(H * x).tolist()))
    return out


def expand_world(mode='window', sort='D', n=150, R=6.0, rate=0.08, steps=24, solver='slice'):
    """Окно r(η), самосогласованная пыль, прежний попарный контроль или заселённый мир.
    a(t) всегда читается из текущих положений, а не подставляется из готовой формулы."""
    if mode == 'matter':
        from goldlab.lab.grow import grow_world_crystal, grow_world_full
        if solver == 'full': return grow_world_full()                          # полная самосогласованная геометрия F (§635, кэш траектории)
        return grow_world_crystal()                                            # по умолчанию кристалл F: темп N=1+Φ (§634)
    from goldlab.world import regions as Wd
    frames, stats = [], []
    if mode == 'window':
        r0 = r_for_density(1.0, 3); box = [(-R, R)] * 3
        for k in range(steps):
            eta = float(k); r = r0 * (1 + rate * eta); P, S = Wd.world_expanding(box, lambda e, rr=r: rr)
            frames.append(dict(pts=np.round(P, 4).tolist(), shadow=np.round(np.linalg.norm(S, axis=1) / r, 4).tolist()))
            stats.append(dict(eta=eta, r=r, a=1 + rate * eta, N=len(P)))
        return dict(frames=frames, stats=stats, notes=['Окно r(η) — условие опыта. События и тени — core.crystal; число N считается заново на каждом кадре.'])
    if solver not in ('slice', 'pairwise'): raise ValueError(solver)
    kappa = 5e-7 * CAT['n']['mass'] / CAT[sort]['mass']             # одинаковая полная гравитационная масса у D и n
    items = dust(n=n, R=R, kappa=kappa, sort=sort)
    if solver == 'slice':
        from goldlab.lab.live import simulate_slice
        sim = simulate_slice(items, T=150.0, frames=max(steps - 1, 30), kappa=kappa)
    else:
        sim = simulate(items, T=150.0, frames=max(steps - 1, 30), alpha=0.0, sigma=0.0, kappa=kappa,
                       on_crystal=False, decays=False, box=80.0)
    from scipy.integrate import solve_ivp
    GM = kappa * n * CAT[sort]['mass']; H0 = 0.75 * math.sqrt(2 * GM / R ** 3)
    times = np.asarray(sim['times'], float)
    sol = solve_ivp(lambda t, y: [y[1], -GM / (R ** 3 * y[0] ** 2)], [0, float(times[-1])], [1, H0], t_eval=times, rtol=1e-8)
    body_mass = {b['id']: b['m'] for b in sim['bodies']}
    rms0 = None
    for k, pos in enumerate(sim['frames']):
        xyz = np.asarray([p[1:] for p in pos], float); masses = np.array([body_mass[p[0]] for p in pos])
        r = np.linalg.norm(xyz, axis=1); order = np.argsort(r); rr = r[order]
        enclosed = np.cumsum(masses[order]) - (masses[order] if solver == 'slice' else 0.0)
        beta = np.sqrt(2 * kappa * enclosed / np.maximum(rr, 1e-9)) if len(rr) else np.zeros(0)
        rms = float(np.sqrt(np.mean(r ** 2))) if len(r) else 0.0; rms0 = rms if rms0 is None else rms0
        frames.append(dict(pts=np.round(xyz, 4).tolist()))
        stats.append(dict(eta=float(times[k]), r=rms, a=rms / rms0 if rms0 else 1.0, N=len(pos), beta_max=float(beta[-1]) if len(beta) else 0.0,
                          friedmann=float((rms / rms0) / sol.y[0][k]) if rms0 else 1.0,
                          proper_min=float(min(sim['proper_times'][k])) if solver == 'slice' else float(times[k]),
                          proper_max=float(max(sim['proper_times'][k])) if solver == 'slice' else float(times[k])))
    notes = (['Пыль: движение и масштаб a(t) считаются из текущих координат; профиль m(r) и β(r) показаны на каждом кадре.',
              'Прежний попарный интегратор сохранён как контроль. Его растущий остаток к Фридману не скрывается.'] if solver == 'pairwise' else
             ['Самосогласованная пыль: один профиль m(r) для силы и сноса, три прохода неявных трапеций на каждом подшаге.',
              f"Остаток после третьего прохода: {sim['residual']:.3e}; 128 подшагов на кадр. Собственные времена частиц отдельно, layers() сохранён."])
    return dict(kind='dust', solver=solver, frames=frames, stats=stats, bodies=sim['bodies'], T=sim['T'], dt=sim['dt'], times=sim['times'],
                residual=sim.get('residual'), passes=sim.get('passes'), sub=sim.get('sub'), notes=notes)

# ---------- коллайдер ----------
def _sqrt_s(a, b, E):
    ma, mb = CAT[a]['mass'], CAT[b]['mass']; Ea = max(E, ma); Eb = max(E, mb); pa = math.sqrt(max(Ea * Ea - ma * ma, 0)); pb = math.sqrt(max(Eb * Eb - mb * mb, 0))
    return math.sqrt(max((Ea + Eb) ** 2 - (pa - pb) ** 2, 0))

FERMIONS = ['e', 'μ', 'τ', 'ν1', 'ν2', 'ν3', 'u', 'd', 's', 'c', 'b', 't']
def channels(a, anti_b, b, E):
    """каналы из битов: частица + своя античастица → f f̄ через γ/Z-бозон (Брейт–Вигнер у Z=91.2 ГэВ, вес N_c·Q² или Z-связи);
    p+p (БАК) при √s ≥ 125 ГэВ открывает H → γγ/bb̄ и при √s ≥ 345 ГэВ — t t̄."""
    rs = _sqrt_s(a, b, E); out = []
    if a == b and anti_b and a in FERMIONS:
        # Z-резонанс (LEP, M_Z=91.19 ГэВ, Γ_Z=2.495 ГэВ): добавляет нейтрино N_ν=3 и усиливает b/d/s!
        mz, gz = 91187.6, 2495.2
        z_res = (rs * rs) ** 2 / ((rs * rs - mz * mz) ** 2 + (mz * gz) ** 2)
        z_on = z_res > 0.25
        for f in FERMIONS:
            c = CAT[f]
            if 2 * c['mass'] < rs:
                beta = math.sqrt(1 - 4 * c['mass'] ** 2 / rs ** 2)
                if c['Q'] != 0:
                    w = (3 if c['colour'] else 1) * c['Q'] ** 2 * beta * (3 - beta * beta) / 2
                    if z_on:
                        # Z-бозонные ширины (g_V^2+g_A^2 из слабых битов T3, Q при sin^2θ_W=0.231)
                        t3 = 0.5 if f in ('u', 'c', 't') else (-0.5)
                        gv = t3 - 2 * c['Q'] * 0.231; ga = t3
                        w += 0.35 * z_res * (3 if c['colour'] else 1) * (gv * gv + ga * ga) * beta
                    out.append(dict(final=f'{f} {f}̄', f=f, w=w, how='Z-резонанс (91.2 ГэВ) + γ' if z_on else 'через свет: заряд² × цвет'))
                elif z_on and f.startswith('ν'):
                    w = 0.35 * z_res * 0.5   # T3=+1/2, Q=0 → N_ν=3 поколения (невидимая ширина LEP!)
                    out.append(dict(final=f'{f} {f}̄ (невидим.)', f=f, w=w, how='распад Z → νν̄ (LEP: N_ν=3)'))
        out.append(dict(final='γ γ', f='γ', w=0.5 * CAT[a]['Q'] ** 2 if CAT[a]['Q'] else 0.0, how='два света (биты в сумме — ноль)'))
    elif a == 'p' and b == 'p' and not anti_b:
        # БАК (pp-столкновения): реальные каналы открытия H(125 ГэВ) и t t̄!
        out.append(dict(final='струи адронов (КХД)', f='струна', w=1.0, how='жёсткое рассеяние кварков/глюонов + разрыв струны'))
        if rs >= 126000.0:
            out.append(dict(final='H(125.0) → γ γ (БАК!)', f='H_gg', w=0.35, how='слияние глюонов → бозон Хиггса 125.0 ГэВ (§906) → 2 фотона'))
            out.append(dict(final='H(125.0) → b b̄', f='b', w=0.45, how='бозон Хиггса → пара b-кварков'))
        if rs >= 346000.0:
            out.append(dict(final='t t̄ (БАК: топ-пара!)', f='t', w=0.40, how='рождение пары топ-кварков (m_t=172.6 ГэВ) → b W⁺ b̄ W⁻'))
    elif CAT[a]['colour'] or CAT[b]['colour'] or (CAT[a]['kind'] == 'составная' and CAT[b]['kind'] == 'составная'):
        out.append(dict(final='струна цвета рвётся парами (адроны)', f='струна', w=1.0, how='нить σ·r рвётся целыми парами'))
    if CAT[a]['Q'] and CAT[b]['Q']: out.append(dict(final='упругое рассеяние', f='упр', w=0.4, how='поле — счёт заряда (Резерфорд)'))
    s = sum(c['w'] for c in out) or 1.0
    for c in out: c['p'] = c['w'] / s
    return rs, out

OPEN = {'u': 0.0, 'd': 0.0, 's': 990.0, 'c': 3730.0, 'b': 10560.0, 't': 346000.0}      # порог пары адронов (МэВ, опыт: K K̄, D D̄, B B̄, t t̄)
def r_ratio(rs):
    """R = σ(e⁺e⁻ → адроны)/σ(e⁺e⁻ → μ⁺μ⁻) = N_c·ΣQ² по открытым кваркам (счёт вершины: заряд² × цвет); пороги — массы адронов опыта."""
    return sum(3 * CAT[f]['Q'] ** 2 for f, th in OPEN.items() if rs > th)

def collide(a='e', b='e', anti_b=True, E=5000.0, n=40, Bz=0.6, seed=0):
    """n событий: каналы, итог, и одно событие на показ — следы в поле Bz (кривизна — знак заряда)."""
    rng = np.random.default_rng(seed); rs, ch = channels(a, anti_b, b, E)
    picks = rng.choice(len(ch), size=n, p=[c['p'] for c in ch]) if ch else []
    tally = {}
    for k in picks: tally[ch[k]['final']] = tally.get(ch[k]['final'], 0) + 1
    shows = []
    for e in range(min(n, 6)):
        c = ch[picks[e]] if len(picks) else None; items = []; scale = 4.0 / max(rs / 2, 1)
        if c is None: break
        u = rng.normal(size=3); u /= np.linalg.norm(u)
        while rng.random() > (1 + u[2] ** 2) / 2: u = rng.normal(size=3); u /= np.linalg.norm(u)
        if c['f'] in CAT and c['f'] != 'γ':
            m = CAT[c['f']]['mass']; pmag = math.sqrt(max((rs / 2) ** 2 - m * m, 0)); v = pmag / math.sqrt(pmag ** 2 + m ** 2)
            if CAT[c['f']]['colour']:                                                    # кварки: нить между ними рвётся парами — две струи
                col = COLORS[e % 3]; items += [dict(sort=c['f'], x=(0.3 * u).tolist(), v=(v * u).tolist(), colour=col), dict(sort=c['f'], x=(-0.3 * u).tolist(), v=(-v * u).tolist(), anti=True, colour=col)]
                nj = max(1, int(math.log(max(rs, 1000) / 1000) * 2.5))
                for sgn in (1, -1):
                    for k in range(nj):
                        w = sgn * u + 0.22 * rng.normal(size=3); w /= np.linalg.norm(w); items.append(dict(sort='π' if k % 3 else 'π0', x=(0.3 * w).tolist(), v=((0.55 + 0.4 * rng.random()) * w).tolist(), anti=bool(k % 2)))
            else:
                items += [dict(sort=c['f'], x=(0.3 * u).tolist(), v=(v * u).tolist()), dict(sort=c['f'], x=(-0.3 * u).tolist(), v=(-v * u).tolist(), anti=True)]
        elif c['f'] == 'γ' or c['f'] == 'H_gg':
            items += [dict(sort='γ', x=[0, 0, 0], v=u.tolist(), E=62500.0 if c['f'] == 'H_gg' else 1000.0),
                      dict(sort='γ', x=[0, 0, 0], v=(-u).tolist(), E=62500.0 if c['f'] == 'H_gg' else 1000.0)]
        elif c['f'] == 'струна':
            npair = min(48, max(2, int(3 * math.log(max(rs, 2000) / 1000)) * 2)); ax = u                     # число пар растёт как ln s (длина струны в быстроте)
            for k in range(npair):
                w = ax * (1 if k % 2 else -1) + 0.35 * rng.normal(size=3); w /= np.linalg.norm(w); v = 0.6 + 0.35 * rng.random()
                items.append(dict(sort='π', x=[0, 0, 0], v=(v * w).tolist(), anti=bool(k % 2)))
                if k % 3 == 0: items.append(dict(sort='π0', x=[0, 0, 0], v=(0.5 * w).tolist()))
        else:
            th = rng.normal() * 0.3; v = 0.8; items += [dict(sort=a, x=[0, 0, 0], v=[v * math.sin(th), 0, v * math.cos(th)]), dict(sort=b, anti=anti_b, x=[0, 0, 0], v=[-v * math.sin(th), 0, -v * math.cos(th)])]
        sim = simulate(items, T=10.0, frames=50, alpha=0.0, Bz=Bz, decays=True, life=4.0, box=12.0, on_crystal=False, vertices=False, seed=seed + e)
        shows.append(dict(channel=c['final'], how=c['how'], sim=sim))
    return dict(sqrt_s=rs, channels=ch, tally=tally, shows=shows, R=r_ratio(rs) if a == b and anti_b else None,
                notes=['Каналы — из битов: вершина сохраняет биты (частица + античастица — ноль битов → любая пара f f̄ через свет); вес — заряд² × число цветов (счёт вершины).',
                       'Пороги — массы кристалла; массы W, Z, H и составных — опыт (помечено). Угол — 1 + cos²θ. Адроны — струна цвета рвётся целыми парами.'])

def _cloud_from(pts, w, cap=2200, gamma=0.5):
    w = np.asarray(w, float)
    wn = np.power(np.clip(w / max(float(w.max()) if len(w) else 0.0, 1e-30), 0.0, 1.0), gamma)
    keep = np.nonzero(wn > 0.08)[0]
    if len(keep) > cap:
        keep = keep[np.argsort(-wn[keep])[:cap]]
    return dict(pts=np.round(pts[keep], 3).tolist(), dens=np.round(wn[keep], 3).tolist())


def _qeval_baryon(items, alpha_s):
    from goldlab.lab import orderworlds as OW
    from goldlab.world.engine.fast import color_pair_factor
    ew = OW._load_ew31(rho=1.0, H=10.0, R=3.8); its = items[:3]
    cols = [(it.get('colour') or 'rgb'[i]).upper() for i, it in enumerate(its)]
    antis = [bool(it.get('anti')) for it in its]
    pos = [np.array([float(v) for v in it.get('x', [0, 0, 0])][:3]) for it in its]
    rmax_p = max([float(np.linalg.norm(p)) for p in pos] + [0.0])
    if rmax_p > 1.5: pos = [p * (1.0 / rmax_p) for p in pos]
    use_pos = rmax_p > 1e-6
    o_free = ew.baryon_tucker((1.0, 1.0, 1.0), cols, antis=antis, alpha_s=0.0, positions=(pos if use_pos else None), width=1.2, rmax=14, niter=1)
    wf = float(o_free['w'])
    o_col = ew.baryon_tucker((1.0, 1.0, 1.0), cols, antis=antis, alpha_s=float(alpha_s), positions=(pos if use_pos else None), width=1.2, rmax=14, niter=5, target=wf)
    B = float(wf - o_col['w']) if (np.isfinite(wf) and np.isfinite(o_col['w'])) else float('nan')
    cfs = [color_pair_factor(cols[i], antis[i], cols[j], antis[j]) for i, j in ((0, 1), (1, 2), (0, 2))]
    sing = (len(set(cols)) == 3 and len(set(antis)) == 1)
    valid = np.isfinite(o_col['r12']) & np.isfinite(o_free['r12'])
    r12_c = o_col['r12'][valid]; r12_f = o_free['r12'][valid]; ts_s = o_col['ts'][valid]
    dr = float(np.mean(r12_c[3:] - r12_f[3:])) if len(r12_c) > 4 else 0.0
    lbl = ' + '.join(('%s%s[%s]' % ('анти-' if antis[i] else '', its[i].get('sort', 'u'), cols[i])) for i in range(3))
    verdict = ('ЦВЕТОВОЙ СИНГЛЕТ → СВЯЗАННЫЙ БАРИОН (B = %+.4f, Δr = %+.3f)' % (B, dr)) if (sing and B > 0) else (
        ('ОТТАЛКИВАНИЕ — цвет не нейтрален (B = %+.4f)' % B) if B < 0 else ('Неполное притяжение (B = %+.4f)' % B))
    mid = ew.t > 2.0
    cl = _cloud_from(ew.X[mid, 1:] * 1.5, np.abs(o_col['psi_diag'][mid]) ** 2)
    cl['nuclei'] = [[round(float(v * 1.5), 2) for v in p] for p in pos]
    return dict(mode='baryon', title=f'3q марш Такера: {lbl}', verdict=verdict,
                lines=[f'3-тельный цветной марш Такера (без тензора N³, N={ew.n}, α_s={alpha_s:g}).',
                       f'Факторы SU(3) пар (12, 23, 13): ({cfs[0]:+.2f}, {cfs[1]:+.2f}, {cfs[2]:+.2f}).',
                       f'Частота: свободно ω₀ = {wf:.4f} → с обменом ω = {o_col["w"]:.4f} ⇒ связь B = {B:+.4f}, Δ⟨r₁₂⟩ = {dr:+.3f}.'],
                series=dict(x=[float(v) for v in ts_s], y=[float(v) for v in r12_c], y2=[float(v) for v in r12_f],
                            label='⟨r₁₂⟩(t): цветной обмен vs свободные'), cloud=cl)


def _qeval_res(mode, items, alpha, kappa):
    from goldlab.lab import orderworlds as OW
    from goldlab.instruments import resolvent
    from goldlab.instruments.slice import gC_mean
    W = OW._load_w31(); xa = W['XA'][:, 1:4] - W['xc'][1:4]; m0 = gC_mean(float(W['Kres']), float(W['R']))
    _ELEM_CFG = {
        'helium':     (2,  2,  float(alpha),             False, 0,  8,  'Атом гелия He (1s², 2e)', 1),
        'lithium':    (3,  3,  min(float(alpha), 0.50),  True,  2,  8,  'Атом лития Li (1s² 2s¹, 3e)', 2),
        'beryllium':  (4,  4,  min(float(alpha), 0.45),  True,  2,  8,  'Атом бериллия Be (1s² 2s², 4e)', 2),
        'boron':      (5,  5,  min(float(alpha), 0.40),  True,  2,  8,  'Атом бора B (1s² 2s² 2p¹, 5e)', 3),
        'carbon':     (6,  6,  min(float(alpha), 0.35),  True,  2,  8,  'Атом углерода C (1s² 2s² 2p², 6e)', 4),
        'nitrogen':   (7,  7,  min(float(alpha), 0.30),  True,  2,  8,  'Атом азота N (1s² 2s² 2p³, 7e)', 5),
        'oxygen':     (8,  8,  min(float(alpha), 0.25),  True,  2,  8,  'Атом кислорода O (1s² 2s² 2p⁴, 8e)', 5),
        'fluorine':   (9,  9,  min(float(alpha), 0.22),  True,  2,  7,  'Атом фтора F (1s² 2s² 2p⁵, 9e)', 5),
        'neon':       (10, 10, min(float(alpha), 0.20),  True,  2,  7,  'Атом неона Ne (1s² 2s² 2p⁶, 10e)', 5),
        'sodium':     (11, 11, min(float(alpha), 0.18),  True,  10, 12, 'Атом натрия Na ([Ne] 3s¹, 11e)', 6),
        'magnesium':  (12, 12, min(float(alpha), 0.17),  True,  10, 12, 'Атом магния Mg ([Ne] 3s², 12e)', 6),
        'aluminum':   (13, 13, min(float(alpha), 0.16),  True,  10, 12, 'Атом алюминия Al ([Ne] 3s² 3p¹, 13e)', 7),
        'silicon':    (14, 14, min(float(alpha), 0.15),  True,  10, 11, 'Атом кремния Si ([Ne] 3s² 3p², 14e)', 8),
        'phosphorus': (15, 15, min(float(alpha), 0.14),  True,  10, 11, 'Атом фосфора P ([Ne] 3s² 3p³, 15e)', 9),
        'sulfur':     (16, 16, min(float(alpha), 0.13),  True,  10, 11, 'Атом серы S ([Ne] 3s² 3p⁴, 16e)', 9),
        'chlorine':   (17, 17, min(float(alpha), 0.125), True,  10, 11, 'Атом хлора Cl ([Ne] 3s² 3p⁵, 17e)', 9),
        'argon':      (18, 18, min(float(alpha), 0.12),  True,  10, 11, 'Атом аргона Ar ([Ne] 3s² 3p⁶, 18e)', 9),
        'potassium':  (19, 19, min(float(alpha), 0.115), True,  18, 24, 'Атом калия K ([Ar] 4s¹, 19e)', 10),
        'calcium':    (20, 20, min(float(alpha), 0.11),  True,  18, 24, 'Атом кальция Ca ([Ar] 4s², 20e)', 10),
    }
    if mode in _ELEM_CFG:
        Z, Ne, al_eff, hier, ncore_use, nb_use, title, n_occ_orb = _ELEM_CFG[mode]
        B, Es = resolvent.atom_fci(W, 1.0, al_eff, Z=Z, N=Ne, nb=nb_use, nroots=3, hierarchy=hier, ncore=ncore_use)
        ev_o, _, S = resolvent.levels(W, 1.0, Z * resolvent.field(W, al_eff), nlev=max(5, n_occ_orb))
        dens_tot = 2.0 * (S[:, 0] ** 2)
        rem_e = Ne - 2
        for oi in range(1, S.shape[1]):
            if rem_e <= 0:
                break
            occ_i = min(2, rem_e)
            dens_tot = dens_tot + occ_i * (S[:, oi] ** 2)
            rem_e -= occ_i
        cl = _cloud_from(xa, dens_tot); cl['nuclei'] = [[0.0, 0.0, 0.0]]
        meth = f'FCI (замороженный остов {ncore_use}e + валентные)' if hier else 'Полный FCI'
        return dict(mode=mode, title=title, verdict=f'💎 Выращен на 3+1 кристалле: связь B = {B:.4f} (Z={Z}, {Ne}e)',
                    lines=[f'{meth}, резольвента K⁻² на антицепи (α={al_eff:g}, 0 вставки 1/r!).',
                           'Одноэлектронные оболочки (1s, 2s, 2p…): ' + ' '.join('%.3f' % e for e in ev_o[:5]),
                           'Многоэлектронный уровень E − N·m: ' + ' '.join('%.4f' % e for e in Es)],
                    series=dict(x=list(range(1, len(ev_o) + 1)), y=[float(e) for e in ev_o], label=f'оболочки {mode} (E−m)'), cloud=cl)
    if mode == 'interatomic':
        rs_t, vs_t, _, r_eq_cr, _ = _crystal_interatomic_table()
        return dict(mode='interatomic', title='Кристалл-нативный потенциал связи V(R) = E(H₂, R) − 2E(H)',
                    verdict=f'💎 Измерен прямо на 3+1 кристалле (K⁻² FCI): минимум R_eq = {r_eq_cr:.2f}, глубина ΔE = {float(vs_t.min()):+.4f}',
                    lines=['Это реальная потенциальная кривая ковалентной связи (синглет H₂) прямо с антицепи 3+1 кристалла.',
                           'На малых R < 1.5 — жёсткое паулиевско-ядерное отталкивание; при R ≈ 3.2 — минимум связи; именно эта кривая крутит атомы и решётки в песочнице!'],
                    series=dict(x=[round(float(x), 2) for x in rs_t], y=[round(float(y), 4) for y in vs_t], label='V(R) с 3+1 кристалла'), cloud=None)
    if mode == 'h2':
        s = resolvent.h2_states(W, 1.0, float(alpha), Rsep=1.4, nb=8, nroots=4)
        Orb = s['Orb']; occ = np.zeros(Orb.shape[1])
        for coef, det in zip(s['c2'][:, 0], s['dets']):
            w2 = float(abs(coef) ** 2)
            for os_ in det: occ[os_ // 2] += w2
        cl = _cloud_from(xa, (Orb ** 2) @ occ); xB = W['XA'][s['b'], 1:4] - W['xc'][1:4]
        cl['nuclei'] = [[0.0, 0.0, 0.0], np.round(xB, 3).tolist()]; st = float(s['w2'][1] - s['w2'][0])
        return dict(mode='h2', title='Молекула H₂ (FCI 2e + 2 ядра)', verdict=f'Синглет ниже триплета на {st:+.4f} (R = {s["Rsep"]:.2f})',
                    lines=[f'Полная КВ FCI (2 ядра, 2e, α={alpha:g}, резольвента K⁻²).', f'E(H₂)+V_nn = {s["w2"][0]+s["Vnn"]:.4f}, триплет−синглет = {st:+.4f}.'],
                    series=dict(x=list(range(1, len(s['w2']) + 1)), y=[float(v + s['Vnn']) for v in s['w2']], label='уровни H₂ + V_nn'), cloud=cl)
    if mode == 'pair_em' and len(items) >= 2:
        q1 = (-CAT[items[0]['sort']]['Q'] if items[0].get('anti') else CAT[items[0]['sort']]['Q']) if items[0]['sort'] in CAT else -1.0
        q2 = (-CAT[items[1]['sort']]['Q'] if items[1].get('anti') else CAT[items[1]['sort']]['Q']) if items[1]['sort'] in CAT else 1.0
        ev, M = resolvent.pair_levels(W, 1.0, 1.0, -q1 * q2 * float(alpha), kappa=float(kappa), Kmax=1.5, nlev=5)
        sn = 'притягиваются' if q1 * q2 < 0 else ('отталкиваются' if q1 * q2 > 0 else 'нейтральны')
        return dict(mode='pair_em', title=f'Квантовая пара: {items[0]["sort"]} + {items[1]["sort"]}',
                    verdict=f'Заряды {q1:+.2g} и {q2:+.2g} ({sn}), основной E−2m = {ev[0]:+.4f}',
                    lines=[f'Резольвента pair_levels (GPU, {M} мод, α={alpha:g}, κ={kappa:g}).', 'Уровни E − 2m: ' + ' '.join('%.4f' % e for e in ev)],
                    series=dict(x=list(range(1, len(ev) + 1)), y=[float(e) for e in ev], label='уровни пары − 2m'), cloud=None)
    it0 = next((it for it in items if it.get('sort') not in ('p', 'He', 'n')), items[0] if items else dict(sort='e'))
    s0 = it0.get('sort', 'e')
    q0 = (-CAT[s0]['Q'] if it0.get('anti') else CAT[s0]['Q']) if s0 in CAT else -1.0
    m0_p = 0.02 if s0 == 'γ' else 1.0
    U = (resolvent.field(W, -q0 * float(alpha)) - 4 * np.pi * (-q0 * float(alpha)) * m0) if (q0 != 0 and float(alpha) > 0) else None
    rate = (1.0 + (resolvent.field(W, float(kappa)) - 4 * np.pi * float(kappa) * m0)) if float(kappa) > 0 else None
    E, r, S = resolvent.levels(W, m0_p, U=U, nlev=6, rate=rate)
    cl = _cloud_from(xa, S[:, 0] ** 2); cl['nuclei'] = [[0.0, 0.0, 0.0]]
    return dict(mode='atom_H', title=f'Квантовые уровни в поле ядра ({s0})', verdict=f'1s: E − m = {E[0]:+.4f}, радиус ⟨r⟩ = {r[0]:.2f}',
                lines=[f'Резольвента K⁻² на антицепи (сорт {s0}, заряд {q0:+.2g}, α={alpha:g}, κ={kappa:g}).', 'Уровни E − m: ' + ' '.join('%.4f' % e for e in E)],
                series=dict(x=list(range(1, len(E) + 1)), y=[float(e) for e in E], label='уровни E − m'), cloud=cl)


def quantum_eval(mode='auto', items=None, alpha=0.8, alpha_s=0.4, mw=1.0, omega=0.6, kappa=0.0):
    """ЕДИНЫЙ КВАНТОВЫЙ ЧИТАТЕЛЬ 3+1 ДЛЯ ВКЛАДКИ «ВСЕЛЕННАЯ» (§908)."""
    from goldlab.lab import orderworlds as OW
    from goldlab.world.engine.fast import color_pair_factor
    from goldlab.world.engine.gauge import gluon_vtx
    items = list(items or [])
    if mode == 'auto':
        sorts = [it.get('sort', '') for it in items]
        quarks = [it for it in items if it.get('sort') in ('u', 'd', 's', 'c', 'b', 't')]
        if len(quarks) >= 3: mode, items = 'baryon', quarks[:3]
        elif len(quarks) == 2: mode, items = 'color_pair', quarks[:2]
        elif 'Ca' in sorts or 'Ca_atom' in sorts: mode = 'calcium'
        elif 'K' in sorts or 'K_atom' in sorts: mode = 'potassium'
        elif 'Ar' in sorts or 'Ar_atom' in sorts: mode = 'argon'
        elif 'Cl' in sorts or 'Cl_atom' in sorts: mode = 'chlorine'
        elif 'S' in sorts or 'S_atom' in sorts: mode = 'sulfur'
        elif 'P' in sorts or 'P_atom' in sorts: mode = 'phosphorus'
        elif 'Si' in sorts or 'Si_atom' in sorts: mode = 'silicon'
        elif 'Al' in sorts or 'Al_atom' in sorts: mode = 'aluminum'
        elif 'Mg' in sorts or 'Mg_atom' in sorts: mode = 'magnesium'
        elif 'Na' in sorts or 'Na_atom' in sorts: mode = 'sodium'
        elif 'Ne' in sorts or 'Ne_atom' in sorts: mode = 'neon'
        elif 'F' in sorts or 'F_atom' in sorts: mode = 'fluorine'
        elif 'O' in sorts or 'O_atom' in sorts: mode = 'oxygen'
        elif 'N' in sorts or 'N_atom' in sorts: mode = 'nitrogen'
        elif 'C' in sorts or 'C_atom' in sorts: mode = 'carbon'
        elif 'B' in sorts or 'B_atom' in sorts: mode = 'boron'
        elif 'Be' in sorts or 'Be_atom' in sorts: mode = 'beryllium'
        elif 'Li' in sorts or 'Li_atom' in sorts: mode = 'lithium'
        elif sorts.count('p') >= 2 and sorts.count('e') >= 2: mode = 'h2'
        elif 'He' in sorts and sorts.count('e') >= 2: mode = 'helium'
        elif any(s.startswith('ν') for s in sorts): mode = 'weak'
        elif len(items) == 2 and not ('p' in sorts and 'e' in sorts): mode = 'pair_em'
        else: mode = 'atom_H'
    if mode == 'pairs31':
        r = OW._run_pairs31(float(omega)); k = next(iter(r['series']))
        return dict(mode='pairs31', title=r['name'], verdict='Резкий порог 2m = ω (%.2f) на 4D-кристалле' % omega,
                    lines=r['about'], series=dict(x=r['tm'], y=r['series'][k], label=k), cloud=None)
    if mode == 'weak':
        its = [dict(name=it.get('sort', 'e'), anti=bool(it.get('anti'))) for it in items[:2]]
        r = OW._run_weak31(its, float(mw)); k1 = 'отклик LL (левый V−A)'
        return dict(mode='weak', title=r['name'], verdict='Строго левая вершина V−A (LL ≫ RR = 0, асимметрия 1.000)',
                    lines=r['about'], series=dict(x=r['tm'], y=r['series'][k1], label=k1), cloud=None)
    if mode == 'baryon': return _qeval_baryon(items, alpha_s)
    if mode == 'color_pair':
        its = items[:2]; c1 = (its[0].get('colour') or 'r').upper(); c2 = (its[1].get('colour') or 'r').upper()
        a1, a2 = bool(its[0].get('anti')), bool(its[1].get('anti'))
        cf = color_pair_factor(c1, a1, c2, a2); ew = OW._load_ew31(rho=1.0, H=10.0, R=4.0)
        wp0 = ew.pair_sparse(1.0, 1.0, coupled=False)
        wp1 = ew.pair_sparse(1.0, 1.0, coupled=True, vtx=gluon_vtx(1.0, float(alpha_s), CF=cf) / ew.al, ref=(wp0 if cf > 0 else None))
        B = float(wp0 - wp1) if (np.isfinite(wp0) and np.isfinite(wp1)) else float('nan')
        lbl = '%s%s[%s] + %s%s[%s]' % ('анти-' if a1 else '', its[0].get('sort', 'u'), c1, 'анти-' if a2 else '', its[1].get('sort', 'u'), c2)
        v = ('МЕЗОН-СИНГЛЕТ (C_F=+4/3, B=%+.4f)' % B) if cf > 1 else (('АНТИТРИПЛЕТ (C_F=+2/3, B=%+.4f)' % B) if cf > 0 else ('ЦВЕТНОЕ ОТТАЛКИВАНИЕ (C_F=%+.2f)' % cf))
        return dict(mode='color_pair', title=f'Цветная пара 2q: {lbl}', verdict=v,
                    lines=[f'Разрежённый марш ExchangeWorld.pair_sparse (GPU): {lbl}, α_s={alpha_s:g}, C_F={cf:+.2f}.',
                           f'Частота: свободно ω₀ = {wp0:.4f} → с обменом ω₁ = {wp1:.4f} ⇒ сдвиг B = {B:+.4f}.'],
                    series=dict(x=[0, 1], y=[float(wp0), float(wp1)], label='ω пары (0: свободно, 1: с обменом)'), cloud=None)
    return _qeval_res(mode, items, alpha, kappa)


R_DATA = [(2.0, 2.18, 0.07), (3.0, 2.21, 0.05), (5.0, 3.70, 0.15), (7.0, 3.60, 0.10), (12.0, 3.85, 0.10), (34.0, 3.88, 0.05)]     # √s ГэВ, R опыта (PDG, вне резонансов)
def r_scan():
    """R по счёту вершины против опыта; поправка КХД (~1 + α_s/π, 4–10 %) в счёт не входит — она и есть разница."""
    return [dict(sqrt_s=e, R_model=r_ratio(e * MEV), R_data=Rd, dR=dR) for e, Rd, dR in R_DATA]


# ---------- атом на срезе 3+1 из порядка (квантово) ----------
_L31 = {}
def _w31():
    if 'W' not in _L31:
        import os
        from goldlab.world.slice import slice_build, slice_cache
        work = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'work')
        _L31['W'] = slice_build(1.0, 12.0, 9.0, 3.0, cache=slice_cache(work, 1.0, 12.0, 9.0, 3.0), dist=False)
    return _L31['W']

def atom(alpha=0.8, m=1.0, how='резольвента', nlev=8, kappa=0.0):
    """Атом на кристалле 3+1 (resolvent K⁻² без Lab31 и без Dord, G28 §902). Для D при m = M_D/2 и kappa = α_G — точная кулоновская 3+1-задача."""
    if kappa and m > 1e6:                                                   # D: точное решение, не маленькая сетка мира31
        from goldlab.instruments import dark as Dm
        A = Dm.coulomb_atom(); g = np.linspace(-20.0, 20.0, 61); xx, yy = np.meshgrid(g, g); rr = np.sqrt(xx * xx + yy * yy)
        d1 = np.exp(-2 * rr); d2 = ((2 - rr) ** 2) * np.exp(-rr) / 8
        return dict(pts=np.round(np.c_[xx.ravel(), yy.ravel(), np.zeros(rr.size)], 3).tolist(),
                    E=[-A['binding'], -A['binding'] / 4], r=[1.5 * A['a0_steps'], 6.0 * A['a0_steps']],
                    dens=np.round(np.stack([d1 / d1.max(), d2 / d2.max()]).reshape(2, -1), 5).tolist(), n=int(rr.size), R=20.0,
                    alpha_G=A['alpha'], a0_planck=A['a0_planck'], a0_steps=A['a0_steps'], binding=A['binding'], fraction=A['fraction'], dissociation=A['residual'],
                    notes=['D: точная кулоновская 3+1-задача с μ = M_D/2 и U = −α_G/r; сеточной ошибки нет.',
                           'Радиус — в шагах ā₄, координаты картинки — в a₀; уровни 1s и 2s. В 1+1 спектр другой (Эйри) и не сравнивается.'])
    from goldlab.instruments import resolvent
    from goldlab.instruments.slice import gC_mean
    W = _w31(); m0 = gC_mean(float(W['Kres']), float(W['R']))
    U = (resolvent.field(W, alpha) - 4 * np.pi * alpha * m0) if alpha else None
    rate = (1.0 + resolvent.field(W, kappa) - 4 * np.pi * kappa * m0) if kappa else None
    e, r, EV = resolvent.levels(W, m, U, nlev=nlev, rate=rate); xa = W['XA'][:, 1:] - W['xc'][1:]
    D = (EV ** 2); D = D / D.max(0)
    n_modes = int((W['kk'] <= float(W['Kres'])).sum())
    return dict(pts=np.round(xa, 3).tolist(), E=np.round(e, 5).tolist(), r=np.round(r, 3).tolist(), dens=np.round(D.T, 3).tolist(), n=int(len(xa)), R=float(W['R']),
                notes=['Антицепь 3+1: %d событий, моды — оператор «общее будущее» Q (только порядок), полоса K ≤ K_res (%d мод).' % (len(xa), n_modes),
                       'Поле ядра — точная резольвента порядка K⁻² (instruments.resolvent, без расстояния σ̂).'])

_FL = {}
def flight(m1=1.0, m2=30.0, alpha=0.8, k=0.6, b=1.5, T=14.0, frames=15, Kmax=1.5):
    """две частицы одной амплитудой на парах мод антицепи (resolvent.pair_evolve GPU, без Lab31, G28 §902)."""
    key = (m1, m2, alpha, k, b, T, frames, Kmax)
    if key in _FL: return _FL[key]
    import os, json
    from goldlab.world.store import ROOT
    fn = os.path.join(ROOT, 'flight_%s.json' % '_'.join('%g' % v for v in key))
    if os.path.exists(fn):
        with open(fn, encoding='utf-8') as f: _FL[key] = json.load(f)
        return _FL[key]
    from goldlab.instruments import resolvent
    W = _w31(); ts = np.linspace(0, T, frames)
    pos, D = resolvent.pair_evolve(W, m1, m2, alpha, (-5.0, b, 0.0), (k, 0.0, 0.0), (0.0, 0.0, 0.0), (0, 0, 0), ts, Kmax=Kmax, dens=True)
    xa = W['XA'][:, 1:] - W['xc'][1:]; fr = []
    for d1, d2 in D:
        s1 = np.nonzero(d1 > d1.max() * 0.02)[0]; s2 = np.nonzero(d2 > d2.max() * 0.02)[0]
        fr.append(dict(i1=s1.tolist(), v1=np.round(d1[s1] / d1.max(), 3).tolist(), i2=s2.tolist(), v2=np.round(d2[s2] / d2.max(), 3).tolist()))
    nm = int((W['kk'] <= min(Kmax, float(W['Kres']))).sum())
    # Угол отклонения лёгкого пакета по центру масс (Δθ, град) и минимальное сближение r_min
    p1 = pos[:, 0, :]; p2 = pos[:, 1, :]
    v_in = p1[min(2, len(p1) - 1)] - p1[0]
    v_out = p1[-1] - p1[max(0, len(p1) - 3)]
    nv = max(float(np.linalg.norm(v_in) * np.linalg.norm(v_out)), 1e-9)
    ang_deg = round(float(math.degrees(math.acos(float(np.clip(np.dot(v_in, v_out) / nv, -1.0, 1.0))))), 2)
    r_min = round(float(np.linalg.norm(p1 - p2, axis=1).min()), 3)
    out = dict(pts=np.round(xa, 3).tolist(), frames=fr, ts=ts.tolist(), pos=np.round(pos, 3).tolist(),
               angle_deg=ang_deg, r_min=r_min, alpha=float(alpha), b=float(b), k=float(k),
               notes=['Точное 2-частичное квантовое рассеяние на 3+1 кристалле (%d × %d мод, GPU, без Монте-Карло).' % (nm, nm),
                      'Отклонение лёгкого пакета: Δθ = %.2f° · минимальное сближение r_min = %.3f (b=%.2f, k=%.2f, α=%.2f).' % (ang_deg, r_min, b, k, alpha)])
    _FL[key] = out
    try:
        with open(fn, 'w', encoding='utf-8') as f: json.dump(out, f)
    except Exception: pass
    return out
