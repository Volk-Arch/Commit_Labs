"""ДВИЖОК МИРА 3+1 (первая версия, 23 окт.; журнал `track31-doc` §50).
Идея (вопрос пользователя): не собирать каждый опыт заново со своими условиями, а один раз задать правила мира, собрать по ним предметы (электрон, водород, …),
сохранить их и переносить готовыми в опыты — сталкивать, класть в поле, освещать. Каждое место, где правило вписано руками, — явная строка в RULES:
это и есть ответ на вопрос «что надо добавить в мир, чтобы оно появилось само»; задача — сокращать этот список.
Слои: [порядок] — из ядра и счёта; [руками] — условие мира (одно на весь мир, а не на опыт); [прибор] — только чтение."""
import os, math, json, hashlib, time
import numpy as np
from scipy.sparse.linalg import eigsh, LinearOperator, cg

RULES = [
    ('ядро', 'событие есть ⟺ тень в шаре; раньше ⟺ разность в конусе', 'порядок', 'core.py'),
    ('срез и решётка счёта', 'срез — слой кристалла; узлы — счётом, ячейка — куб (симметрия кристалла)', 'порядок', 'track31-doc §6–8, §45'),
    ('кинетика атомов', 'точный импульс решётки p²/2m (на длинных волнах = оператору порядка; для отклика моря непригоден)', 'выбор', '§9, §35–36'),
    ('поле заряда', 'мгновенный Пуассон того же оператора (−Δ)⁻¹, κ/r на больших расстояниях', 'порядок', '§7'),
    ('ядро атома', 'неподвижный точечный заряд на узле: точечность — следствие разделения масштабов (r_p/a₀ = 1.6·10⁻⁵, протон из битов — §63); неподвижность и масса — руками', 'руками', '§63'),
    ('масса электрона m, связь κ = α', 'числа мира', 'руками', '§31, §37, §42'),
    ('внутреннее состояние частицы', 'одна сущность: 5 фермионных мод (r, g, b | u, d), чётный набор, на левом спиноре — одно поколение (16); нумерация мод в событии своя → поля на связях '
     '(принцип калибровки); заряды — engine31.particle(), заряды ядра и электрона в атомах — engine31.charge() (p = +1, e = −1 из битов)', 'руками', '§55, §60, §64а'),
    ('нарушение и числа', 'ломка Пати — Салам → СМ: конденсат пустого состояния битов (правило-кандидат, §79; кто и на каком масштабе — руками); Хиггс (SU(2)×U(1) → U(1)) — бидублет-тень x* (§70); константы связи, массы, 3 поколения', 'руками', '§42, §60, §70, §79'),
    ('внешнее поле прибора', 'однородное поле F·z (условие опыта, не мира)', 'опыт', '—'),
]

_DIR = os.environ.get('GOLDLAB_ENGINE', os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'work', 'engine'))

class World:
    """[решётка] периодическая решётка счёта N³ (шаг ā = 1); кинетика — точный импульс; поле ядра — (−Δ)⁻¹ той же решётки (бесконечной, `instruments31.coulomb`)."""
    def __init__(self, N, m=1.0, kap=0.25):
        from goldlab.instruments.lattice import coulomb, kgrid
        self.N, self.m, self.kap = N, m, kap; self.sh = (N,) * 3
        self.G = coulomb(N); P = kgrid(N); self.T = (P ** 2).sum(-1) / (2 * m)
        x = np.fft.fftfreq(N, 1.0 / N); self.X = np.stack(np.meshgrid(x, x, x, indexing='ij'), -1)   # минимальные образы, ядро — узел 0
    def V_nucleus(self, pos=(0, 0, 0), Z=None):
        if Z is None: Z = float(-charge('p') * charge('e'))                           # заряды протона и электрона — из правила 5 битов (= 1)
        return -Z * self.kap * np.roll(self.G, tuple(int(p) for p in pos), axis=(0, 1, 2))
    def H(self, V):
        return lambda v: (np.fft.ifftn(self.T * np.fft.fftn(v.reshape(self.sh))) + V * v.reshape(self.sh)).ravel()
    def evolve(self, psi, V_of_t, t0, t1, dt, measure=None, every=20):
        """[решатель] расщепление: e^{−iVdt/2} e^{−iTdt} e^{−iVdt/2}; V_of_t(t) — потенциал в момент t."""
        eT = np.exp(-1j * dt * self.T); out = []; n = int(round((t1 - t0) / dt)); t = t0
        for k in range(n):
            psi = np.exp(-0.5j * dt * V_of_t(t)) * psi; psi = np.fft.ifftn(eT * np.fft.fftn(psi)); t += dt; psi = np.exp(-0.5j * dt * V_of_t(t)) * psi
            if measure is not None and (k % every == every - 1 or k == n - 1): out.append((t, measure(psi)))
        return psi, out

def fingerprint(*arrays):
    h = hashlib.sha256()
    for a in arrays: h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()[:12]

def build_hydrogen(N=56, m=1.0, kap=0.25, save=True):
    """ПРЕДМЕТ «водород 1s»: нижнее состояние электрона в поле неподвижного заряда на решётке счёта; собирается один раз и сохраняется вместе с правилами."""
    W = World(N, m, kap); V = W.V_nucleus(); Hf = W.H(V)
    w, U = eigsh(LinearOperator((N ** 3,) * 2, matvec=lambda v: Hf(v).real, dtype=float), k=1, which='SA', tol=1e-11)
    psi = U[:, 0].reshape(W.sh); psi /= np.linalg.norm(psi); psi *= np.sign(psi[0, 0, 0])
    obj = dict(kind='водород 1s', N=N, m=m, kap=kap, E=float(w[0]), a0=1 / (m * kap), rules=[r[0] for r in RULES if r[2] != 'опыт'],
               made=time.strftime('%Y-%m-%d %H:%M'), fp=fingerprint(psi.astype(np.float32)))
    if save:
        os.makedirs(os.path.join(_DIR, 'objects'), exist_ok=True)
        np.savez_compressed(os.path.join(_DIR, 'objects', 'H1s_N%d_m%g_k%g.npz' % (N, m, kap)), psi=psi.astype(np.float64), meta=json.dumps(obj, ensure_ascii=False))
    return psi, obj

def load(kind='H1s', N=56, m=1.0, kap=0.25, Z=1.0):
    p = os.path.join(_DIR, 'objects', ('%s_N%d_m%g_k%g' % (kind, N, m, kap)) + ('' if Z == 1 else '_Z%g' % Z) + '.npz')
    if not os.path.exists(p): return None, None
    z = np.load(p); return z['psi'], json.loads(str(z['meta']))

def coulomb_at(W, R, Z=1.0):
    """[решётка] потенциал точечного заряда в произвольной (не узловой) точке R: Фурье-сдвиг (−Δ)⁻¹ той же решётки (периодически), −Z·κ·4π/q²·e^{−iq·R}."""
    from goldlab.instruments.lattice import kgrid
    if not hasattr(W, '_q2'):
        P = kgrid(W.N); W._P = P; W._q2 = (P ** 2).sum(-1); W._Vq = np.where(W._q2 > 0, -4 * math.pi / np.maximum(W._q2, 1e-30), 0.0)
    ph = np.exp(-1j * (W._P[..., 0] * R[0] + W._P[..., 1] * R[1] + W._P[..., 2] * R[2]))
    try:
        from scipy import fft as _sf; return Z * W.kap * _sf.ifftn(W._Vq * ph, workers=-1).real
    except ImportError: return Z * W.kap * np.fft.ifftn(W._Vq * ph).real

def coulomb_open(W, R, Z=1.0, rc=16):
    """[решётка] поле заряда в произвольной точке R БЕЗ периодических образов: заряд делится на 8 ближайших узлов (облако в ячейке, веса трилинейные),
    от каждого узла — G бесконечной решётки (та же, что у ядра; окно `World.G`) до rc/2, 1/|d| дальше rc и плавная сшивка между (G·r → 1 с точностью ~1%).
    Координаты электрона — минимальные образы относительно ядра (узел 0); R — истинное положение (не сворачивается). Так поле пролетающего заряда открытое:
    у Фурье-сдвига (`coulomb_at`) есть образы и компенсирующий фон, они портят поле на расстояниях, сравнимых с коробкой."""
    X = W.X; N = W.N; Rf = np.floor(R).astype(int); fr = np.array(R, float) - Rf; V = np.zeros(W.sh)
    for c in np.ndindex(2, 2, 2):
        w = np.prod([fr[i] if c[i] else 1 - fr[i] for i in range(3)])
        if w < 1e-12: continue
        n = Rf + np.array(c); d = X - n; r = np.sqrt((d ** 2).sum(-1)); sw = np.clip((r - rc / 2) / (rc / 2), 0, 1); sw = sw * sw * (3 - 2 * sw)   # плавная сшивка rc/2…rc
        Gl = np.where(r <= rc, W.G[tuple(np.mod(d[..., i], N).astype(int) for i in range(3))], 0.0)
        g = (1 - sw) * Gl + sw / np.maximum(r, 1e-9)
        V += w * g
    return -Z * W.kap * V

def build_states(N=80, m=1.0, kap=0.25, k=5, save=True, Z=1.0):
    """ПРЕДМЕТ «водород, нижние k уровней» (1s, 2s, 2p×3 …) на той же решётке; собирается один раз. Z ≠ 1 — тот же предмет при другом заряде ядра
    (семейство масштабов: «предмет со свободой сжатия», §64; Z = 1 — обычный водород)."""
    W = World(N, m, kap); V = W.V_nucleus(Z=Z); Hf = W.H(V)
    w, U = eigsh(LinearOperator((N ** 3,) * 2, matvec=lambda v: Hf(v).real, dtype=float), k=k, which='SA', tol=1e-11)
    o = np.argsort(w); w, U = w[o], U[:, o]
    obj = dict(kind='водород, %d нижних уровней' % k + ('' if Z == 1 else ' (масштаб: заряд ядра %g)' % Z), N=N, m=m, kap=kap, Z=Z, E=[float(x) for x in w], a0=1 / (m * kap), rules=[r[0] for r in RULES if r[2] != 'опыт'],
               made=time.strftime('%Y-%m-%d %H:%M'), fp=fingerprint(U.astype(np.float32)))
    if save:
        os.makedirs(os.path.join(_DIR, 'objects'), exist_ok=True)
        nm = 'Hlev_N%d_m%g_k%g' % (N, m, kap) + ('' if Z == 1 else '_Z%g' % Z)
        np.savez_compressed(os.path.join(_DIR, 'objects', nm + '.npz'), psi=U.reshape(W.sh + (k,)).astype(np.float64), meta=json.dumps(obj, ensure_ascii=False))
    return U.reshape(W.sh + (k,)), obj


# ---------- правило «5 битов» кодом (§60, §64а): частица = чётный набор из 5 битов (r, g, b | u, d) на левом спиноре ----------
from fractions import Fraction as _F
_NAMES = {(0, 0): 'ν^c', (2, 0): 'u^c', (1, 1): 'Q', (0, 2): 'e^c', (3, 1): 'L', (2, 2): 'd^c'}

def particle(bits):
    """bits — 5 битов (r, g, b, u, d), число «да» чётно. Возвращает тип, гиперзаряд Y = −n_цвет/3 + n_слаб/2, T₃ и заряд Q = T₃ + Y (всё — из битов, без таблиц)."""
    assert len(bits) == 5 and sum(bits) % 2 == 0, 'правило: чётное число «да»'
    nc, nw = sum(bits[:3]), sum(bits[3:]); Y = _F(-nc, 3) + _F(nw, 2)
    T3 = _F(1, 2) if (bits[3] and not bits[4]) else (_F(-1, 2) if (bits[4] and not bits[3]) else _F(0))
    return dict(kind=_NAMES[(nc, nw)], Y=Y, T3=T3, Q=T3 + Y)

def charge(name):
    """заряды предметов движка из битов: электрон — L с битом d, протон — uud (кварк Q с битом u ×2 и с битом d), нейтрон — udd."""
    e = particle((1, 1, 1, 0, 1))['Q']; u = particle((1, 0, 0, 1, 0))['Q']; d = particle((1, 0, 0, 0, 1))['Q']
    return {'e': e, 'u': u, 'd': d, 'p': 2 * u + d, 'n': u + 2 * d}[name]
