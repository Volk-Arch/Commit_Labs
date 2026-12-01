"""ЧАСТИЦА ИЗ БИТОВ — единственное, что в мир кладётся руками (журнал track31-doc §60, §64а, §513–§514).
Событие несёт 5 битов (r, g, b | u, d) — половина спинора тени. Частица — чётный набор битов (16 одного поколения); всё остальное — из битов, без таблиц:
  гиперзаряд Y = −n_цвет/3 + n_слаб/2, T₃ = ±½ по слабым битам, заряд Q = T₃ + Y; цвет — есть, если цветовые биты не все равны;
  античастица — заряды обратные; поколение — глубина в окне (сколько шагов ×τ метка переживает): 1, 2, 3;
  масса — с кристалла: её читает прибор instruments.masses (повороты на местах C(k), показатель n, единица) и кладёт в MASSES; на сетке опыта сохраняются отношения масс,
  абсолютный масштаб (щель самого тяжёлого) — разрешение сетки, условие опыта.
Вставка = (сорт, место, импульс)."""
from fractions import Fraction as _F
import itertools

_NAMES = {(0, 0): 'ν^c', (2, 0): 'u^c', (1, 1): 'Q', (0, 2): 'e^c', (3, 1): 'L', (2, 2): 'd^c'}

def from_bits(bits):
    """bits — 5 битов (r, g, b, u, d), число «да» чётно. Тип, гиперзаряд Y, T₃ и заряд Q (всё — из битов)."""
    assert len(bits) == 5 and sum(bits) % 2 == 0, 'правило: чётное число «да»'
    nc, nw = sum(bits[:3]), sum(bits[3:]); Y = _F(-nc, 3) + _F(nw, 2)
    T3 = _F(1, 2) if (bits[3] and not bits[4]) else (_F(-1, 2) if (bits[4] and not bits[3]) else _F(0))
    return dict(kind=_NAMES[(nc, nw)], Y=Y, T3=T3, Q=T3 + Y, colour=len(set(bits[:3])) > 1)

def generation():
    """все 16 частиц одного поколения (чётные наборы 5 битов)."""
    return [dict(bits=''.join(map(str, b)), **from_bits(b)) for b in itertools.product((0, 1), repeat=5) if sum(b) % 2 == 0]

# сорта: биты представителя (цвет — первый бит) и поколение
E_BITS, NU_BITS, U_BITS, D_BITS = (1, 1, 1, 0, 1), (1, 1, 1, 1, 0), (1, 0, 0, 1, 0), (1, 0, 0, 0, 1)
FAMILY = {'e': E_BITS, 'ν': NU_BITS, 'u': U_BITS, 'd': D_BITS}
SORTS = {'e': ('e', 1), 'μ': ('e', 2), 'τ': ('e', 3), 'ν1': ('ν', 1), 'ν2': ('ν', 2), 'ν3': ('ν', 3),
         'u': ('u', 1), 'c': ('u', 2), 't': ('u', 3), 'd': ('d', 1), 's': ('d', 2), 'b': ('d', 3)}

MASSES = {}                                  # масса сорта (ГэВ) — её читает прибор instruments.masses с кристалла и кладёт сюда (masses.use_in_world); мир масс не хранит
MASSES_SOURCE = None                         # 'кристалл' или внешний источник — чтобы подмена масс не была молчаливой
def set_masses(m, source='заданные внешне'):
    global MASSES_SOURCE
    MASSES.update({k: float(v) for k, v in m.items()}); MASSES_SOURCE = source
def crystal_mass(sort):
    if sort not in MASSES: raise KeyError('масса сорта %s не задана: instruments.masses.use_in_world() кладёт массы кристалла' % sort)
    return MASSES[sort]

LIGHT = 'γ'                                  # свет: не набор битов, а поворот кадра тени (калибровочное поле — часть геометрии, канон 09); вставляется как безмассовая амплитуда без заряда
DARK = 'D'                                   # тёмный майорановский фермион 0-формы (1, s=1/2) вне спинора 16 (§616+§914): нет битов тени ⇒ Q=0, цвет=0; R-чётность P_R=(−1)^{3(B−L)+2s}=−1 (точная симметрия SO(10)→PS-D) запрещает распад в СМ; масса = ступень пары 2·MG·τ⁻²⁰
class Particle:
    """Вставленная частица: сорт, место и импульс. γ — свет; D — тёмный майорановский фермион 0-формы (1, s=½), сам себе античастица, P_R = −1."""
    def __init__(self, sort, x=0.0, k=0.0, anti=False, width=6.0):
        self.sort, self.anti, self.x, self.k, self.width = sort, anti, x, k, width
        if sort == LIGHT: self.gen, self.bits = 0, None; self.q = dict(kind='γ', Y=_F(0), T3=_F(0), Q=_F(0), colour=False); return
        if sort == DARK:
            self.anti = False; self.gen, self.bits = 0, None
            self.q = dict(kind='тёмное', Y=_F(0), T3=_F(0), Q=_F(0), colour=False); return       # from_bits для D не вызывается
        fam, gen = SORTS[sort]; self.gen = gen; self.bits = FAMILY[fam]; self.q = from_bits(self.bits)
    @property
    def charge(self): return float(-self.q['Q'] if self.anti else self.q['Q'])
    @property
    def colour(self): return self.q['colour']
    @property
    def mass(self): return 0.0 if self.sort == LIGHT else crystal_mass(self.sort)
    @property
    def spin(self): return 1.0 if self.sort == LIGHT else 0.5
    @property
    def r_parity(self):
        """Точная материальная R-чётность P_R = (−1)^{3(B−L)+2s} ломки SO(10)→PS-D→СМ (§914):
        все частицы СМ (фермионы 16 и бозоны 10/45/126) имеют +1; майорановский 0-форм фермион D имеет −1 (абсолютно устойчив)."""
        if self.sort == DARK: return -1
        return +1
    @property
    def boson(self): return self.sort == LIGHT
    def __repr__(self): return '%s%s(x=%s, k=%s, Q=%+.3g)' % ('анти-' if self.anti else '', self.sort, self.x, self.k, self.charge)

def grid_masses(particles, top=0.3):
    """щели на сетке опыта с отношениями масс кристалла: самому тяжёлому — top (разрешение сетки)."""
    mx = max(p.mass for p in particles); return [top * p.mass / mx if mx > 0 else 0.0 for p in particles]
