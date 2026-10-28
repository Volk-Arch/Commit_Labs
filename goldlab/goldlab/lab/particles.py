"""ЧАСТИЦЫ — из битов события.
Событие несёт 5 битов (r, g, b | u, d): половина спинора тени (§77). Чётный набор битов — одна из 16 частиц поколения; её заряды считаются из битов (§60, §64а):
Y = −n_цвет/3 + n_слаб/2, T₃ = ±½ по слабым битам, Q = T₃ + Y. Составные частицы — из частиц; атомы — связанные состояния, собранные по правилам мира один раз."""
import itertools
from fractions import Fraction
from goldlab import engine31 as E

def from_bits(bits):
    """биты события → частица: тип и заряды (без таблиц)."""
    p = E.particle(list(bits)); return dict(bits=''.join(map(str, bits)), kind=p['kind'], Q=p['Q'], Y=p['Y'], T3=p['T3'])

def generation():
    """все 16 частиц одного поколения (чётные наборы 5 битов)."""
    return [from_bits(b) for b in itertools.product((0, 1), repeat=5) if sum(b) % 2 == 0]

E_BITS, U_BITS, D_BITS = (1, 1, 1, 0, 1), (1, 0, 0, 1, 0), (1, 0, 0, 0, 1)

def _q(parts): return sum((from_bits(b)['Q'] for b in parts), Fraction(0))

# что можно положить в мир: имя → из каких частиц, заряд, что кладёт движок
CATALOG = {
    'электрон': dict(made=[E_BITS], what='волновой пакет электрона', engine='электрон', group='частицы'),
    'протон': dict(made=[U_BITS, U_BITS, D_BITS], what='точечное ядро (заряд из битов u + u + d)', engine='протон', group='частицы'),
    'ядро гелия': dict(made=[U_BITS] * 6 + [D_BITS] * 6, what='точечное ядро: 2 протона + 2 нейтрона', engine='ядро', Z=2, group='частицы'),
    'водород': dict(made=[U_BITS, U_BITS, D_BITS, E_BITS], what='протон + электрон в нижнем состоянии (собрано по правилам мира один раз)', engine='водород', group='атомы'),
    'гелий': dict(made=[U_BITS] * 6 + [D_BITS] * 6 + [E_BITS] * 2, what='ядро гелия + 2 электрона (собрано по правилам мира)', engine='гелий', group='атомы'),
    'молекула H₂': dict(made=([U_BITS, U_BITS, D_BITS, E_BITS]) * 2, what='два протона + два электрона (собрано по правилам мира)', engine='молекула H₂', group='атомы'),
}
for k, v in CATALOG.items(): v['Q'] = str(_q(v['made'])); v['name'] = k

# условия опыта — не частицы мира, а то, что ставит экспериментатор
CONDITIONS = {
    'внешнее поле': dict(engine='поле', what='однородное поле вдоль x (прибор, не мир)', param=('F', 'сила поля (ат. ед.)', 0.01)),
    'поглощающая граница': dict(engine='поглощающая граница', what='края куска мира гасят уходящую волну', param=None),
    'рождение пар (вакуум кристалла)': dict(engine='пары', what='срез кристалла 3+1, вакуум — заполненное море; импульс поля вдоль x рвёт пары (без предметов)', param=('E', 'сила поля (в шагах кристалла)', 0.12)),
}

# ---------- частицы мира кристалла: возбуждения над морем (track31-doc §271) ----------
def excitations(Psi, e, V, d, Psi0=None):
    """кто есть где. Psi — занятые состояния (столбцы) сейчас; (e, V) — спектр H сейчас; d — компонент спинора на событии.
    Частица — занятое состояние с E > 0, античастица — пустое с E < 0 (дырка в море). Заряд по событиям: δρ = ρ − ρ_вакуума (Psi0 — занятые вакуума).
    Возвращает плотности частиц и дырок по событиям, их числа и δρ (если дан Psi0)."""
    import numpy as np
    A = V.conj().T @ Psi; occ = (np.abs(A) ** 2).sum(1); up = e > 0                     # заселённость каждого состояния H
    Vp = V[:, up] * np.sqrt(occ[up]); Vm = V[:, ~up] * np.sqrt(np.clip(1 - occ[~up], 0, 1))
    part = (np.abs(Vp) ** 2).sum(1).reshape(-1, d).sum(1); hole = (np.abs(Vm) ** 2).sum(1).reshape(-1, d).sum(1)
    out = dict(particles=part, holes=hole, n_particles=float(occ[up].sum()), n_holes=float((1 - occ[~up]).sum()))
    if Psi0 is not None: out['charge'] = ((np.abs(Psi) ** 2).sum(1) - (np.abs(Psi0) ** 2).sum(1)).reshape(-1, d).sum(1)
    return out
