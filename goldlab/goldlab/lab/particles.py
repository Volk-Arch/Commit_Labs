"""ЧАСТИЦЫ — из битов события.
Событие несёт 5 битов (r, g, b | u, d): половина спинора тени (§77). Чётный набор битов — одна из 16 частиц поколения; её заряды считаются из битов (§60, §64а):
Y = −n_цвет/3 + n_слаб/2, T₃ = ±½ по слабым битам, Q = T₃ + Y. Составные частицы — из частиц; атомы — связанные состояния, собранные по правилам мира один раз."""
import itertools
from fractions import Fraction
from goldlab.world.particle import from_bits as _fb, generation as _gen, E_BITS, U_BITS, D_BITS

def from_bits(bits):
    """биты события → частица: тип и заряды (без таблиц)."""
    p = _fb(list(bits)); return dict(bits=''.join(map(str, bits)), kind=p['kind'], Q=p['Q'], Y=p['Y'], T3=p['T3'])

def generation():
    """все 16 частиц одного поколения (чётные наборы 5 битов)."""
    return [from_bits(b) for b in itertools.product((0, 1), repeat=5) if sum(b) % 2 == 0]



# что можно положить в мир: имя → из каких частиц, заряд, что кладёт движок
def excitations(Psi, e, V, d, Psi0=None, legs=None):
    """кто есть где. Psi — занятые состояния (столбцы) сейчас; (e, V) — спектр H сейчас; d — компонент спинора на событии.
    Частица — занятое состояние с E > 0, античастица — пустое с E < 0 (дырка в море). Заряд по событиям: δρ = ρ − ρ_вакуума (Psi0 — занятые вакуума).
    Возвращает плотности частиц и дырок по событиям, их числа и δρ (если дан Psi0)."""
    import numpy as np
    A = V.conj().T @ Psi; occ = (np.abs(A) ** 2).sum(1); up = e > 0                     # заселённость каждого состояния H
    Vp = V[:, up] * np.sqrt(occ[up]); Vm = V[:, ~up] * np.sqrt(np.clip(1 - occ[~up], 0, 1))
    part = (np.abs(Vp) ** 2).sum(1).reshape(-1, d).sum(1); hole = (np.abs(Vm) ** 2).sum(1).reshape(-1, d).sum(1)
    out = dict(particles=part, holes=hole, n_particles=float(occ[up].sum()), n_holes=float((1 - occ[~up]).sum()))
    if legs is not None:                                                                  # без моря: ноги вершины (§515) — античастица там, откуда нога ушла из отрицательных частот
        neg = (np.abs(V[:, ~up] * np.sqrt(occ[~up])) ** 2).sum(1).reshape(-1, d).sum(1)
        out['holes'] = np.clip((np.abs(legs) ** 2).sum(1).reshape(-1, d).sum(1) - neg, 0, None); out['n_holes'] = float(legs.shape[1] - occ[~up].sum())
    if Psi0 is not None: out['charge'] = ((np.abs(Psi) ** 2).sum(1) - (np.abs(Psi0) ** 2).sum(1)).reshape(-1, d).sum(1)
    return out
