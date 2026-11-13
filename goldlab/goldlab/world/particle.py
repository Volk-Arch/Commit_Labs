"""ЧАСТИЦА — единственное, что в мир вставляется руками (журнал track31-doc §513–§514).
Вставка = (сорт, место, импульс). Всё остальное у частицы — из сорта, не числами опыта:
  биты — пять битов спинора тени SO(10) (по одному на плоскость, instruments.spinor10): первые три — цвет, последние два — слабые;
  заряд — Q = Σ qᵢ·nᵢ − 1, q = (⅓, ⅓, ⅓, 1, 0) (заряд спинора: Σ qᵢ(nᵢ − ½)); цвет — есть, если цветовые биты не все равны;
  античастица — все пять битов перевёрнуты (C спинора): заряд и цвет обратные;
  масса — с кристалла (instruments.masses: повороты на местах C(k), показатель n, единица); на сетке опыта сохраняются отношения масс,
  абсолютный масштаб (щель самого тяжёлого) — разрешение сетки, условие опыта.
Поколение — глубина в окне (сколько шагов ×τ метка переживает): 3 → 1 для e/μ/τ, u/c/t, d/s/b, ν₁/ν₂/ν₃."""
import numpy as np

Q_PLANE = (1 / 3, 1 / 3, 1 / 3, 1.0, 0.0)
FAMILY = {'e': (0, 0, 0, 0, 0), 'ν': (0, 0, 0, 1, 1), 'u': (1, 1, 0, 1, 1), 'd': (1, 1, 0, 0, 0)}     # представитель сорта (цвет — третий бит пустой)
SORTS = {'e': ('e', 1), 'μ': ('e', 2), 'τ': ('e', 3), 'ν1': ('ν', 1), 'ν2': ('ν', 2), 'ν3': ('ν', 3),
         'u': ('u', 1), 'c': ('u', 2), 't': ('u', 3), 'd': ('d', 1), 's': ('d', 2), 'b': ('d', 3)}

def charge(bits): return round(sum(q * n for q, n in zip(Q_PLANE, bits)) - 1, 6)
def coloured(bits): return len(set(bits[:3])) > 1

_MASS = {}
def crystal_mass(sort):
    """масса сорта с кристалла (ГэВ; нейтрино — пересчёт из эВ) — instruments.masses.spectrum (один раз)."""
    if not _MASS:
        from goldlab.instruments.masses import spectrum
        m = spectrum()['masses']; _MASS.update({k: float(v) * (1e-9 if k.startswith('ν') else 1.0) for k, v in m.items()})
    return _MASS[sort]

class Particle:
    """вставленная частица: сорт, место x (1+1 — число, 3+1 — вектор), импульс k; anti — античастица (биты перевёрнуты)."""
    def __init__(self, sort, x=0.0, k=0.0, anti=False, width=6.0):
        fam, gen = SORTS[sort]; b = FAMILY[fam]; self.sort, self.gen, self.anti, self.x, self.k, self.width = sort, gen, anti, x, k, width
        self.bits = tuple(1 - v for v in b) if anti else b
    @property
    def charge(self): return charge(self.bits)
    @property
    def colour(self): return coloured(self.bits)
    @property
    def mass(self): return crystal_mass(self.sort)
    def __repr__(self): return '%s%s(x=%s, k=%s, Q=%+.3g)' % ('анти-' if self.anti else '', self.sort, self.x, self.k, self.charge)

def grid_masses(particles, top=0.3):
    """щели на сетке опыта с отношениями масс кристалла: самому тяжёлому — top (разрешение сетки)."""
    mx = max(p.mass for p in particles); return [top * p.mass / mx for p in particles]
