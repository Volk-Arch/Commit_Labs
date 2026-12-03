"""ЕДИНЫЙ МИР — каркас объединения вкладок (один кристалл-движок, композируемые операции).
Мир Z = (окно кристалла, вещество). Операции над ОДНИМ миром, а не исключающие режимы/вкладки:
  заселить (начальные данные: сорт/место/импульс, как T_μν) · расти (окно r(η)) · эволюция (один F)
  · добавить/столкнуть · прочитать.
Прежние window/dust/matter и решатели crystal/full/archive — это опции одного мира; Песочница/Коллайдер/Атом/Расширение
стекаются сюда. Субстрат — кристалл (core.crystal / поток simulate / Lab31 / unified F); engine31-сцены пока отдельно
(legacy, перенос после перестройки), dust — классический предел (перенос отдельно).
Сессия хранит КОНФИГУРАЦИЮ мира (начальные данные + операции) и, для вещества-частиц, СОСТОЯНИЕ живой эволюции (play.Sim).
Интерактивная пошаговая эволюция (§639): step() — один кадр (dt), состояние сохраняется между шагами; add/collide внедряют
частицы/пучки в живое состояние на ходу. simulate рефакторен в класс Sim (пакетная обёртка simulate сохранена, бит-в-бит).
Полная композиция «квантовые атомы + рост окна + столкновения вместе» — следующий шаг; честно помечена. Не ломает прежние вкладки.
"""
import numpy as np
from goldlab.lab import play as PL

SEEDS = ['пусто', 'пыль', 'атомы', 'кварки', 'своё']


class World:
    """Сессия единого мира: конфигурация (начальные данные + операции) и расчёт кристалл-движком."""
    def __init__(self, seed='пыль', **kw):
        self.cfg = dict(seed='пыль', items=[], n=120, R=6.0, sort='n', growth=0.0,
                        T=40.0, frames=60, alpha=1.0, sigma=0.0, kappa=0.0, lam=2.0,
                        Bz=0.0, decays=True, vertices=True, fidelity='темп', box=30.0,
                        on_crystal=True, rho=4.0, infinite=False, boundary='open')
        self.cfg.update(kw)
        self.sim = None; self._frames = None; self._times = None      # состояние живой эволюции (Sim) для частиц
        self.populate(seed)

    # ---- операции над миром (меняют конфигурацию/начальные данные) ----
    def populate(self, seed, items=None):
        """заселить: начальные данные мира (сорт/место/импульс). Пресеты — те же, что в Песочнице/Коллайдере."""
        self.sim = None; self._frames = None; self._times = None      # новое заселение — состояние с нуля
        self.cfg['seed'] = seed
        if seed == 'своё': self.cfg['items'] = list(items if items is not None else self.cfg.get('items', []))
        elif seed == 'пыль': self.cfg['items'] = PL.dust(n=int(self.cfg['n']), R=self.cfg['R'], sort=self.cfg['sort'])
        elif seed == 'кварки': self.cfg['items'] = PL.preset('протон из трёх кварков')
        elif seed == 'атомы': self.cfg['items'] = PL.preset('атом водорода')   # квантовое заселение — читается grow (см. run)
        else: self.cfg['items'] = []                                          # пусто
        return self

    def grow(self, rate): self.cfg['growth'] = float(rate); return self       # расти: окно r(η) в процессе
    def add(self, items):                                                       # добавить на ходу (в живое состояние, если идёт)
        self.cfg['items'] = self.cfg['items'] + list(items)
        if self.sim is not None: self.sim.add(items)
        return self
    def set(self, **kw):                                                       # условия/эволюция (T, связи, точность, рост…)
        self.cfg.update(kw)
        if self.sim is not None:
            for k in ('growth', 'box', 'alpha', 'sigma', 'kappa', 'Bz', 'boundary'):
                if k in kw: setattr(self.sim, k, float(kw[k]) if k != 'boundary' else kw[k])
            if 'infinite' in kw:
                self.sim.max_trail = 50 if kw['infinite'] else 0
                if kw['infinite'] and self.sim.boundary == 'open':
                    self.sim.boundary = 'torus'
                    self.cfg['boundary'] = 'torus'
        return self
    def kick(self, body_id, dv):
        if self.sim is None: self._start_sim()
        self.sim.kick(body_id, dv); return self._live_result()
    def impulse(self, center, strength):
        if self.sim is None: self._start_sim()
        self.sim.impulse_radial(center, strength); return self._live_result()
    def scale_temp(self, factor):
        if self.sim is None: self._start_sim()
        self.sim.scale_temp(factor); return self._live_result()
    def remove_body(self, body_id):
        if self.sim is None: self._start_sim()
        self.sim.remove_body(body_id); return self._live_result()

    def collide(self, a='e', b='e', anti_b=True, E=5000.0):
        """столкнуть: два пучка навстречу (как Коллайдер) — добавляются к веществу мира (в живое состояние, если идёт)."""
        v = 0.9; items = [dict(sort=a, x=[-2.0, 0, 0], v=[v, 0, 0]), dict(sort=b, anti=anti_b, x=[2.0, 0, 0], v=[-v, 0, 0])]
        self.cfg['items'] = self.cfg['items'] + items
        if self.sim is not None: self.sim.add(items)
        return self

    # ---- живая пошаговая эволюция частиц (состояние Sim между шагами) ----
    def _start_sim(self):
        c = self.cfg; items = c['items'] or PL.dust(n=int(c['n']), R=c['R'], sort=c['sort'])
        inf = bool(c.get('infinite', False))
        bnd = c.get('boundary', 'torus' if inf else 'open')
        self.sim = PL.Sim(items, T=c['T'], frames=int(c['frames']), alpha=c['alpha'], sigma=c['sigma'], kappa=c['kappa'],
                          lam=c['lam'], Bz=c['Bz'], rho=c['rho'], decays=c['decays'], box=c['box'], on_crystal=c['on_crystal'],
                          vertices=c['vertices'], growth=c['growth'], boundary=bnd, max_trail=(50 if inf else 0))
        self._frames = [self.sim.snapshot()]; self._times = [0.0]
    def step(self):
        """эволюция на один кадр (dt); при infinite=True кольцевой буфер O(1) памяти — мир живёт бесконечно (§910)."""
        if self.cfg['seed'] not in ('пыль', 'кварки', 'своё'): raise ValueError('пошаговая эволюция — для вещества-частиц (пыль/кварки/своё); атомы/окно считаются целиком')
        if self.sim is None: self._start_sim()
        self.sim.step(); self._frames.append(self.sim.snapshot()); self._times.append(float(self.sim.t))
        if self.cfg.get('infinite') and len(self._frames) > 90:
            del self._frames[:-90]; del self._times[:-90]
        return self._live_result()
    def _live_result(self):
        return dict(kind='particles', bodies=self.sim.bodies_out(), frames=self._frames, events=self.sim.events, times=self._times,
                    dt=self.sim.dtf, T=self.cfg['T'], box=self.cfg['box'], live=True,
                    notes=['Живая эволюция: шаг = один кадр (dt), состояние мира сохраняется между шагами; добавляй/сталкивай на ходу.',
                           'Закон — счёт: заряды/цвет/тяготение; вершины — аннигиляция/рождение пар/распады; ход — цепочки событий кристалла.'])

    # ---- расчёт: один кристалл-движок по конфигурации ----
    def run(self, progress=None):
        c = self.cfg; seed = c['seed']
        if seed == 'атомы':                                                   # квантовое заселение: связанные объекты на срезе (F)
            from goldlab.lab.grow import grow_world_crystal, grow_world_full
            r = grow_world_full() if c['fidelity'] == 'полная' else grow_world_crystal()
            r['notes'] = ['Единый мир · квантовое заселение (связанные объекты на срезе, F). Рост окна и столкновения вместе с квантовыми атомами — следующий шаг композиции.'] + r.get('notes', [])
            return r
        if seed == 'пусто' and c['growth'] > 0:                               # рост окна без вещества — законный способ растить кристалл
            r = PL.expand_world(mode='window', R=c['R'], rate=c['growth'], steps=int(c['frames']))
            r['notes'] = ['Единый мир · рост окна r(η) (кристалл растёт, вещество не заселено). Заселить можно операцией «заселить».'] + r.get('notes', [])
            return r
        # вещество-частицы на кристалле потоком: ход = цепочки, закон = счёт, вершины (аннигиляция/пары/распады) — один движок Песочницы/Коллайдера
        items = c['items'] or PL.dust(n=int(c['n']), R=c['R'], sort=c['sort'])
        r = PL.simulate(items, T=c['T'], frames=int(c['frames']), alpha=c['alpha'], sigma=c['sigma'], kappa=c['kappa'],
                        lam=c['lam'], Bz=c['Bz'], decays=c['decays'], vertices=c['vertices'], box=c['box'],
                        on_crystal=c['on_crystal'], rho=c['rho'], progress=progress, growth=c['growth'])
        notes = ['Единый мир · вещество на кристалле потоком (один движок Песочницы/Коллайдера): ход — цепочки событий, закон — счёт, вершины — аннигиляция/рождение пар/распады.',
                 'Операции: заселить (начальные данные) · добавить · столкнуть · эволюция · рост окна. Квантовые атомы+столкновения вместе — следующий шаг композиции.']
        if c['growth'] > 0: notes.append('Рост окна с веществом: мир расширяется box(t)=box·(1+growth·t), частицы эволюционируют в расширяющемся окне.')
        r['notes'] = notes
        return r


# ---- реестр сессий (каркас: сессия = конфигурация мира) ----
WORLDS = {}
def new_world(seed='пыль', **kw):
    wid = 'w%d' % (len(WORLDS) + 1); WORLDS[wid] = World(seed, **kw); return wid
def get_world(wid): return WORLDS.get(wid)