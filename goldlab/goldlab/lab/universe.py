"""ЕДИНЫЙ МИР — каркас объединения вкладок (один кристалл-движок, композируемые операции).
Мир Z = (окно кристалла, вещество). Операции над ОДНИМ миром, а не исключающие режимы/вкладки:
  заселить (начальные данные: сорт/место/импульс, как T_μν) · расти (окно r(η)) · эволюция (один F)
  · добавить/столкнуть · прочитать.
Прежние window/dust/matter и решатели crystal/full/archive — это опции одного мира; Песочница/Коллайдер/Атом/Расширение
стекаются сюда. Субстрат — кристалл (core.crystal / поток simulate / Lab31 / unified F); engine31-сцены пока отдельно
(legacy, перенос после перестройки), dust — классический предел (перенос отдельно).
Каркас: сессия хранит КОНФИГУРАЦИЮ мира (начальные данные + операции), расчёт — тем же кристалл-движком по конфигу.
Живая пошаговая эволюция (инкрементальный F-шаг без пересчёта с нуля) и полная композиция «квантовые атомы + рост окна +
столкновения вместе» — следующие шаги; здесь композиция честно помечена. Не ломает прежние вкладки.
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
                        on_crystal=True, rho=4.0)
        self.cfg.update(kw)
        self.populate(seed)

    # ---- операции над миром (меняют конфигурацию/начальные данные) ----
    def populate(self, seed, items=None):
        """заселить: начальные данные мира (сорт/место/импульс). Пресеты — те же, что в Песочнице/Коллайдере."""
        self.cfg['seed'] = seed
        if seed == 'своё': self.cfg['items'] = list(items if items is not None else self.cfg.get('items', []))
        elif seed == 'пыль': self.cfg['items'] = PL.dust(n=int(self.cfg['n']), R=self.cfg['R'], sort=self.cfg['sort'])
        elif seed == 'кварки': self.cfg['items'] = PL.preset('протон из трёх кварков')
        elif seed == 'атомы': self.cfg['items'] = PL.preset('атом водорода')   # квантовое заселение — читается grow (см. run)
        else: self.cfg['items'] = []                                          # пусто
        return self

    def grow(self, rate): self.cfg['growth'] = float(rate); return self       # расти: окно r(η) в процессе
    def add(self, items): self.cfg['items'] = self.cfg['items'] + list(items); return self   # добавить на ходу
    def set(self, **kw): self.cfg.update(kw); return self                     # условия/эволюция (T, связи, точность…)

    def collide(self, a='e', b='e', anti_b=True, E=5000.0):
        """столкнуть: два пучка навстречу (как Коллайдер) — добавляются к веществу мира."""
        v = 0.9; items = [dict(sort=a, x=[-2.0, 0, 0], v=[v, 0, 0]), dict(sort=b, anti=anti_b, x=[2.0, 0, 0], v=[-v, 0, 0])]
        self.cfg['items'] = self.cfg['items'] + items; return self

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
                        on_crystal=c['on_crystal'], rho=c['rho'], progress=progress)
        notes = ['Единый мир · вещество на кристалле потоком (один движок Песочницы/Коллайдера): ход — цепочки событий, закон — счёт, вершины — аннигиляция/рождение пар/распады.',
                 'Операции: заселить (начальные данные) · добавить · столкнуть · эволюция. Рост окна вместе с веществом и квантовые атомы+столкновения — следующий шаг композиции.']
        if c['growth'] > 0: notes.append('Рост окна с веществом пока не композируется (окно фиксировано в потоке) — честно ☐, следующий шаг.')
        r['notes'] = notes
        return r


# ---- реестр сессий (каркас: сессия = конфигурация мира) ----
WORLDS = {}
def new_world(seed='пыль', **kw):
    wid = 'w%d' % (len(WORLDS) + 1); WORLDS[wid] = World(seed, **kw); return wid
def get_world(wid): return WORLDS.get(wid)