"""ЗАПИСАННЫЕ СЦЕНЫ миров из порядка (§514): конструктор считает их так же, как со страницы, и кладёт в work/scenes.json (вкладка «Сцены»).
Запуск: python -m goldlab.lab.record — пересчитать и записать (старые сцены решётки счёта остаются)."""
import json, os, time
from goldlab.lab import orderworlds as OW

SCENES = [
    ('кристалл 1+1: b и анти-τ летят навстречу на нити (поле — счёт)', dict(world='кристалл 1+1', items=[dict(name='b', pos=[70], vel=[0.3]), dict(name='τ', anti=True, pos=[130], vel=[-0.3])], conditions=[dict(name='поле зарядов (счёт)', F=0.02)], duration='среднее')),
    ('кристалл 1+1: две массы падают друг на друга (тяготение — темп событий)', dict(world='кристалл 1+1', items=[dict(name='b', pos=[60], vel=[0.0], w=8.0), dict(name='τ', pos=[140], vel=[0.0], w=8.0)], conditions=[dict(name='тяготение (темп от масс)', F=0.004)], duration='короткое')),
    ('кристалл 1+1: электрон в нити выпускает свет (та же вершина, что рождает пары)', dict(world='кристалл 1+1', items=[dict(name='e', pos=[600], vel=[0.0])], conditions=[dict(name='излучение: заряд в нити выпускает свет', F=0.01)], duration='среднее')),
    ('кристалл 1+1: поле рождает пары вершиной, без моря', dict(world='кристалл 1+1', items=[], conditions=[dict(name='поле E: рождение пар вершиной (без частиц)', F=0.0174)], duration='среднее')),
    ('срез 3+1 из порядка: электрон пролетает мимо ядра (поле — счёт)', dict(world='срез 3+1 из порядка', items=[dict(name='e', pos=[-5, 1.5, 0], vel=[0.6, 0, 0])], conditions=[dict(name='поле ядра (закон 1/r на расстоянии из порядка)', F=0.8)], duration='среднее')),
    ('срез 3+1 из порядка: электрон и позитрон сходятся (две частицы одной амплитудой)', dict(world='срез 3+1 из порядка', items=[dict(name='e', pos=[-4, 0.8, 0], vel=[0.5, 0, 0]), dict(name='e', anti=True, pos=[4, -0.8, 0], vel=[-0.5, 0, 0])], conditions=[dict(name='связь двух частиц (счёт)', F=0.6)], duration='короткое')),
    ('срез 3+1 из порядка: уровни в тяготении вставленного ядра', dict(world='срез 3+1 из порядка', items=[dict(name='e', pos=[0, 0, 0], vel=[0, 0, 0])], conditions=[dict(name='тяготение ядра (темп)', F=0.8)], duration='короткое')),
    ('срез 3+1 из порядка: свет пролетает мимо тела, которое гнёт срез (время и пространство)', dict(world='срез 3+1 из порядка', items=[dict(name='γ', pos=[-5, 2.5, 0], vel=[1.0, 0, 0])], conditions=[dict(name='тяготение тела: темп и форма среза', F=0.3)], duration='короткое')),
    ('срез 3+1 из порядка: две массы тянут друг друга (тяготение — темп партнёра)', dict(world='срез 3+1 из порядка', items=[dict(name='ν1', pos=[-3, 0, 0], vel=[0.0, 0.0, 0.01]), dict(name='ν2', pos=[3, 0, 0], vel=[0.0, 0.0, -0.01])], conditions=[dict(name='тяготение двух частиц (темп)', F=0.4)], duration='короткое')),
]

def main(only=None):
    fn = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'work', 'scenes.json')
    old = json.load(open(fn, encoding='utf-8')) if os.path.exists(fn) else []; names = {n for n, _ in SCENES}; old = [s for s in old if s.get('name') not in names or (only and only not in s.get('name', ''))]; new = []
    for name, d in SCENES:
        if only and only not in name: continue
        t0 = time.time(); r = OW.run11(d) if d['world'] == 'кристалл 1+1' else OW.run31(d); r['name'] = name
        r['objects'] = [dict(kind=('анти-' if it.get('anti') else '') + it['name']) for it in d['items']] + [dict(kind=c['name']) for c in d['conditions']]; new.append(r)
        print('%s — %.0f с' % (name, time.time() - t0), flush=True)
    json.dump(new + old, open(fn, 'w', encoding='utf-8'), ensure_ascii=False)

if __name__ == '__main__':
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else None)
