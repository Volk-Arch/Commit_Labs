"""МИР ДЛЯ СЧЁТА: мир из порядка, в который кладут частицы (кристалл 1+1 или срез 3+1 — lab/orderworlds; решётки счёта больше нет, §523). Описание опыта со страницы (что положить, условия, приборы, сколько считать) → сцена движка → кадры и приборы.
Всё, что движок раньше спрашивал (взаимодействие электронов, отдача ядер, спины), здесь включается само — по тому, что положено в мир.
Рождение пар (crystal_pairs, §515 вершиной без моря) — в experiments/pairs.py (единый построитель среза; прежняя копия здесь удалена как дубль)."""
from goldlab.lab import orderworlds as OW
DURATIONS = {'короткое': 160.0, 'среднее': 480.0, 'длинное': 1200.0}       # три длительности счёта (страница подписывает их по миру)
KAP = 0.25; A0 = 1 / KAP; T_AU = 1 / KAP ** 2

def estimate(d):
    """оценка времени расчёта (с) и памяти (МБ)."""
    if d.get('world') == 'срез 3+1 из порядка':
        its = d.get('items', []); cs = {c['name'] for c in d.get('conditions', [])}
        if 'рождение пар 3+1 вершиной (PV-3 GPU)' in cs: return dict(N=0, box=0.0, run_s=10.0, build_s=0.0, missing=[], mem=500.0)
        if 'слабое V−A (W/Z обмен, киральный марш)' in cs: return dict(N=0, box=0.0, run_s=15.0, build_s=0.0, missing=[], mem=600.0)
        if len(its) == 3: return dict(N=0, box=0.0, run_s=18.0, build_s=0.0, missing=[], mem=450.0)
        mv = len(its) >= 2 and any(any(float(v) != 0 for v in (it.get('vel') or [0])) for it in its)
        return dict(N=0, box=0.0, run_s=14.0 if mv else 5.0, build_s=0.0, missing=[], mem=450.0)
    grav = any('тяготение' in c['name'] for c in d.get('conditions', []))
    return dict(N=200, box=200.0, run_s=(30.0 if len(d.get('items', [])) < 2 else 60.0) * (5 if grav else 1), build_s=0.0, missing=[], mem=60.0)

def describe(d):
    """что будет посчитано — простыми словами (мир из порядка: кристалл 1+1 или срез 3+1)."""
    return OW.describe31(d) if d.get('world') == 'срез 3+1 из порядка' else OW.describe11(d)

def run(d, progress=None):
    return OW.run31(d, progress) if d.get('world') == 'срез 3+1 из порядка' else OW.run11(d, progress)
