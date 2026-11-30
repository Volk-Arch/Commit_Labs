"""ПАКЕТ ЕДИНОГО ДВИЖКА 3+1 (`world.engine`):
- `kernels.py` — numba/GPU вычислительные ядра пропагатора;
- `single.py`  — одночастичный марш, спин Паули, свободный спинорный пакет, канон уровня;
- `many.py`    — 2- и 3-частичные марши (`pair`, `pair_mf`, `pair_spin`, `helium*`, `h2`, `lithium*`);
- `gauge.py`   — калибровочные сектора (цвет/YM/море/струна, массивный W/Z обмен);
- `world.py`   — `ExchangeWorld`, `Run`, `launch`.
Совместимый фасад `world/rules31.py` реэкспортирует публичное API для существующих опытов."""
from goldlab.world.compute import resolve_backend, march_backend, _resolve_backend, _march_backend
from goldlab.world.order import links, _links
from goldlab.world.engine.kernels import (
    SX, SY, SZ, _acc, _sweep, _count_sweep, _prop_apply, _grow_row, _wtab_xp, _grow_row_xp, _prop_apply_xp,
)
from goldlab.world.engine.single import spin_of, has_color
from goldlab.world.engine.gauge import gluon_vtx
from goldlab.world.engine.world import Run, launch, ExchangeWorld

__all__ = [
    'ExchangeWorld', 'Run', 'launch', 'spin_of', 'has_color', 'gluon_vtx',
    'links', '_links', 'resolve_backend', 'march_backend', '_resolve_backend', '_march_backend',
    'SX', 'SY', 'SZ', '_acc', '_sweep', '_count_sweep', '_prop_apply', '_grow_row',
    '_wtab_xp', '_grow_row_xp', '_prop_apply_xp',
]
