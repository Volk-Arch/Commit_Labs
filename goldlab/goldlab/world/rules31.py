"""СОВМЕСТИМЫЙ ФАСАД ЕДИНОГО ОБМЕННОГО ДВИЖКА 3+1.

Реализация разнесена по чистым модулям (без циклов импортов):
- `world/compute.py`        — единый переключатель CPU/GPU (`resolve_backend`, `march_backend`, `GOLDLAB_BACKEND`);
- `world/order.py`          — чистое отношение порядка и связи покрытия (`links`, `_links`);
- `world/engine/kernels.py` — numba/GPU вычислительные ядра и матрицы Паули (`SX`/`SY`/`SZ`);
- `world/engine/single.py`  — одночастичный марш (`single`, `spinor_free`, `level`, `spin_of`, `has_color`);
- `world/engine/many.py`    — многочастичные марши (`pair`, `pair_mf`, `pair_spin`, `helium*`, `h2`, `lithium*`);
- `world/engine/gauge.py`   — калибровочные сектора (`ym_field`, `static_potential`, `*_color`, `pair_weak`, `gluon_vtx`);
- `world/engine/world.py`   — `ExchangeWorld`, `Run`, `launch`;
- `world/orderobs.py`       — геометрия причинного порядка (реэкспорт для совместимости)."""

from goldlab.world.compute import resolve_backend, march_backend, _resolve_backend, _march_backend
from goldlab.world.order import links, _links
from goldlab.world.engine import (
    ExchangeWorld, Run, launch, spin_of, has_color, gluon_vtx,
    SX, SY, SZ, _acc, _sweep, _count_sweep, _prop_apply, _grow_row, _wtab_xp, _grow_row_xp, _prop_apply_xp,
)
from goldlab.world.orderobs import (
    retina_world, nucleus, kick, axis_chain, radar, order_channels, modes_any,
    dt_stencil, nv_of, observer_chain, chain_clock, radar_dist, anchor_frame, gps, procrustes_check, radar_channels,
)
