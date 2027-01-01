# Карта кода проекта `Commit_Labs` (AST-иерархия и граф зависимостей)

> Сгенерировано автоматически скриптом `goldlab/goldlab/scripts/gen_code_map.py` через Python `ast`.

- **Активных Python-модулей (`goldlab/goldlab/` без `archive/`):** `277` (33,246 строк)
- **Файлов веб-интерфейса (`lab/ui/`):** `6`
- **Архивных файлов (`goldlab/goldlab/archive/`):** `789` (исключены из детальной карты)

## 0. Архитектура слоёв (кто от кого зависит)

```text
world (10D кристалл, решётка, окно, GPU/CPU compute)
  ▲
  ├── physics (пропагатор, дирак, неабелевы поля, массы, инфляция)
  ├── instruments (спектры, SO(10), поля, измерения)
  ├── quantum (10D ромб-DAG, Knill/Exchange, арбитр, QEC, GPU statevec, WaveMesh, SIQS)
  └── experiments (реестр REG проверок) ◄── lab (HTTP-сервер, API, UI studio.html + qc.js)
  ▲
  └── scripts (самостоятельные опыты, верификаторы и бенчмарки)
```

| Слой-источник → Слой-цель | Число импортов |
|---|---:|
| `scripts` → `world` | 214 |
| `scripts` → `instruments` | 150 |
| `scripts` → `physics` | 73 |
| `instruments` → `world` | 39 |
| `lab` → `world` | 36 |
| `experiments` → `world` | 22 |
| `world` → `instruments` | 19 |
| `lab` → `instruments` | 17 |
| `experiments` → `instruments` | 15 |
| `scripts` → `lab` | 11 |
| `instruments` → `physics` | 9 |
| `experiments` → `lab` | 6 |
| `experiments` → `physics` | 5 |
| `physics` → `instruments` | 5 |
| `physics` → `world` | 5 |
| `lab` → `physics` | 4 |
| `quantum` → `world` | 4 |
| `scripts` → `quantum` | 4 |
| `experiments` → `scripts` | 3 |
| `world` → `physics` | 3 |
| `lab` → `scripts` | 2 |
| `lab` → `quantum` | 2 |
| `lab` → `.` | 2 |
| `lab` → `experiments` | 2 |
| `quantum` → `instruments` | 2 |
| `.` → `lab` | 1 |

## Топ-15 ключевых узлов (максимум обратных зависимостей `used_by`)

| Модуль | Строк | Используется в | Зависит от | Назначение |
|---|---:|---:|---:|---|
| `goldlab.world` | 4 | **85** | 0 | МИР — одно правило: событие есть ⟺ тень в шаре; i раньше j ⟺ j − i в конусе (core). Порядок и связи (order), области обзора (regions), |
| `goldlab.instruments` | 2 | **61** | 0 | ПРИБОРЫ — только чтение мира: срез и счёт (slice), поле как счёт событий (field), спектры (spectra, hinv). |
| `goldlab.world.core` | 65 | **51** | 0 | ЯДРО. Весь мир — одна формула и одно отношение; всё остальное в goldlab либо выведено отсюда (world/), либо читает отсюда (instruments/… |
| `goldlab.world.regions` | 107 | **40** | 1 | ОБЛАСТИ ОБЗОРА: где смотрим на мир (ромб 1+1, куб 3+1 и т. п.). Сам мир — world.core.crystal; здесь только окно обзора. |
| `goldlab.world.rules31` | 23 | **33** | 4 | СОВМЕСТИМЫЙ ФАСАД ЕДИНОГО ОБМЕННОГО ДВИЖКА 3+1. |
| `goldlab.physics` | 2 | **32** | 0 | ГОТОВАЯ ФИЗИКА ДЛЯ СВЕРКИ — эталоны непрерывной теории (reference), бег связей Стандартной модели для перевода масс к опыту (sm_running… |
| `goldlab.instruments.masses` | 110 | **28** | 6 | МАССЫ С КРИСТАЛЛА — одна цепочка от правила мира до масс частиц (вместо сценариев fam3_31, masses11_31, rules_31, unit_species_31, pair… |
| `goldlab.instruments.resolvent` | 603 | **26** | 8 | РЕЗОЛЬВЕНТА ИЗ ПОРЯДКА — ТОЧНЫЙ СТАЦИОНАРНЫЙ ЧИТАТЕЛЬ (прибор, не динамика). |
| `goldlab.world.slice` | 74 | **25** | 5 | СРЕЗ — «сейчас» мира 3+1, целиком из порядка (журнал track31-doc §6; перенесено из instruments/slice.py, §514): часть мира, а не прибор… |
| `goldlab.physics.sm_running` | 349 | **22** | 0 | БЕГ СТАНДАРТНОЙ МОДЕЛИ И ПАТИ — САЛАМА — готовая физика одним модулем (вместо копий в k5b_31, b2_31, b7_31, running_31, higgs_lambda0_3… |
| `goldlab.world.order` | 228 | **21** | 0 | ПОРЯДОК И СВЯЗИ — только из ядра. i ≺ j, если j − i во внутреннем световом конусе; связь i ⋖ j — пара, между которой нет событий. |
| `goldlab.instruments.unit` | 65 | **19** | 8 | ЕДИНИЦА — шаг кристалла в планковских длинах, зерно масс и сдвиг лептонов; без вакуума (журнал track31-doc §90, §400, §468, §544, §550,… |
| `goldlab.instruments.thin_families` | 123 | **17** | 3 | ТОНКИЙ МИР И СЕМЕЙСТВА (читает мир; бывший сценарий fam3_31, §337). Тонкие метки — правило окна на шести тонких осях (самодуальный куб … |
| `goldlab.lab` | 4 | **14** | 0 | ЛАБОРАТОРИЯ — конструктор мира (возвращён из архива, журнал track31-doc §514): числа мира (numbers), частицы из битов (particles), |
| `goldlab.world.mir` | 82 | **14** | 4 | СРЕЗ 1+1 ОДНИМ ФАЙЛОМ — сборка из ядра, своих правил здесь нет (журнал track31-doc §463, поправка §466). |

## 1. Ядро кристалла и решётки (`goldlab/world/`) — `29` файлов

### `goldlab.world` (`goldlab/goldlab/world/__init__.py`, 4 строк)
- **Назначение:** МИР — одно правило: событие есть ⟺ тень в шаре; i раньше j ⟺ j − i в конусе (core). Порядок и связи (order), области обзора (regions),
- **Зависит от (`imports`, 0):** *(только stdlib/numpy/scipy/cupy/numba)*
- **От него зависят (`used_by`, 85):** `goldlab.experiments.registry`, `goldlab.experiments.scenes`, `goldlab.instruments.bent`, `goldlab.instruments.masses`, `goldlab.instruments.resolvent`, `goldlab.instruments.slice11`, `goldlab.instruments.unit`, `goldlab.lab.grow`, `goldlab.lab.orderworlds`, `goldlab.lab.play` … *(и ещё 75)*

### `goldlab.world.bent` (`goldlab/goldlab/world/bent.py`, 233 строк)
- **Назначение:** ИЗОГНУТЫЙ СРЕЗ 3+1 — Шварцшильд-стенд (legacy-мишень архива G28, §896).
- **Классы:** `Optic`(AC, time), `Cut`(A, Ap, Bp, B, surf, guess…)
- **Функции (7):** `gl`, `cut_order`, `embed`, `events_on_cut`, `world_on_cut`, `diamond_size`, `order_diamond`
- **Зависит от (`imports`, 3):** `goldlab.world.core`, `goldlab.world.frw`, `goldlab.world.order`
- **От него зависят (`used_by`, 5):** `goldlab.experiments.registry`, `goldlab.instruments.bent`, `goldlab.world.law`, `goldlab.world.store`, `goldlab.world.unified`

### `goldlab.world.compute` (`goldlab/goldlab/world/compute.py`, 128 строк)
- **Назначение:** ЕДИНЫЙ ПЕРЕКЛЮЧАТЕЛЬ ВЫЧИСЛЕНИЙ CPU / GPU + FP32 (§839/§848).
- **Функции (5):** `resolve_backend`, `march_backend`, `set_backend`, `device_info`, `estimate_world`
- **Зависит от (`imports`, 0):** *(только stdlib/numpy/scipy/cupy/numba)*
- **От него зависят (`used_by`, 13):** `goldlab.instruments.emission`, `goldlab.instruments.resolvent`, `goldlab.lab.server`, `goldlab.physics.ymcrystal`, `goldlab.quantum.algorithms`, `goldlab.quantum.gpu_statevec`, `goldlab.scripts.hom_crystal31`, `goldlab.world.engine`, `goldlab.world.engine.fast`, `goldlab.world.engine.gauge` … *(и ещё 3)*

### `goldlab.world.core` (`goldlab/goldlab/world/core.py`, 65 строк)
- **Назначение:** ЯДРО. Весь мир — одна формула и одно отношение; всё остальное в goldlab либо выведено отсюда (world/), либо читает отсюда (instruments/…
- **Функции (5):** `numbers`, `crystal`, `precedes`, `layers`, `r_for_density`
- **Зависит от (`imports`, 0):** *(только stdlib/numpy/scipy/cupy/numba)*
- **От него зависят (`used_by`, 51):** `goldlab.experiments.pairs`, `goldlab.experiments.registry`, `goldlab.instruments.bent`, `goldlab.instruments.closed`, `goldlab.instruments.event_worlds`, `goldlab.instruments.jitter`, `goldlab.instruments.lightfront`, `goldlab.instruments.thin_families`, `goldlab.instruments.unit`, `goldlab.lab.blackhole` … *(и ещё 41)*

### `goldlab.world.engine` (`goldlab/goldlab/world/engine/__init__.py`, 26 строк)
- **Назначение:** ПАКЕТ ЕДИНОГО ДВИЖКА 3+1 (`world.engine`):
- **Зависит от (`imports`, 6):** `goldlab.world.compute`, `goldlab.world.engine.gauge`, `goldlab.world.engine.kernels`, `goldlab.world.engine.single`, `goldlab.world.engine.world`, `goldlab.world.order`
- **От него зависят (`used_by`, 7):** `goldlab.experiments.registry`, `goldlab.scripts.a4_bridge31`, `goldlab.scripts.observer_crystal31`, `goldlab.scripts.pairdisp31`, `goldlab.scripts.scatshow_crystal31`, `goldlab.scripts.twoslit_crystal31`, `goldlab.world.rules31`

### `goldlab.world.engine.fast` (`goldlab/goldlab/world/engine/fast.py`, 491 строк)
- **Назначение:** БЫСТРЫЕ БЕЗ-ТЕРАБАЙТНЫЕ МЕХАНИЗМЫ МАРША ДВИЖКА 3+1 (§901):
- **Классы:** `FastMixin`(pair_sparse, three_body_tucker, baryon_tucker, packet_march_fast)
- **Функции (2):** `color_pair_factor`, `tucker_observables`
- **Зависит от (`imports`, 4):** `goldlab.instruments`, `goldlab.instruments.hinv`, `goldlab.world.compute`, `goldlab.world.engine.gauge`
- **От него зависят (`used_by`, 5):** `goldlab.lab.orderworlds`, `goldlab.lab.play`, `goldlab.world.engine.gauge`, `goldlab.world.engine.many`, `goldlab.world.engine.world`

### `goldlab.world.engine.gauge` (`goldlab/goldlab/world/engine/gauge.py`, 240 строк)
- **Назначение:** КАЛИБРОВОЧНЫЕ СЕКТОРА ДВИЖКА 3+1: цвет (SU(3)/YM/море/струна/кварки) и слабое (массивный W/Z обмен).
- **Классы:** `GaugeMixin`(ym_field, static_potential, single_color, pair_color, pair_weak, pair_weak_chiral…)
- **Функции (1):** `gluon_vtx`
- **Зависит от (`imports`, 9):** `goldlab.instruments.so10`, `goldlab.physics`, `goldlab.physics.nonab`, `goldlab.physics.ymcrystal`, `goldlab.world`, `goldlab.world.compute`, `goldlab.world.engine.fast`, `goldlab.world.engine.single`, `goldlab.world.particle`
- **От него зависят (`used_by`, 5):** `goldlab.lab.orderworlds`, `goldlab.lab.play`, `goldlab.world.engine`, `goldlab.world.engine.fast`, `goldlab.world.engine.world`

### `goldlab.world.engine.kernels` (`goldlab/goldlab/world/engine/kernels.py`, 123 строк)
- **Назначение:** ВЫЧИСЛИТЕЛЬНЫЕ ЯДРА ДВИЖКА 3+1: numba-проходы и векторные/GPU примитивы марша.
- **Зависит от (`imports`, 0):** *(только stdlib/numpy/scipy/cupy/numba)*
- **От него зависят (`used_by`, 4):** `goldlab.world.engine`, `goldlab.world.engine.many`, `goldlab.world.engine.single`, `goldlab.world.engine.world`

### `goldlab.world.engine.many` (`goldlab/goldlab/world/engine/many.py`, 451 строк)
- **Назначение:** МНОГОЧАСТИЧНЫЕ МАРШИ ДВИЖКА 3+1: пара (dense / matrix-free / spin), гелий (scalar / spin), H₂, литий (scalar / spin).
- **Классы:** `ManyMixin`(pair, pair_mf, pair_by_sort, pair_spin, helium, h2…)
- **Зависит от (`imports`, 8):** `goldlab.instruments`, `goldlab.instruments.hinv`, `goldlab.world`, `goldlab.world.compute`, `goldlab.world.engine.fast`, `goldlab.world.engine.kernels`, `goldlab.world.engine.single`, `goldlab.world.particle`
- **От него зависят (`used_by`, 1):** `goldlab.world.engine.world`

### `goldlab.world.engine.single` (`goldlab/goldlab/world/engine/single.py`, 281 строк)
- **Назначение:** ОДНОЧАСТИЧНАЯ ДИНАМИКА НА ДВИЖКЕ 3+1: скалярный и спинорный марши, свободный пакет, канон уровня.
- **Классы:** `SingleMixin`(spinor_free, spinor_moments, level, single, single_by_sort, packet_march)
- **Функции (2):** `spin_of`, `has_color`
- **Зависит от (`imports`, 6):** `goldlab.instruments`, `goldlab.instruments.hinv`, `goldlab.world`, `goldlab.world.compute`, `goldlab.world.engine.kernels`, `goldlab.world.particle`
- **От него зависят (`used_by`, 4):** `goldlab.world.engine`, `goldlab.world.engine.gauge`, `goldlab.world.engine.many`, `goldlab.world.engine.world`

### `goldlab.world.engine.world` (`goldlab/goldlab/world/engine/world.py`, 230 строк)
- **Назначение:** ЕДИНЫЙ ОБМЕННЫЙ ДВИЖОК 3+1 (`ExchangeWorld`) И ЮЗКЕЙС ЗАПУСКА (`Run`/`launch`).
- **Классы:** `Run`, `ExchangeWorld`(Gm, count_field_pv, source_u_from_order, moving_field, capture_emit, chan…)
- **Функции (1):** `launch`
- **Зависит от (`imports`, 12):** `goldlab.instruments`, `goldlab.instruments.emission`, `goldlab.instruments.field`, `goldlab.instruments.hinv`, `goldlab.world`, `goldlab.world.engine.fast`, `goldlab.world.engine.gauge`, `goldlab.world.engine.kernels`, `goldlab.world.engine.many`, `goldlab.world.engine.single`, `goldlab.world.order`, `goldlab.world.regions`
- **От него зависят (`used_by`, 1):** `goldlab.world.engine`

### `goldlab.world.frw` (`goldlab/goldlab/world/frw.py`, 138 строк)
- **Назначение:** КОНФОРМНО-ПЛОСКАЯ КОСМОЛОГИЯ (Фридман FRW) И ОБЩАЯ ПРОЕКЦИЯ НА ВЛОЖЕННЫЙ СРЕЗ (§528, §535).
- **Классы:** `CutFRW`(surf, tangents, ainv, guess, amb_box, shadow_box)
- **Функции (5):** `project`, `lattice_iso`, `points`, `frw_world`, `frw_world11`
- **Зависит от (`imports`, 1):** `goldlab.world.core`
- **От него зависят (`used_by`, 2):** `goldlab.experiments.registry`, `goldlab.world.bent`

### `goldlab.world.iterate` (`goldlab/goldlab/world/iterate.py`, 62 строк)
- **Назначение:** ИТЕРАТОР И ОКНО — выведено из правила мира без входа (журнал track31-doc §408–413).
- **Функции (9):** `r_window`, `thin_enumerate`, `thin_labels`, `depth_backward`, `depth`, `generations`, `stretch`, `step_weight`, `n_generations`
- **Зависит от (`imports`, 1):** `goldlab.world.core`
- **От него зависят (`used_by`, 6):** `goldlab.instruments.thin_families`, `goldlab.instruments.unit`, `goldlab.scripts.chainrate_31`, `goldlab.scripts.masses_31`, `goldlab.world.mir`, `goldlab.world.store`

### `goldlab.world.lab` (`goldlab/goldlab/world/lab.py`, 97 строк)
- **Назначение:** ЛАБОРАТОРИЯ 1+1 (`Lab11`): мир11 из файла (world/store.py) + вставленные частицы (world/particle.py) → движение,
- **Классы:** `Lab11`(H0, bands, theta_for_gap, insert, packet, pair…)
- **Функции (2):** `spectrum`, `peaks`
- **Зависит от (`imports`, 6):** `goldlab.world`, `goldlab.world.law`, `goldlab.world.mir`, `goldlab.world.particle`, `goldlab.world.store`, `goldlab.world.threads`
- **От него зависят (`used_by`, 4):** `goldlab.experiments.registry`, `goldlab.experiments.scenes`, `goldlab.lab.orderworlds`, `goldlab.scripts.unified11`

### `goldlab.world.law` (`goldlab/goldlab/world/law.py`, 91 строк)
- **Назначение:** ВЗАИМОДЕЙСТВИЕ — один закон: поле = счёт событий источника в его прошлом конусе (журнал track31-doc §4, §6, §463, §514).
- **Функции (10):** `coulomb11`, `colour11`, `rate11`, `pair_rates11`, `count_field31`, `static31`, `body_count`, `slice_shape`, `pair_vertex`, `emission_vertex`
- **Зависит от (`imports`, 2):** `goldlab.world.bent`, `goldlab.world.slice`
- **От него зависят (`used_by`, 8):** `goldlab.experiments.registry`, `goldlab.experiments.scenes`, `goldlab.instruments.bent`, `goldlab.lab.orderworlds`, `goldlab.scripts.unified31`, `goldlab.world.lab`, `goldlab.world.store`, `goldlab.world.unified`

### `goldlab.world.mir` (`goldlab/goldlab/world/mir.py`, 82 строк)
- **Назначение:** СРЕЗ 1+1 ОДНИМ ФАЙЛОМ — сборка из ядра, своих правил здесь нет (журнал track31-doc §463, поправка §466).
- **Классы:** `Ring`(k, mul, dense, step)
- **Функции (11):** `chain`, `depth`, `operator`, `bands`, `evolve`, `pair_step`, `coulomb`, `chain_ring`, `cheb`, `c_exp`, `c_win`
- **Зависит от (`imports`, 4):** `goldlab.world`, `goldlab.world.core`, `goldlab.world.iterate`, `goldlab.world.threads`
- **От него зависят (`used_by`, 14):** `goldlab.experiments.registry`, `goldlab.instruments.resolvent`, `goldlab.lab.grow`, `goldlab.lab.orderworlds`, `goldlab.scripts.equiv11_31`, `goldlab.scripts.mir_31`, `goldlab.scripts.pairs11_order`, `goldlab.scripts.pairs31_schw`, `goldlab.scripts.unified11`, `goldlab.scripts.unified31` … *(и ещё 4)*

### `goldlab.world.mir31` (`goldlab/goldlab/world/mir31.py`, 73 строк)
- **Назначение:** РЕШЁТКА СЧЁТА 3+1 ИЗ ЯДРА — один движок для рождения пар (§491, `pairs31_schw`) и рассеяния (§492, `scatter31_order`).
- **Классы:** `Lattice`(mul, step, window, G, Hk, free…)
- **Функции (2):** `ring`, `switch`
- **Зависит от (`imports`, 4):** `goldlab.world`, `goldlab.world.core`, `goldlab.world.mir`, `goldlab.world.threads`
- **От него зависят (`used_by`, 4):** `goldlab.scripts.dirachelicity31`, `goldlab.scripts.gwzonefast_31`, `goldlab.scripts.pairs31_schw`, `goldlab.scripts.scatter31_order`

### `goldlab.world.order` (`goldlab/goldlab/world/order.py`, 228 строк)
- **Назначение:** ПОРЯДОК И СВЯЗИ — только из ядра. i ≺ j, если j − i во внутреннем световом конусе; связь i ⋖ j — пара, между которой нет событий.
- **Классы:** `Ordered`(ok, sub)
- **Функции (10):** `rel_bits`, `rel_rows`, `rel_two`, `causal`, `world_counts`, `links_dense`, `links`, `staircase11`, `mm_dim_from_fraction`, `mm_dimension`
- **Зависит от (`imports`, 0):** *(только stdlib/numpy/scipy/cupy/numba)*
- **От него зависят (`used_by`, 21):** `goldlab.experiments.registry`, `goldlab.instruments.closed`, `goldlab.instruments.emission`, `goldlab.instruments.field`, `goldlab.instruments.resolvent`, `goldlab.instruments.slice11`, `goldlab.physics.ymcrystal`, `goldlab.scripts.masses_31`, `goldlab.scripts.packet31`, `goldlab.scripts.propagator31` … *(и ещё 11)*

### `goldlab.world.orderobs` (`goldlab/goldlab/world/orderobs.py`, 185 строк)
- **Назначение:** —
- **Функции (17):** `retina_world`, `nucleus`, `kick`, `axis_chain`, `radar`, `order_channels`, `modes_any`, `dt_stencil`, `nv_of`, `observer_chain`, `chain_clock`, `radar_dist`, `cos_theta_order`, `anchor_frame` …
- **Зависит от (`imports`, 4):** `goldlab.instruments`, `goldlab.instruments.hinv`, `goldlab.world`, `goldlab.world.regions`
- **От него зависят (`used_by`, 2):** `goldlab.scripts.spinorder31`, `goldlab.world.rules31`

### `goldlab.world.particle` (`goldlab/goldlab/world/particle.py`, 71 строк)
- **Назначение:** ЧАСТИЦА ИЗ БИТОВ — единственное, что в мир кладётся руками (журнал track31-doc §60, §64а, §513–§514).
- **Классы:** `Particle`(charge, colour, mass, spin, r_parity, boson)
- **Функции (5):** `from_bits`, `generation`, `set_masses`, `crystal_mass`, `grid_masses`
- **Зависит от (`imports`, 0):** *(только stdlib/numpy/scipy/cupy/numba)*
- **От него зависят (`used_by`, 14):** `goldlab.experiments.registry`, `goldlab.experiments.scenes`, `goldlab.instruments.bent`, `goldlab.instruments.masses`, `goldlab.instruments.unit`, `goldlab.lab.orderworlds`, `goldlab.lab.play`, `goldlab.lab.server`, `goldlab.scripts.cosmo_dark31`, `goldlab.scripts.unified11` … *(и ещё 4)*

### `goldlab.world.propagator` (`goldlab/goldlab/world/propagator.py`, 117 строк)
- **Назначение:** ПРОПАГАТОР НА ЧИСТОМ ПОРЯДКЕ — частица как вес на каждую сравнимую пару (журнал track31-doc §3–§4; канон «частица», «алгебра порядка»).…
- **Функции (16):** `mm_dim`, `A_d`, `pairs`, `tau_hat`, `weight`, `chain_sum`, `corner_phase_general`, `corner_respond_general`, `interval_tau`, `sj_wightman`, `both_tau`, `feynman_count`, `closed_loop`, `dirac_kernel` …
- **Зависит от (`imports`, 1):** `goldlab.world.order`
- **От него зависят (`used_by`, 10):** `goldlab.experiments.registry`, `goldlab.instruments.dispersion`, `goldlab.instruments.vacuum11`, `goldlab.scripts.packet31`, `goldlab.scripts.pair_nopair11`, `goldlab.scripts.propagator31`, `goldlab.scripts.seadet31`, `goldlab.scripts.sealoop31`, `goldlab.scripts.spinstat31`, `goldlab.scripts.vacuum31`

### `goldlab.world.regions` (`goldlab/goldlab/world/regions.py`, 107 строк)
- **Назначение:** ОБЛАСТИ ОБЗОРА: где смотрим на мир (ромб 1+1, куб 3+1 и т. п.). Сам мир — world.core.crystal; здесь только окно обзора.
- **Классы:** `World`(t, x, summary)
- **Функции (12):** `gold11`, `poisson11`, `r_for_density31`, `points_in_box31`, `gold31`, `poisson31`, `world10`, `make`, `unit_crystal`, `shifted`, `world_expanding`, `make_world`
- **Зависит от (`imports`, 1):** `goldlab.world.core`
- **От него зависят (`used_by`, 40):** `goldlab.experiments.registry`, `goldlab.instruments.resolvent`, `goldlab.instruments.slice11`, `goldlab.lab.play`, `goldlab.lab.server`, `goldlab.physics.gap11`, `goldlab.scripts.a4_bridge31`, `goldlab.scripts.baryon11`, `goldlab.scripts.color31`, `goldlab.scripts.colorengine31` … *(и ещё 30)*

### `goldlab.world.rules31` (`goldlab/goldlab/world/rules31.py`, 23 строк)
- **Назначение:** СОВМЕСТИМЫЙ ФАСАД ЕДИНОГО ОБМЕННОГО ДВИЖКА 3+1.
- **Зависит от (`imports`, 4):** `goldlab.world.compute`, `goldlab.world.engine`, `goldlab.world.order`, `goldlab.world.orderobs`
- **От него зависят (`used_by`, 33):** `goldlab.lab.orderworlds`, `goldlab.scripts.atomorder31`, `goldlab.scripts.baryon_tucker31`, `goldlab.scripts.capture31`, `goldlab.scripts.cleanatom31`, `goldlab.scripts.colorengine31`, `goldlab.scripts.frame_symmetry31`, `goldlab.scripts.heengine31`, `goldlab.scripts.kinrho31`, `goldlab.scripts.liengine31` … *(и ещё 23)*

### `goldlab.world.sign` (`goldlab/goldlab/world/sign.py`, 63 строк)
- **Назначение:** ЗНАК СОБЫТИЯ ДЛЯ Λ — детерминированная кошка по тени, явно названный вход.
- **Функции (3):** `signs`, `signs4d`, `action_sum`
- **Зависит от (`imports`, 0):** *(только stdlib/numpy/scipy/cupy/numba)*
- **От него зависят (`used_by`, 3):** `goldlab.instruments.jitter`, `goldlab.lab.cosmo`, `goldlab.lab.selftest`

### `goldlab.world.slice` (`goldlab/goldlab/world/slice.py`, 74 строк)
- **Назначение:** СРЕЗ — «сейчас» мира 3+1, целиком из порядка (журнал track31-doc §6; перенесено из instruments/slice.py, §514): часть мира, а не прибор…
- **Функции (6):** `symbol`, `symbol_emp`, `k_of_lambda`, `longest_chain`, `slice_cache`, `slice_build`
- **Зависит от (`imports`, 5):** `goldlab.instruments`, `goldlab.instruments.resolvent`, `goldlab.world`, `goldlab.world.order`, `goldlab.world.regions`
- **От него зависят (`used_by`, 25):** `goldlab.experiments.registry`, `goldlab.instruments.slice`, `goldlab.lab.grow`, `goldlab.lab.orderworlds`, `goldlab.lab.play`, `goldlab.scripts.atom3d_crystal31`, `goldlab.scripts.baryoncontact31`, `goldlab.scripts.baryonengine31`, `goldlab.scripts.baryonmag31`, `goldlab.scripts.baryonspin31` … *(и ещё 15)*

### `goldlab.world.store` (`goldlab/goldlab/world/store.py`, 74 строк)
- **Назначение:** МИР ОДНИМ ФАЙЛОМ (журнал track31-doc §514). Мир один — кристалл ядра (world/core.py) с центром окна в нуле; он считается один раз и леж…
- **Функции (7):** `depth`, `build11`, `build31`, `bent_name`, `build_bent31`, `load`, `chain`
- **Зависит от (`imports`, 7):** `goldlab.world`, `goldlab.world.bent`, `goldlab.world.core`, `goldlab.world.iterate`, `goldlab.world.law`, `goldlab.world.mir`, `goldlab.world.slice`
- **От него зависят (`used_by`, 8):** `goldlab.experiments.registry`, `goldlab.lab.grow`, `goldlab.lab.orderworlds`, `goldlab.lab.play`, `goldlab.scripts.a4_rg_bridge31`, `goldlab.scripts.clock_gr31`, `goldlab.scripts.gwworld_31`, `goldlab.world.lab`

### `goldlab.world.stream` (`goldlab/goldlab/world/stream.py`, 87 строк)
- **Назначение:** МИР ПОТОКОМ — мир не хранится. Кристалл — формула (world.core.crystal): любой кусок строится по запросу; порядок плоского мира — конус …
- **Функции (6):** `diamond`, `prec`, `count_between`, `count_many`, `tau_hat`, `longest`
- **Зависит от (`imports`, 2):** `goldlab.world.core`, `goldlab.world.order`
- **От него зависят (`used_by`, 8):** `goldlab.experiments.registry`, `goldlab.instruments.bent`, `goldlab.instruments.emission`, `goldlab.lab.selftest`, `goldlab.scripts.chainrate_31`, `goldlab.scripts.gwzonefast_31`, `goldlab.scripts.halo_11`, `goldlab.scripts.slicings31`

### `goldlab.world.threads` (`goldlab/goldlab/world/threads.py`, 43 строк)
- **Назначение:** ВЫВЕДЕНО ИЗ МИРА без входа: нити (точки с равными прочими координатами), спинор тени (Γ-матрицы тонких осей),
- **Функции (4):** `gammas`, `threads`, `order_op`, `sea`
- **Зависит от (`imports`, 0):** *(только stdlib/numpy/scipy/cupy/numba)*
- **От него зависят (`used_by`, 13):** `goldlab.experiments.pairs`, `goldlab.experiments.registry`, `goldlab.instruments.event_worlds`, `goldlab.instruments.periodic`, `goldlab.instruments.spinor10`, `goldlab.instruments.thin_families`, `goldlab.scripts.dirachelicity31`, `goldlab.scripts.orbit_31`, `goldlab.scripts.pairs31_schw`, `goldlab.scripts.scatter31_order` … *(и ещё 3)*

### `goldlab.world.unified` (`goldlab/goldlab/world/unified.py`, 221 строк)
- **Назначение:** ЕДИНЫЙ ОПЕРАТОР МИРА F (план IV; журнал §629). Ядро строит И эволюционирует: Z_{n+1} = F(Z_n), Z = (срез, вещество ψ).
- **Классы:** `UnifiedF`(solve_slice, levels, field, stationary, step), `CleanF`(levels, phi, solve_bent)
- **Функции (5):** `mass_enclosed`, `phi_count`, `slice_from_density`, `geometry_from_matter`, `matter_source`
- **Зависит от (`imports`, 10):** `goldlab.instruments`, `goldlab.instruments.masses`, `goldlab.instruments.resolvent`, `goldlab.instruments.unit`, `goldlab.world`, `goldlab.world.bent`, `goldlab.world.law`, `goldlab.world.mir`, `goldlab.world.rules31`, `goldlab.world.slice`
- **От него зависят (`used_by`, 2):** `goldlab.lab.grow`, `goldlab.scripts.cleanf31`


## 2. Физика, пропагатор, калибровочные поля (`goldlab/physics/`) — `14` файлов

### `goldlab.physics` (`goldlab/goldlab/physics/__init__.py`, 2 строк)
- **Назначение:** ГОТОВАЯ ФИЗИКА ДЛЯ СВЕРКИ — эталоны непрерывной теории (reference), бег связей Стандартной модели для перевода масс к опыту (sm_running…
- **Зависит от (`imports`, 0):** *(только stdlib/numpy/scipy/cupy/numba)*
- **От него зависят (`used_by`, 32):** `goldlab.experiments.registry`, `goldlab.instruments.resolvent`, `goldlab.instruments.slice11`, `goldlab.instruments.unit`, `goldlab.physics.qcd31`, `goldlab.scripts.a4_bridge31`, `goldlab.scripts.a4_rg_bridge31`, `goldlab.scripts.chiral0`, `goldlab.scripts.color31`, `goldlab.scripts.cosmo_dark31` … *(и ещё 22)*

### `goldlab.physics.baryons` (`goldlab/goldlab/physics/baryons.py`, 156 строк)
- **Назначение:** Малая КВ для uud: два одинаковых u и один d в цветовом синглете.
- **Функции (3):** `baryon`, `proton`, `neutron`
- **Зависит от (`imports`, 2):** `goldlab.instruments`, `goldlab.instruments.masses`
- **От него зависят (`used_by`, 2):** `goldlab.experiments.registry`, `goldlab.lab.grow`

### `goldlab.physics.fci` (`goldlab/goldlab/physics/fci.py`, 66 строк)
- **Назначение:** Малая полная КВ (детерминанты) для N электронов со спином в базисе ортонормированных орбиталей — одна машина для «гелия», «лития», H₂.
- **Функции (3):** `fci`, `eri_from`, `orthonormalize`
- **Зависит от (`imports`, 0):** *(только stdlib/numpy/scipy/cupy/numba)*
- **От него зависят (`used_by`, 1):** `goldlab.instruments.resolvent`

### `goldlab.physics.gap11` (`goldlab/goldlab/physics/gap11.py`, 229 строк)
- **Назначение:** УРАВНЕНИЕ ЩЕЛИ НА СРЕЗЕ 1+1 — одетый вакуум лёгких кварков, отклик (RPA, TDHF), кинетика по порядку (бывшие функции сценария gap_chain;…
- **Функции (24):** `chain`, `h0`, `sign_h`, `vlin`, `gap`, `condensate`, `tdhf`, `freqs`, `rpa`, `vlin_dof`, `gap_h`, `rpa_h`, `slac`, `cells` …
- **Зависит от (`imports`, 3):** `goldlab.world`, `goldlab.world.core`, `goldlab.world.regions`
- **От него зависят (`used_by`, 6):** `goldlab.instruments.slice11`, `goldlab.physics.qcd31`, `goldlab.scripts.chiral0`, `goldlab.scripts.cov_slice`, `goldlab.scripts.gap_chain`, `goldlab.scripts.slice_order`

### `goldlab.physics.gauge11` (`goldlab/goldlab/physics/gauge11.py`, 103 строк)
- **Назначение:** КАЛИБРОВОЧНАЯ 1+1 НА КРИСТАЛЛЕ ПОЛНЫМ СЧЁТОМ — готовая физика (гамильтониан Когута — Сасскинда), посаженная на звенья кристалла: одно м…
- **Классы:** `Chain`(mode, occ, QQ, H, corr)
- **Функции (6):** `fib_lengths`, `basis`, `hamiltonian`, `low`, `fit_sigma`, `gens`
- **Зависит от (`imports`, 0):** *(только stdlib/numpy/scipy/cupy/numba)*
- **От него зависят (`used_by`, 3):** `goldlab.physics.sea_hmc`, `goldlab.scripts.qcd11_31`, `goldlab.scripts.schwed_31`

### `goldlab.physics.lattice_qm` (`goldlab/goldlab/physics/lattice_qm.py`, 273 строк)
- **Назначение:** ИЗВЕСТНАЯ КВАНТОВАЯ МЕХАНИКА НА РЕШЁТКЕ СЧЁТА — атом водорода, Дирак — Паули, два электрона, излучение, рассеяние, эталоны (разделы [ре…
- **Функции (22):** `hydrogen`, `dirac_pauli`, `dirac_2p_split`, `dirac_pauli_B`, `one_electron`, `two_electron`, `atom_setup`, `atom_states`, `fib_dirs`, `decay_2p`, `bethe_log`, `d2_slac`, `lattice_ops`, `levels_groups` …
- **Зависит от (`imports`, 1):** `goldlab.instruments.lattice`
- **От него зависят (`used_by`, 1):** `goldlab.scripts.dirac_full_crystal31`

### `goldlab.physics.nonab` (`goldlab/goldlab/physics/nonab.py`, 147 строк)
- **Назначение:** НЕАБЕЛЕВО ПОЛЕ ИЗ ФОРМЫ СРЕЗА (восстановлено из архива gauge-doc §740; обобщено на p нормалей §744, A6/C3).
- **Функции (12):** `frame_n`, `conn_n`, `curv_n`, `holonomy_n`, `make_h`, `make_h6`, `embed`, `frame`, `conn`, `curvature`, `ricci`, `holonomy`
- **Зависит от (`imports`, 0):** *(только stdlib/numpy/scipy/cupy/numba)*
- **От него зависят (`used_by`, 4):** `goldlab.scripts.color31`, `goldlab.scripts.nonab31`, `goldlab.scripts.ymself31`, `goldlab.world.engine.gauge`

### `goldlab.physics.pdg` (`goldlab/goldlab/physics/pdg.py`, 67 строк)
- **Назначение:** ОПЫТНЫЕ ВХОДЫ — единый справочник PDG: массы, времена жизни, распады и CKM, которые кристалл пока не выводит.
- **Зависит от (`imports`, 1):** `goldlab.physics.sm_running`
- **От него зависят (`used_by`, 2):** `goldlab.lab.play`, `goldlab.scripts.pdecay_31`

### `goldlab.physics.qcd31` (`goldlab/goldlab/physics/qcd31.py`, 65 строк)
- **Назначение:** КХД 3+1 ИЗ КРИСТАЛЛА — ОДИН МОДУЛЬ (§751, как world/mir.py для 1+1): собирает куски в одну сборку для интеграции в движок.
- **Функции (5):** `cornell`, `dynamical_mass`, `E1_static_light`, `string_break`, `schwinger_rate`
- **Зависит от (`imports`, 2):** `goldlab.physics`, `goldlab.physics.gap11`
- **От него зависят (`used_by`, 2):** `goldlab.scripts.qcd31_31`, `goldlab.scripts.sea31_31`

### `goldlab.physics.reference` (`goldlab/goldlab/physics/reference.py`, 147 строк)
- **Назначение:** ЭТАЛОНЫ — непрерывные формулы известной физики, только для сверки (в счёт опыта не входят).
- **Функции (15):** `kg_levels_linear`, `pair_on_string`, `one_on_string`, `salpeter_s`, `salpeter_3d`, `grid_levels`, `grid_xyz`, `eri_grid`, `eri_band`, `salpeter_levels`, `schwinger_beta`, `schwinger_lf`, `thooft`, `dirac_orbitals` …
- **Зависит от (`imports`, 1):** `goldlab.physics.sm_running`
- **От него зависят (`used_by`, 5):** `goldlab.experiments.registry`, `goldlab.experiments.scenes`, `goldlab.scripts.bars_green`, `goldlab.scripts.poisson31`, `goldlab.scripts.salpeter_ref`

### `goldlab.physics.sea_hmc` (`goldlab/goldlab/physics/sea_hmc.py`, 174 строк)
- **Назначение:** ПОЛНАЯ ДИНАМИКА МОРЯ — фермионный детерминант в YM-ансамбле (§755, HMC с псевдофермионами).
- **Функции (11):** `A_op`, `staggered_eta`, `apply_D`, `apply_A`, `fermion_force`, `gauge_force`, `action`, `hmc_trajectory`, `check_force`, `dense_M`, `condensate`
- **Зависит от (`imports`, 2):** `goldlab.physics.gauge11`, `goldlab.physics.ym`
- **От него зависят (`used_by`, 2):** `goldlab.scripts.sea_det31`, `goldlab.scripts.sea_hmc31`

### `goldlab.physics.sm_running` (`goldlab/goldlab/physics/sm_running.py`, 349 строк)
- **Назначение:** БЕГ СТАНДАРТНОЙ МОДЕЛИ И ПАТИ — САЛАМА — готовая физика одним модулем (вместо копий в k5b_31, b2_31, b7_31, running_31, higgs_lambda0_3…
- **Функции (31):** `casimir_su`, `coeffs`, `run`, `lr_coeffs`, `ps_coeffs`, `chain_lr`, `chain_ps`, `meet_lr`, `meet_ps`, `ps_scalars`, `ps_chain`, `ps_runner`, `yukawa_masses`, `inputs_mt` …
- **Зависит от (`imports`, 0):** *(только stdlib/numpy/scipy/cupy/numba)*
- **От него зависят (`used_by`, 22):** `goldlab.experiments.registry`, `goldlab.instruments.bent`, `goldlab.instruments.dark`, `goldlab.instruments.masses`, `goldlab.instruments.unit`, `goldlab.lab.cosmo`, `goldlab.lab.selftest`, `goldlab.physics.pdg`, `goldlab.physics.reference`, `goldlab.scripts.a4_bridge31` … *(и ещё 12)*

### `goldlab.physics.ym` (`goldlab/goldlab/physics/ym.py`, 186 строк)
- **Назначение:** ЯНГ — МИЛЛС SU(3) НА РЕШЁТКЕ СЧЁТА — известная физика, взята готовой (действие Вильсона, тепловая баня Кабиббо — Маринари; перенесено и…
- **Функции (9):** `ym_cold`, `ym_staples`, `ym_heatbath`, `ym_multihit`, `ym_multilevel`, `ym_reunit`, `ym_plaquette`, `ym_wilson`, `ym_smear`
- **Зависит от (`imports`, 0):** *(только stdlib/numpy/scipy/cupy/numba)*
- **От него зависят (`used_by`, 10):** `goldlab.physics.sea_hmc`, `goldlab.physics.ymcrystal`, `goldlab.scripts.sea_det31`, `goldlab.scripts.sea_hmc31`, `goldlab.scripts.ym31`, `goldlab.scripts.ym_fss31`, `goldlab.scripts.ym_massgap31`, `goldlab.scripts.ym_rg_flow31`, `goldlab.scripts.ymgeom31`, `goldlab.scripts.ymtube_crystal31`

### `goldlab.physics.ymcrystal` (`goldlab/goldlab/physics/ymcrystal.py`, 222 строк)
- **Назначение:** YM-САМОДЕЙСТВИЕ НА ГРАФЕ КРИСТАЛЛА — переиспользуемое ядро (§753, из ymgeom31 §746): динамическое калибровочное поле
- **Функции (8):** `crystal_graph`, `heatbath`, `plaquette`, `fermion_M`, `beta_from_geometry`, `sea_metropolis`, `static_potential`, `multihit_links`
- **Зависит от (`imports`, 5):** `goldlab.instruments`, `goldlab.instruments.unit`, `goldlab.physics.ym`, `goldlab.world.compute`, `goldlab.world.order`
- **От него зависят (`used_by`, 9):** `goldlab.scripts.seaengine31`, `goldlab.scripts.seamc31`, `goldlab.scripts.seareact31`, `goldlab.scripts.ym_fss31`, `goldlab.scripts.ym_massgap31`, `goldlab.scripts.ym_rg_flow31`, `goldlab.scripts.ymengine31`, `goldlab.scripts.ymtube_crystal31`, `goldlab.world.engine.gauge`


## 3. Приборы, спектры и измерения (`goldlab/instruments/`) — `26` файлов

### `goldlab.instruments` (`goldlab/goldlab/instruments/__init__.py`, 2 строк)
- **Назначение:** ПРИБОРЫ — только чтение мира: срез и счёт (slice), поле как счёт событий (field), спектры (spectra, hinv).
- **Зависит от (`imports`, 0):** *(только stdlib/numpy/scipy/cupy/numba)*
- **От него зависят (`used_by`, 61):** `goldlab.experiments.registry`, `goldlab.instruments.bent`, `goldlab.instruments.contref`, `goldlab.instruments.mixing`, `goldlab.instruments.unit`, `goldlab.lab.grow`, `goldlab.lab.orderworlds`, `goldlab.lab.play`, `goldlab.physics.baryons`, `goldlab.physics.ymcrystal` … *(и ещё 51)*

### `goldlab.instruments.bent` (`goldlab/goldlab/instruments/bent.py`, 122 строк)
- **Назначение:** ИЗОГНУТЫЙ СРЕЗ — приборы (журнал track31-doc §21–§23, §511): срезы по закону (Шварцшильд снаружи, звезда постоянной плотности внутри и …
- **Функции (13):** `planck`, `body_mass`, `body_M`, `body_from_env`, `schwarzschild`, `star`, `ruler_fit`, `exact_aniso`, `split`, `bent_world`, `pairs_fit`, `clock_at`, `diamonds`
- **Зависит от (`imports`, 11):** `goldlab.instruments`, `goldlab.instruments.masses`, `goldlab.instruments.slice`, `goldlab.instruments.unit`, `goldlab.physics.sm_running`, `goldlab.world`, `goldlab.world.bent`, `goldlab.world.core`, `goldlab.world.law`, `goldlab.world.particle`, `goldlab.world.stream`
- **От него зависят (`used_by`, 0):** *(точка входа / лист)*

### `goldlab.instruments.closed` (`goldlab/goldlab/instruments/closed.py`, 93 строк)
- **Назначение:** ЗАМКНУТАЯ СИСТЕМА «МИР + ТЕНЬ» НА КРИСТАЛЛЕ (1+1 и 3+1 — dim = 4, одно правило) — квант на звеньях порядка без отбора и без вакуума (жу…
- **Классы:** `Closed`(img, run, backward, set_field)
- **Функции (4):** `mink`, `frame`, `along_x`, `shadow_share`
- **Зависит от (`imports`, 2):** `goldlab.world.core`, `goldlab.world.order`
- **От него зависят (`used_by`, 7):** `goldlab.experiments.registry`, `goldlab.quantum.crystal_dag`, `goldlab.quantum.wave_mesh`, `goldlab.scripts.bell11`, `goldlab.scripts.renou11`, `goldlab.scripts.renounet11`, `goldlab.scripts.renounet31`

### `goldlab.instruments.contref` (`goldlab/goldlab/instruments/contref.py`, 89 строк)
- **Назначение:** НЕПРЕРЫВНЫЙ ЭТАЛОН атома тем же прибором (RK4 PDE + шаровые слои + гармоническая инверсия).
- **Функции (4):** `cloud`, `cont_refs`, `energy_level_cont`, `cont_level_hinv`
- **Зависит от (`imports`, 2):** `goldlab.instruments`, `goldlab.instruments.hinv`
- **От него зависят (`used_by`, 2):** `goldlab.scripts.atomorder31`, `goldlab.scripts.cleanatom31`

### `goldlab.instruments.dark` (`goldlab/goldlab/instruments/dark.py`, 47 строк)
- **Назначение:** Тёмный сектор D — космологические отношения.
- **Функции (3):** `planck_scalar_lifetime`, `coulomb_atom`, `radial_orbitals`
- **Зависит от (`imports`, 3):** `goldlab.instruments.masses`, `goldlab.instruments.unit`, `goldlab.physics.sm_running`
- **От него зависят (`used_by`, 3):** `goldlab.experiments.registry`, `goldlab.lab.play`, `goldlab.scripts.cosmo_dark31`

### `goldlab.instruments.dispersion` (`goldlab/goldlab/instruments/dispersion.py`, 49 строк)
- **Назначение:** ПРИБОР ДИСПЕРСИИ ПРОПАГАТОРА — закон ω(k) из суммы по парам без пакетов (§59, §3–§4): вес пары × cos(k·u·Δx) × e^{−zΔt}, сумма по парам…
- **Функции (7):** `zgrid`, `model`, `model_z`, `fit_z`, `model_tail_z`, `fit_tail`, `collect`
- **Зависит от (`imports`, 1):** `goldlab.world.propagator`
- **От него зависят (`used_by`, 3):** `goldlab.scripts.packet31`, `goldlab.scripts.propagator31`, `goldlab.scripts.two_body_wc`

### `goldlab.instruments.emission` (`goldlab/goldlab/instruments/emission.py`, 104 строк)
- **Назначение:** ИЗЛУЧЕНИЕ СЧЁТОМ ПО ПАРАМ — сколько квантов выпускает источник j(x) в 3+1, без конуса и без среза (журнал track31-doc §520).
- **Функции (6):** `heavy_pair`, `weight`, `between`, `quanta`, `pv_weight`, `pair_spectrum_pv`
- **Зависит от (`imports`, 3):** `goldlab.world.compute`, `goldlab.world.order`, `goldlab.world.stream`
- **От него зависят (`used_by`, 4):** `goldlab.experiments.registry`, `goldlab.lab.orderworlds`, `goldlab.scripts.pairs31_count`, `goldlab.world.engine.world`

### `goldlab.instruments.event_worlds` (`goldlab/goldlab/instruments/event_worlds.py`, 60 строк)
- **Назначение:** МИРЫ СОБЫТИЙ ПО ОБОЛОЧКАМ — тонкий мир каждого события и его низшие состояния (бывшая голова сценария transport_31, §246; им пользуются…
- **Функции (4):** `pick`, `world_states`, `states`, `overlaps`
- **Зависит от (`imports`, 3):** `goldlab.instruments.thin_families`, `goldlab.world.core`, `goldlab.world.threads`
- **От него зависят (`used_by`, 1):** `goldlab.instruments.periodic`

### `goldlab.instruments.field` (`goldlab/goldlab/instruments/field.py`, 131 строк)
- **Назначение:** ПОЛЕ ИЗ ПОРЯДКА — счёт событий источника в прошлом. 1+1: потенциал U(t, x) = −g·½·N(t, x)/(λ·2a), N — события трубки заряда в прошлом к…
- **Классы:** `GridField`
- **Функции (6):** `order_field11`, `order_cloud11`, `links`, `nucleus`, `field_links`, `count_field`
- **Зависит от (`imports`, 1):** `goldlab.world.order`
- **От него зависят (`used_by`, 2):** `goldlab.experiments.registry`, `goldlab.world.engine.world`

### `goldlab.instruments.hinv` (`goldlab/goldlab/instruments/hinv.py`, 49 строк)
- **Назначение:** ГАРМОНИЧЕСКАЯ ИНВЕРСИЯ — уровни из короткого сигнала многих каналов (матричный пучок). Линейная алгебра, без физики.
- **Функции (4):** `pencil`, `level`, `bin_shells`, `read_mode`
- **Зависит от (`imports`, 0):** *(только stdlib/numpy/scipy/cupy/numba)*
- **От него зависят (`used_by`, 8):** `goldlab.instruments.contref`, `goldlab.scripts.cleanatom31`, `goldlab.scripts.two_body_wc`, `goldlab.world.engine.fast`, `goldlab.world.engine.many`, `goldlab.world.engine.single`, `goldlab.world.engine.world`, `goldlab.world.orderobs`

### `goldlab.instruments.jitter` (`goldlab/goldlab/instruments/jitter.py`, 94 строк)
- **Назначение:** ДРОЖЬ СЧЁТА И Λ — один прибор для «незнания» наблюдателя (вместо прибора-сценария divergence_31 и копий в jitter_31, lineagecoin_31, pa…
- **Функции (11):** `crystal_sh`, `converged`, `around`, `observer`, `diamond`, `inside`, `count_jitter`, `a4`, `alpha`, `nu_window`, `sign_jitter`
- **Зависит от (`imports`, 3):** `goldlab.instruments.unit`, `goldlab.world.core`, `goldlab.world.sign`
- **От него зависят (`used_by`, 6):** `goldlab.experiments.registry`, `goldlab.lab.cosmo`, `goldlab.lab.selftest`, `goldlab.scripts.cosmo_dark31`, `goldlab.scripts.divergence_31`, `goldlab.scripts.jitter_31`

### `goldlab.instruments.lattice` (`goldlab/goldlab/instruments/lattice.py`, 22 строк)
- **Назначение:** РЕШЁТКА СЧЁТА — операторы ровной решётки, на которую переложен срез (названное приближение): функция Грина, импульс, кулоновская сетка.…
- **Функции (4):** `W_per`, `coulomb`, `kgrid`, `h2_nuc_rep`
- **Зависит от (`imports`, 0):** *(только stdlib/numpy/scipy/cupy/numba)*
- **От него зависят (`used_by`, 3):** `goldlab.physics.lattice_qm`, `goldlab.scripts.helicity31`, `goldlab.scripts.spinstat31`

### `goldlab.instruments.lightfront` (`goldlab/goldlab/instruments/lightfront.py`, 54 строк)
- **Назначение:** ФРОНТ СВЕТА И ОТДАЧА КРИСТАЛЛУ — два чтения порядка (журнал track31-doc §521).
- **Функции (7):** `t_metric`, `front`, `half`, `ball`, `peaks`, `transfer_weight`, `S_axis`
- **Зависит от (`imports`, 1):** `goldlab.world.core`
- **От него зависят (`used_by`, 1):** `goldlab.experiments.registry`

### `goldlab.instruments.masses` (`goldlab/goldlab/instruments/masses.py`, 110 строк)
- **Назначение:** МАССЫ С КРИСТАЛЛА — одна цепочка от правила мира до масс частиц (вместо сценариев fam3_31, masses11_31, rules_31, unit_species_31, pair…
- **Функции (12):** `Cof`, `ladder`, `model`, `compare`, `neutrinos`, `spectrum`, `dark_mass`, `gaps_for`, `six`, `bestMC`, `nine`, `use_in_world`
- **Зависит от (`imports`, 6):** `goldlab.instruments.spinor10`, `goldlab.instruments.thin_families`, `goldlab.instruments.unit`, `goldlab.physics.sm_running`, `goldlab.world`, `goldlab.world.particle`
- **От него зависят (`used_by`, 28):** `goldlab.experiments.registry`, `goldlab.experiments.scenes`, `goldlab.instruments.bent`, `goldlab.instruments.dark`, `goldlab.instruments.mixing`, `goldlab.instruments.unit`, `goldlab.lab.cosmo`, `goldlab.lab.orderworlds`, `goldlab.lab.play`, `goldlab.physics.baryons` … *(и ещё 18)*

### `goldlab.instruments.mixing` (`goldlab/goldlab/instruments/mixing.py`, 58 строк)
- **Назначение:** СМЕШИВАНИЕ ПОКОЛЕНИЙ — кварки (CKM) и нейтрино (PMNS) из той же лестницы копий, что и массы (опыт ckmedge_31, куски ckmphase_31, crossm…
- **Функции (11):** `rot`, `ckm`, `amps`, `fmt`, `near`, `cross_sites`, `texture`, `columns`, `angles`, `jarlskog`, `Ue`
- **Зависит от (`imports`, 3):** `goldlab.instruments`, `goldlab.instruments.masses`, `goldlab.instruments.thin_families`
- **От него зависят (`used_by`, 6):** `goldlab.experiments.registry`, `goldlab.scripts.ckmphase_31`, `goldlab.scripts.ckmsplit_31`, `goldlab.scripts.crossmix_31`, `goldlab.scripts.mutau_31`, `goldlab.scripts.tbmvac_31`

### `goldlab.instruments.packet` (`goldlab/goldlab/instruments/packet.py`, 90 строк)
- **Назначение:** 3D-ОБЪЁМЫ И ПАКЕТНЫЕ ЧИТАТЕЛИ ДЛЯ ПОКАЗОВ НА КРИСТАЛЛЕ (G23):
- **Функции (5):** `frames_from_crystal`, `kirchhoff_ref`, `fringe_visibility`, `interference_visibility`, `hom_probs`
- **Зависит от (`imports`, 0):** *(только stdlib/numpy/scipy/cupy/numba)*
- **От него зависят (`used_by`, 4):** `goldlab.scripts.hom_crystal31`, `goldlab.scripts.observer_crystal31`, `goldlab.scripts.scatshow_crystal31`, `goldlab.scripts.twoslit_crystal31`

### `goldlab.instruments.periodic` (`goldlab/goldlab/instruments/periodic.py`, 92 строк)
- **Назначение:** ПЕРИОДИЧЕСКИЙ КУСОК D + 6 — прибор для лестницы поколений без края (бывшая голова сценария perstops_31, §264–§304; им пользуются persto…
- **Функции (1):** `build`
- **Зависит от (`imports`, 2):** `goldlab.instruments.event_worlds`, `goldlab.world.threads`
- **От него зависят (`used_by`, 1):** `goldlab.scripts.chanstops_31`

### `goldlab.instruments.resolvent` (`goldlab/goldlab/instruments/resolvent.py`, 603 строк)
- **Назначение:** РЕЗОЛЬВЕНТА ИЗ ПОРЯДКА — ТОЧНЫЙ СТАЦИОНАРНЫЙ ЧИТАТЕЛЬ (прибор, не динамика).
- **Функции (20):** `mm_dim_from`, `vol`, `modes`, `green`, `field`, `levels`, `evolve`, `yukawa`, `pair_levels`, `pair_evolve`, `spin_orbit`, `p_split`, `binding`, `baryon_binding` …
- **Зависит от (`imports`, 8):** `goldlab.instruments.slice`, `goldlab.physics`, `goldlab.physics.fci`, `goldlab.world`, `goldlab.world.compute`, `goldlab.world.mir`, `goldlab.world.order`, `goldlab.world.regions`
- **От него зависят (`used_by`, 26):** `goldlab.experiments.registry`, `goldlab.lab.grow`, `goldlab.lab.orderworlds`, `goldlab.lab.play`, `goldlab.scripts.a4_bridge31`, `goldlab.scripts.a4_rg_bridge31`, `goldlab.scripts.atom3d_crystal31`, `goldlab.scripts.baryoncontact31`, `goldlab.scripts.baryonengine31`, `goldlab.scripts.baryonmag31` … *(и ещё 16)*

### `goldlab.instruments.slice` (`goldlab/goldlab/instruments/slice.py`, 37 строк)
- **Назначение:** СРЕЗ — приборы чтения и сверки (решётка счёта, эталоны шара). Сам срез — часть мира: world/slice.py (§514); его функции здесь реэкспорт…
- **Функции (4):** `ball_mean`, `gC_mean`, `gC_ref`, `g2_ref`
- **Зависит от (`imports`, 1):** `goldlab.world.slice`
- **От него зависят (`used_by`, 9):** `goldlab.experiments.registry`, `goldlab.instruments.bent`, `goldlab.instruments.resolvent`, `goldlab.lab.grow`, `goldlab.lab.orderworlds`, `goldlab.lab.play`, `goldlab.scripts.clock_gr31`, `goldlab.scripts.poisson31`, `goldlab.scripts.unified31`

### `goldlab.instruments.slice11` (`goldlab/goldlab/instruments/slice11.py`, 55 строк)
- **Назначение:** СРЕЗ 1+1 ЦЕЛИКОМ ИЗ ПОРЯДКА — антицепь, упорядочение вдоль среза, сборка (бывшие функции сценария slice_order; ими пользуются slice_ord…
- **Функции (3):** `antichain_from_order`, `sort_along`, `build`
- **Зависит от (`imports`, 6):** `goldlab.instruments.vacuum11`, `goldlab.physics`, `goldlab.physics.gap11`, `goldlab.world`, `goldlab.world.order`, `goldlab.world.regions`
- **От него зависят (`used_by`, 3):** `goldlab.scripts.chiral0`, `goldlab.scripts.cov_slice`, `goldlab.scripts.slice_order`

### `goldlab.instruments.so10` (`goldlab/goldlab/instruments/so10.py`, 37 строк)
- **Назначение:** ГРУППЫ ТЕНИ R¹⁰ — so(10) образующие, Γ-матрицы Жордана—Вигнера, спинорное представление, киральность (§742, восстановлено из архива wor…
- **Функции (4):** `so_gens`, `gammas`, `spin_rep`, `chiral_P`
- **Зависит от (`imports`, 0):** *(только stdlib/numpy/scipy/cupy/numba)*
- **От него зависят (`used_by`, 5):** `goldlab.scripts.jchoice31`, `goldlab.scripts.k6_31`, `goldlab.scripts.weakengine31`, `goldlab.scripts.ymself31`, `goldlab.world.engine.gauge`

### `goldlab.instruments.spectra` (`goldlab/goldlab/instruments/spectra.py`, 44 строк)
- **Назначение:** СПЕКТРЫ — чтение сигнала по событиям: спектр с окном Тьюки, пики.
- **Функции (6):** `tukey`, `spectrum`, `peaks`, `slice_index`, `channel_signals`, `fit_modes`
- **Зависит от (`imports`, 0):** *(только stdlib/numpy/scipy/cupy/numba)*
- **От него зависят (`used_by`, 2):** `goldlab.experiments.registry`, `goldlab.scripts.pair_nopair11`

### `goldlab.instruments.spinor10` (`goldlab/goldlab/instruments/spinor10.py`, 27 строк)
- **Назначение:** СПИНОР ТЕНИ SO(10) — пять битов, по одному на плоскость (бывшая алгебра сценария pairing_31; журнал §413, §476).
- **Функции (1):** `F_of_form`
- **Зависит от (`imports`, 1):** `goldlab.world.threads`
- **От него зависят (`used_by`, 5):** `goldlab.experiments.registry`, `goldlab.instruments.masses`, `goldlab.scripts.darkcand_31`, `goldlab.scripts.masses_31`, `goldlab.scripts.updown_31`

### `goldlab.instruments.thin_families` (`goldlab/goldlab/instruments/thin_families.py`, 123 строк)
- **Назначение:** ТОНКИЙ МИР И СЕМЕЙСТВА (читает мир; бывший сценарий fam3_31, §337). Тонкие метки — правило окна на шести тонких осях (самодуальный куб …
- **Функции (10):** `r_of_rho`, `rho_of_r`, `thin_set`, `thin_set_r`, `thin_H`, `sectors`, `families`, `cmat`, `schur`, `Ftex`
- **Зависит от (`imports`, 3):** `goldlab.world.core`, `goldlab.world.iterate`, `goldlab.world.threads`
- **От него зависят (`used_by`, 17):** `goldlab.instruments.event_worlds`, `goldlab.instruments.masses`, `goldlab.instruments.mixing`, `goldlab.scripts.aggregate_31`, `goldlab.scripts.copyturn_31`, `goldlab.scripts.cosmo_dark31`, `goldlab.scripts.lepnu_31`, `goldlab.scripts.lepton_rules_31`, `goldlab.scripts.masses_31`, `goldlab.scripts.meet2_31` … *(и ещё 7)*

### `goldlab.instruments.unit` (`goldlab/goldlab/instruments/unit.py`, 65 строк)
- **Назначение:** ЕДИНИЦА — шаг кристалла в планковских длинах, зерно масс и сдвиг лептонов; без вакуума (журнал track31-doc §90, §400, §468, §544, §550,…
- **Функции (7):** `stats`, `unit`, `grain`, `planck`, `body_mass`, `body_M`, `lambda_L`
- **Зависит от (`imports`, 8):** `goldlab.instruments`, `goldlab.instruments.masses`, `goldlab.physics`, `goldlab.physics.sm_running`, `goldlab.world`, `goldlab.world.core`, `goldlab.world.iterate`, `goldlab.world.particle`
- **От него зависят (`used_by`, 19):** `goldlab.experiments.registry`, `goldlab.instruments.bent`, `goldlab.instruments.dark`, `goldlab.instruments.jitter`, `goldlab.instruments.masses`, `goldlab.lab.cosmo`, `goldlab.physics.ymcrystal`, `goldlab.scripts.a4_bridge31`, `goldlab.scripts.a4_rg_bridge31`, `goldlab.scripts.bh_crystal31` … *(и ещё 9)*

### `goldlab.instruments.vacuum11` (`goldlab/goldlab/instruments/vacuum11.py`, 108 строк)
- **Назначение:** Вакуум из порядка (узел перед 3+1, dirac-doc §56). Вакуум Минковского зависит только от интервала s² двух событий; интервал даёт сам по…
- **Функции (8):** `counts`, `coords_from_counts`, `embed_from_counts`, `lightcone_coords`, `coords_order`, `tau2_refined`, `form_from_commutator`, `wplus_order`
- **Зависит от (`imports`, 1):** `goldlab.world.propagator`
- **От него зависят (`used_by`, 3):** `goldlab.instruments.slice11`, `goldlab.scripts.baryon11`, `goldlab.scripts.scatter11`


## 4. 10D Квантовый компьютер и кристаллическая факторизация (`goldlab/quantum/`) — `12` файлов

### `goldlab.quantum` (`goldlab/goldlab/quantum/__init__.py`, 64 строк)
- **Назначение:** Квантовый компьютер на 10D золотом кристалле Z[τ]¹⁰ (ρ* = τ⁻³).
- **Зависит от (`imports`, 9):** `goldlab.quantum.algorithms`, `goldlab.quantum.arbiter`, `goldlab.quantum.circuit`, `goldlab.quantum.crystal_dag`, `goldlab.quantum.crystal_factor`, `goldlab.quantum.entangle`, `goldlab.quantum.qec`, `goldlab.quantum.stabilizer`, `goldlab.quantum.wave_mesh`
- **От него зависят (`used_by`, 2):** `goldlab.lab.qc_api`, `goldlab.scripts.quantum_computer31`

### `goldlab.quantum.algorithms` (`goldlab/goldlab/quantum/algorithms.py`, 629 строк)
- **Назначение:** Прикладные квантовые задачи на 10D золотом кристалле: Shor N=15, VQE H₂, QAOA Max-Cut.
- **Функции (8):** `solve_shor`, `solve_shor_15`, `solve_vqe_h2`, `solve_qaoa_maxcut`, `solve_grover_interactive`, `solve_bb84_qkd`, `solve_qpe_phase`, `solve_ising_trotter`
- **Зависит от (`imports`, 3):** `goldlab.quantum.circuit`, `goldlab.quantum.gpu_statevec`, `goldlab.world.compute`
- **От него зависят (`used_by`, 2):** `goldlab.quantum`, `goldlab.quantum.wave_mesh`

### `goldlab.quantum.arbiter` (`goldlab/goldlab/quantum/arbiter.py`, 77 строк)
- **Назначение:** Причинный DAG-арбитр feedforward на реальном частичном порядке R кристалла Z[τ]¹⁰.
- **Классы:** `CausalOrderError`, `ArbiterEvent`, `FeedforwardArbiter`(precedes, require, append, find_causal_chain, find_incomparable_pair)
- **Зависит от (`imports`, 0):** *(только stdlib/numpy/scipy/cupy/numba)*
- **От него зависят (`used_by`, 2):** `goldlab.quantum`, `goldlab.quantum.circuit`

### `goldlab.quantum.circuit` (`goldlab/goldlab/quantum/circuit.py`, 254 строк)
- **Назначение:** Полноценный универсальный QuantumCircuit и CrystalBackend поверх 10D кристалла Z[τ]¹⁰.
- **Классы:** `Instruction`, `QuantumCircuit`(h, x, y, z, s, sdg…), `BranchResult`, `CrystalBackend`(run)
- **Зависит от (`imports`, 3):** `goldlab.quantum.arbiter`, `goldlab.quantum.crystal_dag`, `goldlab.quantum.entangle`
- **От него зависят (`used_by`, 2):** `goldlab.quantum`, `goldlab.quantum.algorithms`

### `goldlab.quantum.crystal_dag` (`goldlab/goldlab/quantum/crystal_dag.py`, 358 строк)
- **Назначение:** Нативный 10D кристаллический ромб-DAG на Z[τ]¹⁰ при канонической плотности ρ* = τ⁻³.
- **Классы:** `CausalDAG`(run_edges), `DiamondLayer`, `CrystalQubitChain`(execute_unitary)
- **Функции (1):** `analytic_u2_phases`
- **Зависит от (`imports`, 2):** `goldlab.instruments.closed`, `goldlab.world.core`
- **От него зависят (`used_by`, 5):** `goldlab.quantum`, `goldlab.quantum.circuit`, `goldlab.quantum.entangle`, `goldlab.quantum.gpu_statevec`, `goldlab.quantum.wave_mesh`

### `goldlab.quantum.crystal_factor` (`goldlab/goldlab/quantum/crystal_factor.py`, 498 строк)
- **Назначение:** Единая многоуровневая система кристаллического резонанса (`CrystalFactorEngine`).
- **Функции (2):** `is_prime`, `crystal_factor`
- **Зависит от (`imports`, 1):** `goldlab.quantum.siqs_parallel`
- **От него зависят (`used_by`, 5):** `goldlab.quantum`, `goldlab.quantum.siqs_parallel`, `goldlab.scripts.bench_crystal_engine`, `goldlab.scripts.mini_gnfs_4d`, `goldlab.scripts.shadow_factor_probe`

### `goldlab.quantum.entangle` (`goldlab/goldlab/quantum/entangle.py`, 190 строк)
- **Назначение:** Двухкубитные запутывающие операции на 10D золотом кристалле.
- **Функции (6):** `knill_u4_matrix`, `reck_decompose`, `permanent`, `hong_ou_mandel_10d`, `native_10d_knill_csign`, `deterministic_10d_exchange_cz_cnot`
- **Зависит от (`imports`, 1):** `goldlab.quantum.crystal_dag`
- **От него зависят (`used_by`, 2):** `goldlab.quantum`, `goldlab.quantum.circuit`

### `goldlab.quantum.gpu_statevec` (`goldlab/goldlab/quantum/gpu_statevec.py`, 272 строк)
- **Назначение:** GPU-ускоренный (CuPy RawKernel / CUDA) и CPU statevector-движок поверх 10D ромб-DAG.
- **Функции (2):** `hardware_limits`, `run_shor_iqft_fast`
- **Зависит от (`imports`, 2):** `goldlab.quantum.crystal_dag`, `goldlab.world.compute`
- **От него зависят (`used_by`, 2):** `goldlab.lab.qc_api`, `goldlab.quantum.algorithms`

### `goldlab.quantum.qec` (`goldlab/goldlab/quantum/qec.py`, 138 строк)
- **Назначение:** Пятикубитный стабилизаторный код [[5, 1, 3]] с отказоустойчивым повторным считыванием синдромов.
- **Функции (4):** `syndrome`, `lookup_decoder`, `evaluate_513_readout_channel`, `encode_513_statevectors`
- **Зависит от (`imports`, 0):** *(только stdlib/numpy/scipy/cupy/numba)*
- **От него зависят (`used_by`, 2):** `goldlab.quantum`, `goldlab.quantum.stabilizer`

### `goldlab.quantum.siqs_parallel` (`goldlab/goldlab/quantum/siqs_parallel.py`, 667 строк)
- **Назначение:** 12-ядерный SIQS (Self-Initializing Quadratic Sieve) с кодом Грея на Numba JIT.
- **Классы:** `_TwoLPGraph`(add_1lp, add_edge)
- **Функции (1):** `stage3_siqs_parallel`
- **Зависит от (`imports`, 1):** `goldlab.quantum.crystal_factor`
- **От него зависят (`used_by`, 1):** `goldlab.quantum.crystal_factor`

### `goldlab.quantum.stabilizer` (`goldlab/goldlab/quantum/stabilizer.py`, 203 строк)
- **Назначение:** Масштабируемый стабилизаторный (Clifford) бэкенд на 50 000+ кубитов (bit-packed uint64).
- **Классы:** `CliffordTableau`(h, s, x_gate, z_gate, y_gate, cnot…)
- **Функции (1):** `run_large_scale_3000q`
- **Зависит от (`imports`, 1):** `goldlab.quantum.qec`
- **От него зависят (`used_by`, 1):** `goldlab.quantum`

### `goldlab.quantum.wave_mesh` (`goldlab/goldlab/quantum/wave_mesh.py`, 583 строк)
- **Назначение:** Нативный M-рельсовый волновой квантовый процессор на 10D золотом кристалле Z[τ]¹⁰ (ρ* = τ⁻³).
- **Классы:** `CrystalWaveMesh`(compile_phases, propagate_wave_batch, propagate_wave, execute_unitary)
- **Функции (3):** `clements_decompose`, `get_wave_mesh`, `solve_pure_crystal_wave_demo`
- **Зависит от (`imports`, 4):** `goldlab.instruments.closed`, `goldlab.quantum.algorithms`, `goldlab.quantum.crystal_dag`, `goldlab.world.core`
- **От него зависят (`used_by`, 1):** `goldlab.quantum`


## 5. Реестр экспериментов и проверок (`goldlab/experiments/`) — `4` файлов

### `goldlab.experiments` (`goldlab/goldlab/experiments/__init__.py`, 4 строк)
- **Назначение:** ОПЫТЫ — реестр (registry): витрина с честной меткой и рабочие опыты под пункты плана; сценарии опытов — в goldlab/scripts.
- **Зависит от (`imports`, 1):** `goldlab.experiments.registry`
- **От него зависят (`used_by`, 3):** `goldlab.experiments.registry`, `goldlab.lab.selftest`, `goldlab.lab.server`

### `goldlab.experiments.pairs` (`goldlab/goldlab/experiments/pairs.py`, 122 строк)
- **Назначение:** СЦЕНА «МИР РОЖДАЕТ ПАРЫ» (§515, вершиной без моря): срез t = 0 кристалла 3+1, оператор на нитях (world.threads) с поворотом κ;
- **Функции (2):** `crystal_pairs`, `excitations`
- **Зависит от (`imports`, 2):** `goldlab.world.core`, `goldlab.world.threads`
- **От него зависят (`used_by`, 1):** `goldlab.experiments.registry`

### `goldlab.experiments.registry` (`goldlab/goldlab/experiments/registry.py`, 4630 строк)
- **Назначение:** РЕЕСТР ОПЫТОВ. Каждый опыт — запись: блок, название, «что это» простыми словами, параметры (с пресетами «быстро» и
- **Функции (215):** `experiment`, `num`, `overlay`, `P`, `exp_world`, `exp_nonull`, `exp_whytau`, `exp_field11`, `exp_orderatom`, `exp_coulomb31`, `exp_maxwell31`, `exp_poisson31`, `exp_twobody31`, `exp_fokkervec31` …
- **Зависит от (`imports`, 46):** `goldlab.experiments`, `goldlab.experiments.pairs`, `goldlab.experiments.scenes`, `goldlab.instruments`, `goldlab.instruments.closed`, `goldlab.instruments.dark`, `goldlab.instruments.emission`, `goldlab.instruments.field`, `goldlab.instruments.jitter`, `goldlab.instruments.lightfront`, `goldlab.instruments.masses`, `goldlab.instruments.mixing`, `goldlab.instruments.resolvent`, `goldlab.instruments.slice`, `goldlab.instruments.spectra`, `goldlab.instruments.spinor10`, `goldlab.instruments.unit`, `goldlab.lab`, `goldlab.lab.grow`, `goldlab.lab.live`, `goldlab.lab.orderworlds`, `goldlab.lab.play`, `goldlab.lab.show3d`, `goldlab.physics`, `goldlab.physics.baryons`, `goldlab.physics.reference`, `goldlab.physics.sm_running`, `goldlab.scripts.bh_crystal31`, `goldlab.scripts.bh_interior31`, `goldlab.scripts.clock_gr31`, `goldlab.world`, `goldlab.world.bent`, `goldlab.world.core`, `goldlab.world.engine`, `goldlab.world.frw`, `goldlab.world.lab`, `goldlab.world.law`, `goldlab.world.mir`, `goldlab.world.order`, `goldlab.world.particle`, `goldlab.world.propagator`, `goldlab.world.regions`, `goldlab.world.slice`, `goldlab.world.store`, `goldlab.world.stream`, `goldlab.world.threads`
- **От него зависят (`used_by`, 1):** `goldlab.experiments`

### `goldlab.experiments.scenes` (`goldlab/goldlab/experiments/scenes.py`, 84 строк)
- **Назначение:** СЦЕНЫ ЛАБОРАТОРИИ на одном движке (world/lab.py, журнал track31-doc §514): мир — из файла (мир11), частицы — вставлены по сорту (world/…
- **Функции (10):** `lab`, `world`, `insert`, `species`, `collide`, `bound`, `breaking`, `gravity`, `theta_for_gap`, `fall`
- **Зависит от (`imports`, 6):** `goldlab.instruments.masses`, `goldlab.physics.reference`, `goldlab.world`, `goldlab.world.lab`, `goldlab.world.law`, `goldlab.world.particle`
- **От него зависят (`used_by`, 1):** `goldlab.experiments.registry`


## 6. Веб-студия и API (`goldlab/lab/`) — `17` файлов

### `goldlab.lab` (`goldlab/goldlab/lab/__init__.py`, 4 строк)
- **Назначение:** ЛАБОРАТОРИЯ — конструктор мира (возвращён из архива, журнал track31-doc §514): числа мира (numbers), частицы из битов (particles),
- **Зависит от (`imports`, 0):** *(только stdlib/numpy/scipy/cupy/numba)*
- **От него зависят (`used_by`, 14):** `goldlab.experiments.registry`, `goldlab.lab.grow`, `goldlab.lab.live`, `goldlab.lab.play`, `goldlab.lab.query`, `goldlab.lab.record`, `goldlab.lab.selftest`, `goldlab.lab.server`, `goldlab.lab.universe`, `goldlab.lab.world` … *(и ещё 4)*

### `goldlab.lab.blackhole` (`goldlab/goldlab/lab/blackhole.py`, 244 строк)
- **Назначение:** ИНТЕРАКТИВНАЯ ЧЁРНАЯ ДЫРА ДЛЯ ВКЛАДКИ «ВСЕЛЕННАЯ» (§910):
- **Функции (1):** `simulate_blackhole`
- **Зависит от (`imports`, 2):** `goldlab.scripts.bh_interior31`, `goldlab.world.core`
- **От него зависят (`used_by`, 1):** `goldlab.lab.server`

### `goldlab.lab.cosmo` (`goldlab/goldlab/lab/cosmo.py`, 640 строк)
- **Назначение:** ИНТЕРАКТИВНАЯ КОСМОЛОГИЯ (Λ + ТЁМНАЯ МАТЕРИЯ D) ДЛЯ ВКЛАДКИ «ВСЕЛЕННАЯ» (§914).
- **Функции (8):** `simulate_cosmo`, `measure_lambda31`, `bogoliubov_production`, `wimpzilla_relic`, `joint_dm_baryon_ratio`, `starobinsky_window`, `discrete_window_potential`, `simulate_bigbang`
- **Зависит от (`imports`, 6):** `goldlab.instruments.jitter`, `goldlab.instruments.masses`, `goldlab.instruments.unit`, `goldlab.physics.sm_running`, `goldlab.world.core`, `goldlab.world.sign`
- **От него зависят (`used_by`, 4):** `goldlab.lab.server`, `goldlab.scripts.bh_crystal31`, `goldlab.scripts.bh_interior31`, `goldlab.scripts.bigbang31`

### `goldlab.lab.grow` (`goldlab/goldlab/lab/grow.py`, 234 строк)
- **Назначение:** Заселённый мир на кристалле (G21 §903): единый строитель без решёточного engine31/sandbox.
- **Функции (3):** `grow_world`, `grow_world_crystal`, `grow_world_full`
- **Зависит от (`imports`, 11):** `goldlab.instruments`, `goldlab.instruments.resolvent`, `goldlab.instruments.slice`, `goldlab.lab`, `goldlab.lab.play`, `goldlab.physics.baryons`, `goldlab.world`, `goldlab.world.mir`, `goldlab.world.slice`, `goldlab.world.store`, `goldlab.world.unified`
- **От него зависят (`used_by`, 3):** `goldlab.experiments.registry`, `goldlab.lab.play`, `goldlab.lab.universe`

### `goldlab.lab.live` (`goldlab/goldlab/lab/live.py`, 111 строк)
- **Назначение:** Живая петля пыли: текущие позиции → один радиальный профиль массы → сила и снос → собственное время.
- **Функции (1):** `simulate_slice`
- **Зависит от (`imports`, 2):** `goldlab.lab`, `goldlab.lab.play`
- **От него зависят (`used_by`, 3):** `goldlab.experiments.registry`, `goldlab.lab.play`, `goldlab.scripts.cosmo_dark31`

### `goldlab.lab.numbers` (`goldlab/goldlab/lab/numbers.py`, 36 строк)
- **Назначение:** ЧИСЛА МИРА для лаборатории: что выведено из 10D золотого кристалла (NUMBERS) и что задаётся как начальные условия (HAND). Обновлено по …
- **Зависит от (`imports`, 1):** `goldlab.world.core`
- **От него зависят (`used_by`, 1):** `goldlab.lab.server`

### `goldlab.lab.orderworlds` (`goldlab/goldlab/lab/orderworlds.py`, 451 строк)
- **Назначение:** КОНСТРУКТОР НА САМОМ ПОРЯДКЕ (журнал track31-doc §514): два куска мира из файла (world/store.py), частицы вставляются по сорту из битов…
- **Функции (8):** `composites31`, `sorts`, `describe11`, `run11`, `describe31`, `run31`, `emit11`, `pairs11`
- **Зависит от (`imports`, 16):** `goldlab.instruments`, `goldlab.instruments.emission`, `goldlab.instruments.masses`, `goldlab.instruments.resolvent`, `goldlab.instruments.slice`, `goldlab.world`, `goldlab.world.core`, `goldlab.world.engine.fast`, `goldlab.world.engine.gauge`, `goldlab.world.lab`, `goldlab.world.law`, `goldlab.world.mir`, `goldlab.world.particle`, `goldlab.world.rules31`, `goldlab.world.slice`, `goldlab.world.store`
- **От него зависят (`used_by`, 6):** `goldlab.experiments.registry`, `goldlab.lab.play`, `goldlab.lab.record`, `goldlab.lab.server`, `goldlab.lab.world`, `goldlab.scripts.periodic_table31`

### `goldlab.lab.play` (`goldlab/goldlab/lab/play.py`, 987 строк)
- **Назначение:** ПЕСОЧНИЦА И КОЛЛАЙДЕР НА ПОРЯДКЕ — «берёшь частицы и складываешь в мир» (журнал track31-doc §588).
- **Классы:** `Body`(vel, energy, label), `Sim`(add, kick, impulse_radial, scale_temp, remove_body, emit…)
- **Функции (16):** `catalog`, `world_view`, `world_show`, `light_cone`, `simulate`, `preset`, `cluster`, `dust`, `expand_world`, `channels`, `r_ratio`, `collide`, `quantum_eval`, `r_scan` …
- **Зависит от (`imports`, 18):** `goldlab.instruments`, `goldlab.instruments.dark`, `goldlab.instruments.masses`, `goldlab.instruments.resolvent`, `goldlab.instruments.slice`, `goldlab.lab`, `goldlab.lab.grow`, `goldlab.lab.live`, `goldlab.lab.orderworlds`, `goldlab.physics.pdg`, `goldlab.world`, `goldlab.world.core`, `goldlab.world.engine.fast`, `goldlab.world.engine.gauge`, `goldlab.world.particle`, `goldlab.world.regions`, `goldlab.world.slice`, `goldlab.world.store`
- **От него зависят (`used_by`, 8):** `goldlab.experiments.registry`, `goldlab.lab.grow`, `goldlab.lab.live`, `goldlab.lab.query`, `goldlab.lab.server`, `goldlab.lab.universe`, `goldlab.scripts.cosmo_dark31`, `goldlab.scripts.world_then_read31`

### `goldlab.lab.qc_api` (`goldlab/goldlab/lab/qc_api.py`, 265 строк)
- **Назначение:** API-слой 10D квантового компьютера для веб-студии Лаборатории τ (`/api/qc/...`).
- **Функции (2):** `info_json`, `run_task`
- **Зависит от (`imports`, 2):** `goldlab.quantum`, `goldlab.quantum.gpu_statevec`
- **От него зависят (`used_by`, 1):** `goldlab.lab.server`

### `goldlab.lab.query` (`goldlab/goldlab/lab/query.py`, 116 строк)
- **Назначение:** МИР КАК БАЗА ДАННЫХ: ПОИСК, ФИЛЬТРЫ И ТРИГГЕРЫ (G29 §911, ДЕШЁВЫЙ-МИР.md §5).
- **Функции (5):** `body_row`, `match_row`, `query_world`, `quantum_catalog`, `run_until`
- **Зависит от (`imports`, 2):** `goldlab.lab`, `goldlab.lab.play`
- **От него зависят (`used_by`, 1):** `goldlab.lab.server`

### `goldlab.lab.record` (`goldlab/goldlab/lab/record.py`, 31 строк)
- **Назначение:** ЗАПИСАННЫЕ СЦЕНЫ миров из порядка (§514): конструктор считает их так же, как со страницы, и кладёт в work/scenes.json (вкладка «Сцены»)…
- **Функции (1):** `main`
- **Зависит от (`imports`, 2):** `goldlab.lab`, `goldlab.lab.orderworlds`
- **От него зависят (`used_by`, 0):** *(точка входа / лист)*

### `goldlab.lab.selftest` (`goldlab/goldlab/lab/selftest.py`, 86 строк)
- **Назначение:** САМОПРОВЕРКА: прогоняет опыты пресетом «как в документе» (или «быстро» с --quick) и сверяет с эталонами из документов.
- **Функции (3):** `check_invariants`, `check_sign_rule`, `main`
- **Зависит от (`imports`, 9):** `goldlab`, `goldlab.experiments`, `goldlab.instruments.jitter`, `goldlab.lab`, `goldlab.lab.store`, `goldlab.physics.sm_running`, `goldlab.world.core`, `goldlab.world.sign`, `goldlab.world.stream`
- **От него зависят (`used_by`, 0):** *(точка входа / лист)*

### `goldlab.lab.server` (`goldlab/goldlab/lab/server.py`, 399 строк)
- **Назначение:** ЛАБОРАТОРИЯ. Сервер на стандартной библиотеке: python -m goldlab [--port 8765]; / — студия (lab/ui/studio.html: единая страница — Вселе…
- **Классы:** `H`(log_message, send, do_GET, do_POST)
- **Функции (8):** `worker`, `world_json`, `lab_meta`, `shows_json`, `crystal_json`, `instruments`, `check`, `main`
- **Зависит от (`imports`, 19):** `goldlab`, `goldlab.experiments`, `goldlab.lab`, `goldlab.lab.blackhole`, `goldlab.lab.cosmo`, `goldlab.lab.numbers`, `goldlab.lab.orderworlds`, `goldlab.lab.play`, `goldlab.lab.qc_api`, `goldlab.lab.query`, `goldlab.lab.store`, `goldlab.lab.universe`, `goldlab.lab.world`, `goldlab.scripts.bh_crystal31`, `goldlab.world`, `goldlab.world.compute`, `goldlab.world.core`, `goldlab.world.particle`, `goldlab.world.regions`
- **От него зависят (`used_by`, 1):** `goldlab.__main__`

### `goldlab.lab.show3d` (`goldlab/goldlab/lab/show3d.py`, 41 строк)
- **Назначение:** ПОКАЗ 3D — упаковка объёмов для пульта (не физика: только как отдать поле на экран).
- **Функции (5):** `shrink`, `pack`, `crop`, `volume`, `center`
- **Зависит от (`imports`, 0):** *(только stdlib/numpy/scipy/cupy/numba)*
- **От него зависят (`used_by`, 1):** `goldlab.experiments.registry`

### `goldlab.lab.store` (`goldlab/goldlab/lab/store.py`, 45 строк)
- **Назначение:** ХРАНИЛИЩЕ ПРОГОНОВ: runs/<id>.json — параметры, область, числа (с эталонами и статусом), графики, раскраска мира.
- **Функции (5):** `versions`, `save`, `headline`, `list_runs`, `load`
- **Зависит от (`imports`, 0):** *(только stdlib/numpy/scipy/cupy/numba)*
- **От него зависят (`used_by`, 2):** `goldlab.lab.selftest`, `goldlab.lab.server`

### `goldlab.lab.universe` (`goldlab/goldlab/lab/universe.py`, 129 строк)
- **Назначение:** ЕДИНЫЙ МИР — каркас объединения вкладок (один кристалл-движок, композируемые операции).
- **Классы:** `World`(populate, grow, add, set, kick, impulse…)
- **Функции (2):** `new_world`, `get_world`
- **Зависит от (`imports`, 3):** `goldlab.lab`, `goldlab.lab.grow`, `goldlab.lab.play`
- **От него зависят (`used_by`, 1):** `goldlab.lab.server`

### `goldlab.lab.world` (`goldlab/goldlab/lab/world.py`, 26 строк)
- **Назначение:** МИР ДЛЯ СЧЁТА: мир из порядка, в который кладут частицы (кристалл 1+1 или срез 3+1 — lab/orderworlds; решётки счёта больше нет, §523). …
- **Функции (3):** `estimate`, `describe`, `run`
- **Зависит от (`imports`, 2):** `goldlab.lab`, `goldlab.lab.orderworlds`
- **От него зависят (`used_by`, 1):** `goldlab.lab.server`


## 7. Корень пакета (`goldlab/`) — `2` файлов

### `goldlab` (`goldlab/goldlab/__init__.py`, 14 строк)
- **Назначение:** goldlab — физика из причинного порядка на золотом кристалле.
- **Зависит от (`imports`, 0):** *(только stdlib/numpy/scipy/cupy/numba)*
- **От него зависят (`used_by`, 2):** `goldlab.lab.selftest`, `goldlab.lab.server`

### `goldlab.__main__` (`goldlab/goldlab/__main__.py`, 6 строк)
- **Назначение:** Запуск лаборатории goldlab: python -m goldlab [--port 8765] [--no-browser] [--lan] — пульт опытов в браузере.
- **Зависит от (`imports`, 1):** `goldlab.lab.server`
- **От него зависят (`used_by`, 0):** *(точка входа / лист)*


## 8. Скрипты-опыты и верификаторы (`goldlab/scripts/`) — `173` файлов

| Скрипт | Строк | Зависит от (`goldlab.*`) | Назначение |
|---|---:|---|---|
| `a4_bridge31` | 92 | `instruments`, `instruments.masses`, `instruments.resolvent`, `instruments.unit`, `physics`, `physics.sm_running`… | A4: ЧЕСТНЫЙ АНАЛИЗ 3 ГРАНИЦ МАСШТАБА И РАЗРЕШЕНИЯ (§913): |
| `a4_rg_bridge31` | 176 | `instruments`, `instruments.masses`, `instruments.resolvent`, `instruments.unit`, `physics`, `physics.sm_running`… | A4 · ЗОЛОТАЯ ПЛОТНОСТЬ ρ* = τ⁻³ И ПОЛНЫЙ RG-МОСТ ОТ ЗЕРНА ℓ_P ДО ФИЗИЧЕСКОГО АТОМА (10²⁴ ℓ_P, §916). |
| `aggregate_31` | 38 | `instruments.thin_families` | §397: частица — агрегат своих цепочек (мысль пользователя: как в event sourcing состояние — свёртка по всем событиям потока). |
| `annih31` | 28 | `world`, `world.core` | C10 (§884): аннигиляция скалярной пары в покое — канал ОТКРЫТ в 3+1, ЗАКРЫТ в 1+1. |
| `atom3d_crystal31` | 48 | `instruments`, `instruments.resolvent`, `world.slice` | Показ: орбитали водорода НА КРИСТАЛЛЕ в 3D — ЧИТАЕТ ИЗ ПРИБОРА-РЕЗОЛЬВЕНТЫ (§869, G28, перенос со slice-inline). |
| `atomorder31` | 26 | `instruments`, `instruments.contref`, `world`, `world.rules31` | Атом из порядка 3+1 — КАНОН на ЕДИНОМ движке (dirac-doc §33–39, §36; порт atomorder31 с World.level_order на ExchangeWorld.level, §738)… |
| `bars_green` | 65 | `physics.reference` | Лёгкие кварки, эталон в равновременной форме (Барс — Грин / Калашникова — Нефедьев, КХД₂ при большом N, кулоновская калибровка). |
| `baryon11` | 86 | `instruments`, `instruments.vacuum11`, `world`, `world.regions` | Цвет-1+1, Г9: барион из трёх тяжёлых кварков на кристалле. Каждый кварк — только положительной частью SJ (K₊ = −i·W₊·θ, вакуум заполнен… |
| `baryon_emulate` | 37 | — | Г9, прибор на непрерывной тройке: тот же источник (e^{−(x/3)²}, вес 1/2ω), то же окно и та же одномодовая подгонка, что в baryon11.py; … |
| `baryon_tucker31` | 81 | `world`, `world.rules31` | A5: ЧЕСТНЫЙ 3-ТЕЛЬНЫЙ ЦВЕТНОЙ БАРИОН 3q И ДИНАМИЧЕСКАЯ СБОРКА ИЗ СВОБОДНЫХ КВАРКОВ НА МАРШЕ ТАКЕРА (§907). |
| `baryoncontact31` | 24 | `instruments`, `instruments.resolvent`, `world.slice` | КОНТАКТ БАРИОНА — СХОДИМОСТЬ ПО K, MATRIX-FREE (§890, A6): цветной магнитный контакт ⟨δ³(r₁₂)⟩ разрешается |
| `baryonengine31` | 26 | `instruments`, `instruments.resolvent`, `world.slice` | БАРИОН 3q ЦВЕТНОЙ СИНГЛЕТ — СТАЦИОНАРНОЕ ЧТЕНИЕ ЭНЕРГИИ ИЗ ПОРЯДКА (§804, C3): 3 кварка без источника, |
| `baryonmag31` | 41 | `instruments`, `instruments.resolvent`, `world.slice` | ВЫВОД ПОПЕРЕЧНОГО (МАГНИТНОГО) ОБМЕНА ИЗ ПОЛЯ КРИСТАЛЛА (§893, A6): коэффициент спин-спин контакта — ЧТЕНИЕ поля, |
| `baryonspin31` | 23 | `instruments`, `instruments.resolvent`, `world.slice` | СПИН-СПИН РАСЩЕПЛЕНИЕ N/Δ БАРИОНА — ЦВЕТНОЙ МАГНИТНЫЙ КОНТАКТ НА КРИСТАЛЛЕ (§887, A6): переиспользует |
| `bd6_31` | 32 | `world.core` | Ш2е: точная дискретная группа Лоренца кристалла (журнал `track31-doc` §120). |
| `bell11` | 149 | `instruments`, `instruments.closed` | БЕЛЛ НА ПРИБОРАХ ИЗ САМОГО КРИСТАЛЛА 1+1 (журнал `bell-chain-doc` шаги 16–17; перенос в goldlab — track31-doc §538). Замкнутая система … |
| `bench_crystal_engine` | 81 | `quantum.crystal_factor` | Бенчмарк единой 3-слойной системы `CrystalFactorEngine` (30–50+ цифр + 333-битные 10¹⁰⁰ резонансы). |
| `bh_crystal31` | 335 | `instruments`, `instruments.unit`, `lab.cosmo`, `world.core` | Опыт `bh_crystal31`: НАТИВНАЯ 3+1 ЧЁРНАЯ ДЫРА НА ПРИЧИННОМ ГРАФЕ ЗОЛОТОГО КРИСТАЛЛА `Z[τ]⁴` |
| `bh_interior31` | 168 | `instruments`, `instruments.unit`, `lab.cosmo`, `world.core` | Опыт `bh_interior31`: ЧЕСТНАЯ КРИСТАЛЛИЧЕСКАЯ ДИНАМИКА ВНУТРИ ГОРИЗОНТА ЧЁРНОЙ ДЫРЫ |
| `bigbang31` | 44 | `lab`, `lab.cosmo` | B1 · ЭВОЛЮЦИЯ ВСЕЛЕННОЙ (6 ЭПОХ ОТ БОЛЬШОГО ВЗРЫВА) И ГРАВИТАЦИОННОЕ РОЖДЕНИЕ ТЁМНОГО ФЕРМИОНА D (§915). |
| `bindconv31` | 27 | `instruments`, `instruments.resolvent`, `world.slice` | СХОДИМОСТЬ СВЯЗИ РЕЗОЛЬВЕНТЫ ПО ОБЛАСТИ (G9, §855): конечно-областная поправка G_N шара Неймана. |
| `break31_31` | 53 | — | РАЗРЫВ ЦВЕТНОЙ СТРУНЫ МОРЕМ В 3+1 (§750, C3/A6 — динамическое море): порог D*, где струна Корнелла дешевле пары. |
| `capture31` | 33 | `world`, `world.rules31` | A5: ДИНАМИЧЕСКИЙ РАДИАЦИОННЫЙ ЗАХВАТ e⁻ + p⁺ → H(1s) + γ НА 4D-КРИСТАЛЛЕ (§909). |
| `chainrate_31` | 70 | `world`, `world.core`, `world.iterate`, `world.stream` | ЧАСТОТА СОБЫТИЙ НА САМОЙ ДЛИННОЙ ЦЕПОЧКЕ (журнал track31-doc §561, §592): сколько событий одного вида приходится на единицу собственног… |
| `chanstops_31` | 43 | `instruments.periodic` | §304: лептон против кварка на точном приборе (спектрально, на нулевых модах кристалла). Прибор `perstops_31` (периодический кусок D + 6… |
| `charges31` | 61 | — | Н2 + Р5: какие заряды несут дислокации окна (фазон) и нет ли среди них зарядов «по модулю трети» (журнал `track31-doc` §56). |
| `chiral0` | 32 | `instruments`, `instruments.slice11`, `physics`, `physics.gap11` | κ = 0: масса без остановок (dirac-doc §68). Кварк вовсе без голой массы (m = 0, ни одной остановки) на срезе из порядка; одетый вакуум … |
| `ckmphase_31` | 23 | `instruments.mixing` | §441: откуда фазы смешивания кварков (90°, 0°). Переходы между соседними копиями нумеруются нижним номером копии k (0: копии 0–1, 1: ко… |
| `ckmsplit_31` | 30 | `instruments`, `instruments.mixing` | V_ub, V_td и J — одна неизвестная (журнал track31-doc §496). В сборке §378 (левые повороты «от тяжёлого», V = U_верх†·U_низ) точно: |
| `cleanatom31` | 33 | `instruments`, `instruments.contref`, `instruments.hinv`, `world`, `world.rules31` | G1 проверка ЧИСТОГО фазового механизма БЕЗ вставки-при-E на ЕДИНОМ движке (§711/§713, порт cleanatom31 с World.run_phase на ExchangeWor… |
| `cleanf31` | 19 | `world.unified` | Единый F на ЧИСТОМ движке (§729, шаг 3 унификации G4): вещество — марш пропагатора+обмен rules31.ExchangeWorld |
| `clock_gr31` | 250 | `instruments`, `instruments.resolvent`, `instruments.slice`, `world`, `world.core`, `world.store` | Опыт `clock_gr31`: БЕССРЕЗОВАЯ КАЛИБРОВКА ПРОЧТЕНИЯ ОТО НА 3+1 ЗОЛОТОМ КРИСТАЛЛЕ `Z[τ]⁴` |
| `color31` | 86 | `physics`, `physics.nonab`, `world`, `world.regions` | КВАНТ С «ЦВЕТОМ» В НЕАБЕЛЕВОМ ПОЛЕ ИЗ ЗАКРУТКИ (§741, A6/C3; адаптация архивного color.py gauge-doc к текущему миру regions.gold11). |
| `colorengine31` | 20 | `world`, `world.regions`, `world.rules31` | ЦВЕТ В МАРШЕ ДВИЖКА (§752, G4/C3): ExchangeWorld.single_color — механизм color31.build_W на едином движке. |
| `copyturn_31` | 43 | `instruments.thin_families` | §393: «масса — поворот на событиях копии» буквально. Проверка: выходит ли лестница поколений C(k) (§338: ×29.77, ×50.59) без правила «6… |
| `cosmo_dark31` | 148 | `instruments`, `instruments.dark`, `instruments.jitter`, `instruments.masses`, `instruments.thin_families`, `instruments.unit`… | B1 · КОСМОЛОГИЯ, ТЁМНАЯ ЭНЕРГИЯ 3+1 И СТРУКТУРНАЯ ТЁМНАЯ МАТЕРИЯ (§914). |
| `cov_slice` | 38 | `instruments`, `instruments.slice11`, `physics`, `physics.gap11` | Ковариантность лёгких кварков на срезе (dirac-doc §67). Равновременная постановка выбирает систему отсчёта; физика от выбора зависеть н… |
| `crossmix_31` | 21 | `instruments.mixing` | §376 (М-г): «перекрёстный поворот» между соседними копиями — сосчитан на кристалле тем же счётом мест, что C(k) автомата (`instruments.… |
| `crystal_four_ideas` | 360 | — | Экспериментальная проверка 4 кристаллических идей факторизации (включая стресс-тест 300–333 бит / 10^100): |
| `crystal_resonance10` | 529 | — | Экспериментальная проверка 10 теорий резонанса на золотом кристалле Z[τ] для факторизации N = p·q. |
| `darkcand_31` | 34 | `instruments`, `instruments.masses`, `instruments.spinor10`, `instruments.unit` | КАНДИДАТ В ТЁМНУЮ МАТЕРИЮ «ЕСТЬ ФАЗА, НЕТ ЗАРЯДА» (журнал track31-doc §554, §560): состояния события, синглетные по СМ, но не по полной… |
| `diffract31` | 39 | `world.core` | ДИФРАКЦИЯ ОКНА (§607, §694–695): огибающая = /Фурье окна-шара тени/², счёт по ТЕНЯМ (шар тени = апертура, |
| `dirac_full_crystal31` | 39 | `physics.lattice_qm`, `world.slice` | Полный Дирак на кристалле — точный no-pair метод (перенос dirac31/levels31/zeeman31, блок G, §653). |
| `dirachelicity31` | 30 | `world.mir31`, `world.threads` | СПИРАЛЬНОСТЬ В РЕАЛЬНОМ ПРОСТРАНСТВЕ — НАПРАВЛЕННЫЙ СПИНОРНЫЙ ПАКЕТ С ИНЕРЦИЕЙ (§828, C5 закрыт). |
| `disp11` | 41 | `world`, `world.core`, `world.regions` | Прибор дисперсии (трек 1+1, А3): без источников и подгонки пакетов. Запаздывающий пропагатор K (сумма цепочек) усредняется по всем пара… |
| `divergence_31` | 33 | `instruments.jitter`, `world.core` | §451: «сошлось / разошлось» в порядке. Событие x «сошлось», если у него есть предок под итератором: x/τ — тоже событие (тень предка −τ·… |
| `dz_31` | 25 | — | §318: правило D = 2Z, разобранное по плоскостям. Поворот с сохранённым цветом: цвет j ↔ антицвет j (все три цветовых бита наоборот), од… |
| `equiv11_31` | 22 | `world`, `world.mir` | §467: равенство инертной и тяжёлой массы счётом (план I.6). Срез 1+1 из ядра (world/mir.py), оператор порядка. |
| `ewscale_31` | 18 | `physics.sm_running` | §444, G15 §906: масштаб электрослабой ломки без поля Хиггса — из самих дираковских поворотов (почти целиком топ). |
| `fciconv31` | 26 | `instruments`, `instruments.resolvent`, `world.slice` | СХОДИМОСТЬ FCI-ПРИБОРА резольвенты (G7, §854): связь H/He по R (конечная область) и nb (базис орбиталей). |
| `frame_symmetry31` | 57 | `world`, `world.core`, `world.rules31` | СИСТЕМА ОТСЧЁТА ИЗ СИММЕТРИИ КРИСТАЛЛА (§779): радар канонической цепи (ось через центр окна) читает ПОКОЙ |
| `gap_chain` | 31 | `physics`, `physics.gap11` | Лёгкие кварки, шаг 2: уравнение щели (одетый вакуум) на СРЕЗЕ — слое событий золотого кристалла (три расстояния в отношении τ). |
| `gen_code_map` | 270 | — | Генератор полной AST-карты кода проекта (`docs/КАРТА-КОДА.md`). |
| `gen_paper4_figs` | 180 | — | Генерация векторных PDF-графиков (fig10–fig12) для Paper IV (`papers/paper4_yang_mills_crystal.tex`). |
| `gold31` | 18 | `world.core` | Ш3: два «золотых умножения» мира и что они дают (журнал `track31-doc` §121). |
| `gwpair_31` | 54 | — | ИЗЛУЧЕНИЕ ДВОЙНОЙ ИЗ СЧЁТА ЗВЕНЬЕВ (журнал track31-doc §557–§559). Волна не вкладывается: поле в далёкой точке — счёт событий источника… |
| `gwworld_31` | 44 | `world`, `world.slice`, `world.store` | ВОЛНА НА САМОМ МИРЕ (журнал track31-doc §559, §565). Два шага, которые отделяли опыт `gwpair31` (ядро на конусе, гладкие линии) от мира… |
| `gwzonefast_31` | 146 | `world`, `world.core`, `world.mir31`, `world.stream` | ВОЛНА ТЯГОТЕНИЯ В ВОЛНОВОЙ ЗОНЕ — тот же счёт, что `gwzone_31` (журнал §565–§566; задание расчётной сессии C), быстрым путём и с честно… |
| `h2show_crystal31` | 69 | `instruments`, `instruments.resolvent`, `world.slice` | Показ: молекула H₂ НА КРИСТАЛЛЕ в 3D — ЧИТАЕТ ИЗ ПРИБОРА-РЕЗОЛЬВЕНТЫ (§869, G28, перенос со slice-inline). |
| `halo_11` | 29 | `world.stream` | ТЯГОТЕЮТ ЛИ ВСЕ ЦЕПОЧКИ ЧАСТИЦЫ — ГАЛО? (журнал track31-doc §584). Частица — сумма по цепочкам: ½ за шаг, −m²/ρ за остановку (поворот м… |
| `heconv31` | 29 | `instruments`, `instruments.resolvent`, `world.slice` | ТОЧНОСТЬ ГЕЛИЯ — РЫЧАГ ПОЛОСЫ Kres ЧЕРЕЗ ПЛОТНОСТЬ rho (G19, §857): НЕ сходится к непрерывному (негативный результат). |
| `heengine31` | 29 | `world`, `world.rules31` | ЦВЕТНОЙ ГЕЛИЙ — МНОГОКВАРКОВЫЙ МАРШ НА ДВИЖКЕ (§801, G4/C3): 2 кварка + цветной источник Zc, глюонный обмен |
| `helicity31` | 38 | `instruments.lattice` | СПИРАЛЬНОСТЬ = РЕМЕНЬ + ИНЕРЦИЯ (§827, C5): спин-импульсная связь σ·p (спинорная структура, ремень Дирака |
| `higgs_lambda0_31` | 30 | `physics.sm_running` | §471, §506: бозон 125 — у тени нет потенциала внутри окна (тени событий кристалла распределены в окне равномерно — теорема о равнораспр… |
| `hom_crystal31` | 103 | `instruments.packet`, `world.compute`, `world.core` | Трек 3+1, кристалл-показ (G23): опыт Хонга — Оу — Манделя на причинном золотом кристалле 1+1 (`world/core.crystal`). |
| `jchoice31` | 108 | `instruments.so10` | ВЫБОР КОМПЛЕКСНОЙ СТРУКТУРЫ — КАЛИБРОВКА, НЕ ФИЗИЧЕСКИЙ ВЫБОР (§748, C3; закрывает «правило одной J из орбиты 120»). |
| `jitter_31` | 16 | `instruments.jitter` | §448: дрожь счёта для Λ на чистом кристалле. Наблюдатель не знает своей тени ⇒ не знает, какое он из событий кристалла с той же видимой… |
| `k4_31` | 91 | — | К4: поле тонкой тени SU(4) на связях и выделение цвета (§87; восстановлено из архива §743, A6/C3). |
| `k6_31` | 65 | `instruments.so10` | К6: что ломает SU(4)×SU(2)_A×SU(2)_B (Пати—Салам из окна R⁴⊕R⁶) до Стандартной модели (§79; восстановлено из архива §742, A6/C3). |
| `kinrho31` | 22 | `world`, `world.regions`, `world.rules31` | G14 кинетика ρ-КОВАРИАНТНА (§700, воспроизводит dirac-doc §34 точно) НА ЕДИНОМ ДВИЖКЕ ExchangeWorld.level (§738, порт канона World.leve… |
| `lepnu_31` | 83 | `instruments.masses`, `instruments.thin_families`, `physics.sm_running` | §354: множитель лептонов и недостача у нейтрино — одно число: пара вакуума стоит на 80 = 4·20 ступеней выше заряженных лептонов. |
| `lepsum_11` | 53 | `world.core` | СДВИГ ЛЕПТОНОВ В СУММЕ ПО ЦЕПОЧКАМ (журнал track31-doc §556, §564). Поворот массы — три элементарных бивектора, по одному на цветовую п… |
| `lepton_rules_31` | 30 | `instruments`, `instruments.masses`, `instruments.thin_families` | §356: перебор правил лептона в автомате масс (`instruments.masses`, §355). Сдвиг один на три поколения и на пару вакуума (§354, §355): … |
| `leptshift_31` | 48 | `instruments`, `instruments.masses` | §382: лептонный сдвиг ×1.24 — правило «зерно лестницы = наведённое зерно цветовой орбиты её поворота». |
| `liengine31` | 30 | `world`, `world.rules31` | ЦВЕТНОЙ ЛИТИЙ — МНОГОКВАРКОВЫЙ МАРШ НА ДВИЖКЕ (§803, G4/C3): 3 кварка + цветной источник Zc, глюонный обмен |
| `masses_31` | 33 | `instruments`, `instruments.masses`, `instruments.spinor10`, `instruments.thin_families`, `world.core`, `world.iterate`… | МАССЫ С КРИСТАЛЛА целиком (instruments/masses.py, thin_families.py, spinor10.py) — замена fam3_31, masses11_31, rules_31, unit_species_… |
| `maxwell31` | 32 | `world`, `world.regions`, `world.rules31` | C2 □A=J ИЗ ЗАКОНА ТРУБКИ — статический предел на чистом кристалле (§879, без среза). |
| `meet2_31` | 48 | `instruments.thin_families` | §341: C(k) и «две встречи через вакуум» (§320–321, §325, §333). Поворот — две встречи с вакуумом: состояние «до» и состояние «после» ле… |
| `meetmass_31` | 26 | `instruments.thin_families` | §395: масса от встречи двух цепочек (Ц4) — счёт C(k) как встречи. Нить, идущая в плоскости P = (t, x₁), меняет тень только в P′; её тен… |
| `mf_single31` | 38 | `world`, `world.regions`, `world.rules31` | MATRIX-FREE одна частица (§733/734, вопрос «нужны ли амплитуды или достаточно порядка»). |
| `mini_gnfs_4d` | 473 | `quantum.crystal_factor` | 4D/10D Алгебраическое Решето Числовых Полей (Мини-GNFS степени d=3) с теневым сжатием E_perp! |
| `mir_31` | 27 | `world`, `world.mir` | §463 (поправка §466): срез 1+1 из ядра (`world/mir.py`) — что выходит само. Цепочка — правило окна с точным τ (200 событий), оператор п… |
| `mirror_31` | 67 | `instruments.masses`, `instruments.thin_families`, `physics.sm_running` | §349: верх — зеркало низа относительно лестницы вакуума: числа 10 и 2/3 у верха (§339, §342) сводятся к целым канона 20 и 4. |
| `mixroot_31` | 16 | `instruments`, `instruments.masses` | §360: смешивание как «корень отношения мест» на массах автомата (`instruments.masses`, §355). «Корень — физическое действие»: амплитуда… |
| `modeevolve31` | 32 | `instruments`, `instruments.resolvent`, `world.slice` | ЭВОЛЮЦИЯ НА МОДАХ РЕЗОЛЬВЕНТЫ — кристалл-нативная динамика БЕЗ N³ и БЕЗ среза-динамики (перенос механизма mir.evolve). |
| `molengine31` | 41 | `instruments`, `instruments.resolvent`, `world`, `world.rules31`, `world.slice` | H₂ / КВАРКОНИЙ — ПРИБОРЫ РЕЗОЛЬВЕНТЫ + МАРШ, КОНСОЛИДАЦИЯ (§807, G25): молекула H₂ (2 ядра+2e) и кварконий |
| `moving_source31` | 40 | `world`, `world.rules31` | A7: ДВИЖУЩИЙСЯ ИСТОЧНИК ПОЛЯ И ВЫВОД 4-СКОРОСТИ u_s ЧИСТО ИЗ ПРИЧИННОГО ПОРЯДКА (§909). |
| `mutau_31` | 34 | `instruments.mixing` | §381: откуда симметрия μ ↔ τ в вакууме нейтрино — из перекрытий семейств кристалла (без входа). |
| `nonab31` | 24 | `physics`, `physics.nonab` | YM ИЗ ЗАКРУТКИ — геометрическое калибровочное поле (§740, A6/C3, восстановлено из архива gauge-doc). |
| `observer_crystal31` | 99 | `instruments.packet`, `world`, `world.engine`, `world.regions` | Трек 3+1, кристалл-показ (G23): двухщелевой опыт с наблюдателем и стирателем на причинном кристалле (`ExchangeWorld.packet_march`). |
| `orbit_31` | 139 | `instruments.thin_families`, `world.threads` | Орбиты поворота: из алгебры и из динамики тонкого оператора — проверка правила §382–383 («масса читается от зерна, которое наводят моды… |
| `packet31` | 38 | `instruments.dispersion`, `world`, `world.order`, `world.propagator`, `world.regions` | ПАКЕТ НА ПРОПАГАТОРЕ (§737, C8 остаток): держит ли пакет импульс — групповая скорость из точной дисперсии ω(k). |
| `pair_emulate` | 42 | — | А2, проверка прибора: непрерывная пара тем же «прибором», что на кристалле. Две частицы на плоскости (x₁, x₂): H = ω₁(p₁) + ω₂(p₂) + F/… |
| `pair_nopair11` | 169 | `instruments.spectra`, `world`, `world.core`, `world.propagator`, `world.regions` | [pair_nopair11: А2 после Швингера — вакуум заполнен (вариант 3): каждая частица идёт только положительной частью, K₊ = c·W₊·θ(Δt) (SJ),… |
| `pairdisp31` | 70 | `world`, `world.engine`, `world.regions` | ДВЕ ДВИЖУЩИЕСЯ ЧАСТИЦЫ 3+1 НА МАРШЕ `ExchangeWorld.pair_bloch` (D2 §900): |
| `pairs11_order` | 85 | `world`, `world.mir` | §490 (было §470): рождение пар в 1+1 на операторе порядка — мера без перескока через край зоны. |
| `pairs31_count` | 63 | `instruments`, `instruments.emission`, `world.core` | РОЖДЕНИЕ ПАР В 3+1 СЧЁТОМ ПО ПАРАМ — РЕЗКИЙ ПОРОГ 2m = ω (журнал track31-doc §591, D1 §900). Без моря, без среза, без конуса. |
| `pairs31_schw` | 103 | `world`, `world.core`, `world.mir`, `world.mir31`, `world.threads` | §491 (было §462, §469): рождение пар из моря в 3+1 на операторе порядка — почему на срезе «нить = равные прочие координаты» закон Швинг… |
| `pdecay_31` | 60 | `instruments.masses`, `physics`, `physics.pdg` | §368 (A2): распад протона — жёсткий тест картины. Что в кристалле может нарушить барионное число, на каком масштабе и сколько тогда жив… |
| `periodic_table31` | 78 | `instruments`, `instruments.resolvent`, `lab`, `lab.orderworlds` | Выращивание 1–2 периодов таблицы Менделеева (Z=1..10: H, He, Li, Be, B, C, N, O, F, Ne) |
| `poisson31` | 36 | `instruments`, `instruments.resolvent`, `instruments.slice`, `physics.reference`, `world.slice` | Сверка поля из порядка = точное поле шара Неймана (poisson31, §7/§660–662) — НА ДВИЖКОВОЙ РЕЗОЛЬВЕНТЕ. |
| `propagator31` | 49 | `instruments.dispersion`, `world`, `world.order`, `world.propagator`, `world.regions` | Пропагатор на чистом порядке в 3+1 (world.propagator; журнал track31-doc §3–§4, §495): частица — вес на сравнимую пару, интервал — счёт… |
| `qcd11_31` | 71 | `physics.gauge11` | §367 (Д4 в 1+1): цвет на кристалле полным счётом — SU(2) и SU(3) с кварками в 1+1, без среднего поля (продолжение `schwed_31`, §364). |
| `qcd31_31` | 19 | `physics`, `physics.qcd31` | КХД 3+1 ОДНОЙ СБОРКОЙ (§751, physics/qcd31.py — как mir.py для 1+1): динамическая масса ИЗ УРАВНЕНИЯ ЩЕЛИ (gap11, |
| `qcdcornell31` | 32 | `instruments`, `instruments.unit`, `physics`, `physics.sm_running` | СТАТИЧЕСКИЙ СКЕЛЕТ КХД 3+1 ИЗ КРИСТАЛЛА: Кулон (Гаусс K⁻², из выведенной связи) + струна (YM-магнитная, из ym31) (§748, C3/A6). |
| `qqengine31` | 42 | `instruments`, `instruments.resolvent`, `world`, `world.rules31`, `world.slice` | ЦВЕТНОЙ ПАРНЫЙ МАРШ — КВАРКОНИЙ q-q̄ НА ДВИЖКЕ (§797, G4/C3): глюонный обмен = цветной Кулон −C_F·α_s/r. |
| `quantum_computer31` | 419 | `quantum` | Полная сквозная верификация 10D квантового компьютера на золотом кристалле Z[τ]¹⁰ (ρ* = τ⁻³). |
| `renou11` | 105 | `instruments`, `instruments.closed` | СЕТЬ RENOU НА НАШЕМ МИРЕ (1+1; журнал `bell-chain-doc` шаги 3, 18, 20; перенос в goldlab — track31-doc §573). Нужны ли миру комплексные… |
| `renounet11` | 111 | `instruments`, `instruments.closed` | СЕТЬ RENOU БЕЗ ПОДПОРОК НА НАШЕМ МИРЕ (журнал `bell-chain-doc` шаг 20, `fullnet.py` архива; track31-doc §574). Два настоящих источника,… |
| `renounet31` | 120 | `instruments`, `instruments.closed` | СЕТЬ RENOU БЕЗ ПОДПОРОК В 3+1 НА НАШЕМ МИРЕ (перенос renounet11/§574 в 3+1, блок G, §654; по образцу bell11 DIM=4 / bell31 §540). |
| `retard11_31` | 29 | — | §363 (Н3): запаздывание поля в 1+1 — поправка или нет? Поле заряда из порядка (`field11`): ½ за каждое событие источника в прошлом кону… |
| `rim3sea_31` | 84 | `instruments.masses`, `instruments.thin_families` | §344: обода одним правилом — три обода по критерию §330 (фаза части 15 к части 10 — от нулевых мод, 0°; относительные знаки ободов — от… |
| `rimsign_31` | 14 | — | §330: М-д — знак частей 15 на ободах: вход или нет. Варианты: фаза части 15 к части 10 (0° — нулевые моды, 90° — замок моря §248) × отн… |
| `salpeter_ref` | 15 | `physics.reference` | Эталон для А2 (отдача ядра): две частицы без пар (вакуум заполнен), мгновенный линейный потенциал 1+1: |
| `scale_31` | 26 | `instruments.unit`, `physics.sm_running` | §322: масштаб масс и вакуум. Зерно кристалла задают наведённые вакуумом связи — α и G из одной башни мод (§205, `ad_31`): обрезка M_зер… |
| `scatshow_crystal31` | 82 | `instruments.packet`, `world`, `world.engine`, `world.regions` | Трек 3+1, кристалл-показ (G23): рассеяние пакета на центре Юкавы на причинном кристалле (`ExchangeWorld.packet_march`). |
| `scatter11` | 55 | `instruments.vacuum11`, `world`, `world.regions` | Трек 1+1, В7: рассеяние частица–частица. Две тяжёлые частицы (масса из порядка, k = 0) летят навстречу с импульсами ±p; между ними — от… |
| `scatter31_order` | 119 | `world`, `world.core`, `world.mir31`, `world.threads` | §492: столкновение в 3+1 — одна частица рассеивается на тяжёлой неподвижной мишени; поле мишени — счёт связей её событий в прошлом кону… |
| `scatter_emulate` | 24 | — | В7, эталон тем же «прибором»: две частицы в непрерывной среде, √(p₁² + m²) + √(p₂² + m²) + g²e^{−μ/x₁ − x₂/}/2μ; источники — те же гаус… |
| `schwed_31` | 42 | `physics.gauge11` | §364: модель Швингера на кристалле полным многочастичным счётом — без среднего поля и без RPA (ср. §69 `schwslice11`, §52–53 `schwinger… |
| `sea31_31` | 25 | `physics`, `physics.qcd31` | МОРЕ В 3+1 — ДИНАМИЧЕСКИЕ КВАРКИ ЭКРАНИРУЮТ СТРУНУ (§754, G4/C3): разрыв струны из динамики, потенциал выходит на полку. |
| `sea_det31` | 43 | `physics`, `physics.sea_hmc`, `physics.ym` | ФЕРМИОННЫЙ ДЕТЕРМИНАНТ В АНСАМБЛЕ — полная динамика моря методом перевзвешивания (§755, G4/C3). |
| `sea_hmc31` | 36 | `physics`, `physics.sea_hmc`, `physics.ym` | ПОЛНАЯ ДИНАМИКА МОРЯ — HMC с фермионным детерминантом (§755, G4/C3): динамические кварки в ансамбле глюонного поля. |
| `seadet31` | 22 | `world`, `world.core`, `world.order`, `world.propagator` | ФЕРМИОННАЯ СТАТИСТИКА И ДЕТЕРМИНАНТ НА ПОРЯДКЕ (§783, C3 шаг 2). Море = замкнутые петли с фермионным знаком (−). |
| `seaengine31` | 29 | `physics`, `physics.ymcrystal`, `world`, `world.rules31` | ПОЛНАЯ КХД В ДВИЖКЕ — САМОДЕЙСТВИЕ + МОРЕ (§787, C3→G4): динамическое YM-поле весится фермионным det M[U] |
| `sealoop31` | 21 | `world`, `world.core`, `world.order`, `world.propagator` | КРИСТАЛЛ-НАТИВНОЕ МОРЕ: ОБЕ ВЕТВИ ВРЕМЕНИ НА ПОРЯДКЕ (§782, C3 шаг 1). Порядок ацикличен → запаздывающий марш |
| `seamc31` | 34 | `physics`, `physics.ymcrystal`, `world`, `world.regions` | ДИНАМИЧЕСКОЕ МОРЕ НА КРИСТАЛЛЕ ТОЧНЫМ det-Metropolis (§786, C3). Прямое семплирование динамического ансамбля: |
| `seaprof_31` | 131 | `instruments.masses`, `instruments.thin_families` | §347: какой профиль части 15 выбирает море — не три обода, а весь профиль по типам меток (вопрос §344: обода пока не выбираются одним п… |
| `seareact31` | 27 | `physics`, `physics.ymcrystal`, `world`, `world.regions` | ОБРАТНАЯ РЕАКЦИЯ МОРЯ НА ПОЛЕ НА КРИСТАЛЛЕ (§784, C3 шаг 3). Фермионный детерминант det M[U] (ymcrystal.fermion_M, |
| `shadow_factor_probe` | 145 | `quantum.crystal_factor` | Опыт по теневой части кристалла E_perp (сопряжение Галуа τ -> -1/τ, сжатие осей skewness и LLL). |
| `slice_order` | 27 | `instruments.slice11`, `physics`, `physics.gap11` | Срез целиком из порядка (лёгкие кварки, шаг 3; dirac-doc §65). Без координат кристалла: |
| `slicerank_31` | 30 | — | МАТЕРИЯ ВЛОЖЕНИЯ ПРИ ШЕСТИ НАПРАВЛЕНИЯХ ТЕНИ (журнал track31-doc §585; к `slice-doc` §6–§7). Статический сферический срез в R^{1,3+N}: … |
| `slicings31` | 31 | `world.stream` | B2 ДВЕ НАРЕЗКИ (§602): layers() (t=const) против уровней высоты (самая длинная цепь от события-начала, ≈τ=const). |
| `sortdepth_31` | 43 | `instruments.masses`, `instruments.thin_families` | §377: «каждый сорт меряет глубину по своим пустым плоскостям» — одно правило сразу для смешивания (CKM) и лептонного сдвига (×1.24), бе… |
| `spectrum_crystal31` | 79 | `world.slice` | C8 — точность кинетики кристалла: свободный спектр среза против ТОЧНОГО спектра шара Неймана + геометрия среза (§675). |
| `spin31` | 25 | `world`, `world.regions`, `world.rules31` | СПИН НА ЕДИНОМ ДВИЖКЕ (§735, доработка G4): канонический член Паули σ·∇U (World/atom31f §36, восстановлен §685) |
| `spinhelium31` | 26 | `world`, `world.regions`, `world.rules31` | СПИНОВЫЙ ГЕЛИЙ — МНОГОКВАРКОВЫЙ СПИН-ОРБИТА (§838/§839, G13). ExchangeWorld.helium_spin: 2 электрона, КАЖДЫЙ |
| `spinlithium31` | 26 | `world`, `world.regions`, `world.rules31` | СПИНОВЫЙ ЛИТИЙ — МНОГОКВАРКОВЫЙ СПИН P³ (§841, G13). ExchangeWorld.lithium_spin: 3 электрона, КАЖДЫЙ 2-спинор, |
| `spinorbit31` | 29 | `instruments`, `instruments.resolvent` | СТАЦИОНАРНЫЙ СПИН-ОРБИТА РЕЗОЛЬВЕНТОЙ (§819/G13): спин-сдвиг 2-го порядка Паули БЕЗ частотного предела pencil (§771). |
| `spinorder31` | 45 | `world`, `world.orderobs`, `world.regions` | КИРПИЧ СПИНА ИЗ ПОРЯДКА (§38 dirac-doc / §821, G13): cos угла при ядре между сравнимыми событиями читается ИЗ ПОРЯДКА |
| `spinorfree31` | 39 | `world`, `world.regions`, `world.rules31` | СВОБОДНЫЙ СПИНОРНЫЙ ПАКЕТ НА КРИСТАЛЛЕ — СПИРАЛЬНОСТЬ СОХРАНЕНА (C5/G13 консолидация §832). |
| `spinpair31` | 36 | `world`, `world.regions`, `world.rules31` | СПИНОВАЯ ПАРА — СПИН-ОБМЕН, СИНГЛЕТ НИЖЕ ТРИПЛЕТА (§842, G13). ExchangeWorld.pair_spin: 2 частицы КАЖДЫЙ 2-спинор, |
| `spinproj31` | 35 | `world`, `world.regions`, `world.rules31` | СИНГЛЕТ/ТРИПЛЕТ ПРОЕКЦИЯ — много-фермионная спиновая структура (§840, G13). ExchangeWorld.helium_spin(spin_proj='all', |
| `spinstat31` | 46 | `instruments.lattice`, `world`, `world.order`, `world.propagator`, `world.regions` | СПИН-СТАТИСТИКА НА КРИСТАЛЛЕ (maxwell-doc §23/§24 / §822/§823, C4) — ОБЕ половины: |
| `step10d_31` | 16 | `instruments.masses` | §358: «вакуума нет — есть шаг на копию глубже во всём 10D окне» (мысль пользователя, 11 нояб.). Ступень 20 = 2 × 10 осей: окно копии уж… |
| `stringengine31` | 26 | `world`, `world.rules31` | СТРУНА НА КРИСТАЛЛЕ — КОНФАЙНМЕНТ ИЗ ЗАСЕЛЁННЫХ ИСТОЧНИКОВ (§790–795, C3): статический потенциал V(R) кварк-антикварк |
| `swapcol_31` | 21 | — | §439: почему нить натяжения (счёт несравнимых событий) есть у цвета и нет у заряда. Правило канона 06 / §412: множитель счёта несравним… |
| `tbmvac_31` | 38 | `instruments.mixing` | §380: смешивание нейтрино из «вакуума без метки» + лестницы копий заряженных лептонов — полная проверка. |
| `threads_order31` | 125 | `world.core` | §396: нити из порядка — полнота. Срез t = 0 куска 3+1 (только для выбора антицепи); расстояние между событиями среза — из счёта общего … |
| `transfer_31` | 29 | `instruments.thin_families` | §409: оператор переноса итератора ×τ на тонком мире (открытая система) и что из него выходит. |
| `tt31` | 19 | — | Д2л: жёсткость для гравитационных волн — поперечно-бесследовая мода h_xy (журнал `track31-doc` §129). |
| `two_body_wc` | 152 | `instruments`, `instruments.dispersion`, `instruments.hinv`, `world`, `world.regions`, `world.rules31` | Ф8, второй шаг: взаимодействие — обмен светом по связям между событиями двух частиц (модель Вика–Каткоски: скаляры, обменивающиеся безм… |
| `twoslit_crystal31` | 91 | `instruments.packet`, `world`, `world.engine`, `world.regions` | Трек 3+1, кристалл-показ (G23): двухщелевой опыт на причинном кристалле (`ExchangeWorld.packet_march`). |
| `unified11` | 71 | `instruments`, `instruments.masses`, `world.lab`, `world.mir`, `world.particle` | ПРОБНИК ЕДИНОГО ОПЕРАТОРА F (1+1, world/lab.Lab11; журнал §626, план IV). |
| `unified31` | 100 | `instruments`, `instruments.resolvent`, `instruments.slice`, `world`, `world.law`, `world.mir`… | ПРОБНИК САМОСОГЛАСОВАННОСТИ F НА НАСТОЯЩЕМ СРЕЗЕ 3+1 (world/lab.Lab31, мир31; план IV, журнал §628). |
| `updown_31` | 38 | `instruments.spinor10` | §434: почему низ платит на «до», а верх на «после». Алгебра 16 (пять битов тени: плоскости 0, 1 — слабые/толстые, 2, 3, 4 — цвет), дира… |
| `vacladder_31` | 35 | `instruments.masses`, `physics.sm_running` | §351: лестница вакуума точно — тем же счётом мест, что C(k) у низа (§338, §341). Зеркало верха (§349) держится на «ступень вакуума — ро… |
| `vacuum31` | 50 | `world`, `world.order`, `world.propagator`, `world.regions` | Вакуум 3+1 из порядка (журнал track31-doc §502, §504): Соркин — Джонстон на нашем пропагаторе. K — «J0(mτ̂) на сравнимую пару» (запазды… |
| `vacuum_31` | 42 | `instruments.unit`, `physics.sm_running` | §325: масса как обмен с вакуумом — сборка без свободной шкалы. Вакуум — пустое состояние (все 5 битов пусты), живущее на самом кристалл… |
| `w4_31` | 55 | — | W4: частица с индексом тени — вершина слабого поля (журнал `track31-doc` §66). |
| `weakengine31` | 65 | `instruments.so10`, `world`, `world.rules31` | СЛАБЫЙ МАРШ — ПОЛНЫЙ КИРАЛЬНЫЙ V−A + МАССИВНЫЙ W/Z ОБМЕН (G15 §895/§905): |
| `where31` | 65 | — | Где хранятся «биты» и почему сочетания такие (журнал `track31-doc` §61; вопрос 23 окт.: «это движок правил SO(10) — где он хранится, в … |
| `world_show31` | 28 | `world.core` | ПОКАЗАТЬ БОЛЬШОЙ МИР ДЁШЕВО (§777/§780): только формула кристалла (событие ⟺ тень в шаре), БЕЗ приборов/марша. |
| `world_then_read31` | 42 | `instruments`, `instruments.resolvent`, `lab`, `lab.play`, `world`, `world.regions`… | МИР ИДЁТ БЕЗ ЧТЕНИЯ, ЧТЕНИЕ ПО ТРЕБОВАНИЮ (§777/§778/G22): принцип «квантовая корреляция — эмерджентное чтение счёта, |
| `ym31` | 74 | `physics.ym` | ЯНГ — МИЛЛС SU(3) на решётке счёта — конфайнмент из самодействия глюонов и закон для трёх кварков (§18; восстановлено из архива §742, A… |
| `ym_fss31` | 179 | `physics`, `physics.ym`, `physics.ymcrystal`, `world`, `world.rules31` | Тест конечно-размерного масштабирования (Finite-Size Scaling + гистерезис + кумулянт Биндера) |
| `ym_lambda31` | 46 | `instruments`, `instruments.unit`, `physics`, `physics.sm_running` | АБСОЛЮТНАЯ СВЯЗЬ ИЗ ГЕОМЕТРИИ — СОГЛАСОВАНА с бегом с ПОЛЯМИ КРИСТАЛЛА (§873, разрешение §872; трубка YM / A4). |
| `ym_massgap31` | 128 | `physics`, `physics.ym`, `physics.ymcrystal`, `world`, `world.rules31` | Живой замер массовой щели Янга–Миллса (глюбол 0⁺⁺, Δ > 0) на причинном графе 3+1 золотого кристалла. |
| `ym_rg_flow31` | 174 | `physics`, `physics.ym`, `physics.ymcrystal`, `scripts.ym_fss31`, `world`, `world.rules31` | Численный тест Открытой Леммы 1 (честный MCRG-поток Δβ(β) > 0 и Creutz-натяжение σ_eff > 0) |
| `ymengine31` | 24 | `physics`, `physics.ymcrystal`, `world`, `world.regions`, `world.rules31` | САМОДЕЙСТВИЕ YM В МАРШЕ ДВИЖКА (§753, G4/C3): динамическое поле живёт по своим уравнениям (тепловая баня на причинных ромбах, |
| `ymgeom31` | 155 | `instruments`, `instruments.unit`, `physics`, `physics.sm_running`, `physics.ym`, `world`… | YM ИЗ ГЕОМЕТРИИ: β из тени кристалла (§97 + выведенная единица) + ДИНАМИКА НА СВЯЗЯХ КРИСТАЛЛА (§746, A6/C3). |
| `ymself31` | 72 | `instruments.so10`, `physics`, `physics.nonab` | САМОДЕЙСТВИЕ YM — петля Вильсона в поле из закрутки (§741, A6/C3; physics/nonab.py). |
| `ymtube_crystal31` | 89 | `physics`, `physics.ym`, `physics.ymcrystal`, `world`, `world.rules31` | КАРТА ТРУБКИ E² ИЗ ДИНАМИКИ КРИСТАЛЛА (§875–876, трубка YM) — РАБОЧАЯ МЕТОДИКА ymtube31 (§29), перенесённая на причинный граф. |

## 9. Веб-интерфейс Студии (`goldlab/goldlab/lab/ui/`) — `6` файлов

| Файл | Строк | Компоненты / API-эндпоинты |
|---|---:|---|
| `ctor-scenes.js` | 271 | классы: `LabCtor`, `LabScenes` ; API: `/api/cancel/`, `/api/job/`, `/api/lab`, `/api/lab/describe`, `/api/lab/run`, `/api/run`… |
| `prototypes.js` | 216 | классы: `LabArbiter`, `LabCache`, `LabSupercond` ; API: `/api/proto/arbiter`, `/api/proto/cache`, `/api/proto/superconductor` |
| `pult.js` | 331 | классы: `LabPult` ; API: `/api/catalog`, `/api/instruments`, `/api/jobs`, `/api/run`, `/api/run/`, `/api/runs`… |
| `qc.js` | 479 | классы: `LabQC` ; API: `/api/qc/info`, `/api/qc/run` |
| `studio.html` | 1680 | классы: `View` ; API: `/api/compute`, `/api/crystal`, `/api/play/atom`, `/api/play/blackhole`, `/api/play/catalog`, `/api/play/collide`… |
| `vol3.js` | 83 | классы: `Vol3` |
