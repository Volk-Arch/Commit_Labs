/* Bilateral RU <-> EN localization for Golden Crystal Studio (light DOM + all Shadow DOM tabs).
   Stores original Russian strings in a WeakMap so switching RU <-> EN is instant and lossless. */
(function(){
  const ORIG_TEXT = new WeakMap();
  const ORIG_ATTR = new WeakMap();
  const EXACT = {};
  const SUBSTR = [];

  function addExact(map){ Object.assign(EXACT, map); }
  function addSub(pairs){ for (const p of pairs) SUBSTR.push(p); }

  addExact({
    'Лаборатория золотого мира τ': 'Golden World Laboratory τ',
    'Лаборатория золотого мира': 'Golden World Laboratory',
    'Интерактивный 3D-симулятор на 10D золотом квазикристалле Z[τ]¹⁰: от кварков и атомов до чёрных дыр, Большого взрыва и квантового ПК.':
      'Interactive 3D simulator on a 10D golden quasicrystal Z[τ]¹⁰: from quarks & atoms to black holes, Big Bang, and a 10D quantum computer.',
    'Авто (GPU)': 'Auto (GPU)',
    'ℹ о проекте': 'ℹ About',
    '◐ тема': '◐ Theme',
    'Скрыть': 'Hide',
    '🌌 Симулятор 3D': '🌌 3D Simulator',
    '⚛ Квантовый ПК': '⚛ Quantum PC',
    '🎬 3D-опыты': '🎬 3D Shows',
    '🧪 Тесты (209)': '🧪 Tests (209)',
    '📊 Числа природы': '📊 Nature Numbers',
    '🧩 Прототипы': '🧩 Prototypes',
    'Режим 3D-симулятора': '3D Simulator Mode',
    'Частицы': 'Particles', 'Атомы': 'Atoms', 'Коллайдер': 'Collider',
    'Дыра': 'Black Hole', 'Космос': 'Cosmos', 'Кристалл': 'Crystal',
    'частицы': 'particles', 'атомы 3+1': 'atoms 3+1', 'коллайдер': 'collider',
    'чёрная дыра': 'black hole', 'космос': 'cosmos', 'кристалл': 'crystal',
    'Живой 3D-мир частиц': 'Live 3D Particle World',
    '▶ Запустить мир': '▶ Start World', '▶ Продолжить мир': '▶ Resume World',
    '⏸ Пауза': '⏸ Pause', 'Шаг': 'Step', 'Сброс': 'Reset',
    '∞ бесконечный мир (O(1) память)': '∞ infinite world (O(1) memory)',
    'граница': 'boundary', 'тор (замкнут)': 'torus (periodic)', 'стенки': 'walls', 'открытый': 'open',
    'Готовые сборки (кладут на сцену)': 'Quick presets (place on scene)',
    'протон (R+G+B)': 'proton (R+G+B)', 'кварки R+R+R ✗': 'quarks R+R+R ✗',
    'атом H': 'H atom', 'вода H₂O': 'water H₂O', 'метан CH₄': 'methane CH₄',
    'аммиак NH₃': 'ammonia NH₃', 'соль NaCl': 'salt NaCl', 'кварц SiO₂': 'quartz SiO₂',
    '💎 решётка C×12': '💎 C×12 lattice', 'газ Ne×6': 'Ne×6 gas',
    'слабое: n→p e ν̄': 'weak: n→p e ν̄', 'гравитация (орбита)': 'gravity (orbit)',
    'живая композиция': 'live composition',
    'Действие кликом на сцене': 'Canvas click tool',
    '✚ Положить частицу': '✚ Place particle', '⚡ Пнуть частицу (потяни)': '⚡ Kick particle (drag)',
    '💥 Взрыв / волна': '💥 Blast / shockwave', '🌀 Сжать к точке': '🌀 Implode to point',
    '✕ Удалить частицу': '✕ Delete particle', '💥 Взрыв': '💥 Blast', '🌀 Сжать': '🌀 Implode',
    '❄ Охладить': '❄ Cool ×0.5', '🔥 Нагреть': '🔥 Heat ×1.6', '⚛ В Атомы': '⚛ To Atoms',
    '➕ Палитра частиц и ручная расстановка': '➕ Particle palette & manual placement',
    'античастица': 'antiparticle', 'отменить': 'undo', 'очистить': 'clear',
    'форма': 'shape', '1 шт': '1 pc', 'ряд 5': 'line 5', 'сетка 3×3': 'grid 3×3',
    'куб 3×3×3': 'cube 3×3×3', 'кольцо 8': 'ring 8', 'шаг': 'step', 'высота z': 'height z',
    'Все пресеты и фоновое заселение (пыль / квантовые облака)': 'All presets & background seeding (dust / quantum clouds)',
    'Положить': 'Place', 'режим': 'mode', 'ручная сборка': 'custom', 'пыль (N)': 'dust (N)',
    'кварки': 'quarks', 'квантовые атомы': 'quantum atoms', 'пустое окно r(η)': 'empty window r(η)',
    'Заселить': 'Populate', '+ пучок e⁻e⁺': '+ e⁻e⁺ beam',
    '⚙ Силы, размер мира и константы': '⚙ Forces, world size & constants',
    'размер мира (box)': 'world size (box)', 'электромагнетизм α': 'electromagnetism α',
    'нить цвета σ (КХД)': 'color string σ (QCD)', 'тяготение κ, ×10⁻⁵': 'gravity κ, ×10⁻⁵',
    'магнитное поле B': 'magnetic field B', 'рост окна': 'window growth',
    'длительность T (если не ∞)': 'duration T (if not ∞)', 'густота ρ': 'density ρ',
    'цепочки кристалла': 'crystal chains', 'распады': 'decays', 'Применить рост окна': 'Apply window growth',
    '🔍 Поиск и триггеры событий (БД мира)': '🔍 Search & event triggers (World DB)',
    '🎯 Ждать атом H (захват)': '🎯 Wait for H atom (capture)', '🎯 Ждать γγ (аннигиляция)': '🎯 Wait for γγ (annihilation)',
    '🎯 Ждать распад': '🎯 Wait for decay', '🎯 Ждать фотоионизацию': '🎯 Wait for photoionization',
    '🎯 Появление фотона γ': '🎯 Wait for photon γ', '🎯 Крутить до совпадения': '🎯 Run until match',
    'Найти сейчас': 'Find now', 'Журнал вершин и реакций': 'Vertex & reaction log',
    'вершин не было': 'no vertices yet', 'выращенные квантовые объекты': 'grown quantum objects',
    'лептоны': 'leptons', 'бозоны': 'bosons', 'адроны': 'hadrons', 'ядра': 'nuclei', 'тёмный сектор': 'dark sector'
  });

  addExact({
    'О проекте в двух строках:': 'About the project in two lines:',
    'Единицы:': 'Units:',
    'кольцо B₃N₃': 'B₃N₃ ring',
    '❄ Охладить ×0.5': '❄ Cool ×0.5', '🔥 Нагреть ×1.6': '🔥 Heat ×1.6', '🎥 Центр': '🎥 Center',
    'Вид 3D:': '3D view:', 'сплошная среда (облака)': 'volumetric clouds', 'WASD+QE полёт': 'WASD+QE fly',
    'аннигиляции, рождение пар и распады': 'annihilations, pair production, and decays',
    'тип': 'type', 'сорт': 'species', 'масса (МэВ)': 'mass (MeV)', 'заряд': 'charge', 'спин': 'spin', 'цвет': 'color', 'событие': 'event',
    'любой': 'any', 'любое (по частице)': 'any (by particle)', 'цветные': 'colored',
    'кварк': 'quark', 'лептон': 'lepton', 'бозон': 'boson', 'атом': 'atom', 'адрон': 'hadron', 'ядро': 'nucleus', 'тёмная D': 'dark D',
    'захват e+p→H+γ': 'capture e+p→H+γ', 'аннигиляция': 'annihilation', 'рождение пары': 'pair production', 'фотоионизация': 'photoionization', 'распад': 'decay',
    'Квантовый движок 3+1': '3+1 Quantum Engine', '💎 100% 3+1 кристалл': '💎 100% 3+1 Crystal',
    '⚛ Текущая сборка': '⚛ Current assembly', 'молекула H₂': 'H₂ molecule', 'кривая V(R)': 'V(R) curve',
    'слабое V−A': 'weak V−A', 'рождение пар': 'pair production', 'уровни (интерактив)': 'levels (interactive)',
    'Параметры выбранного расчёта': 'Parameters for selected calculation',
    'связь EM α': 'EM coupling α', 'сильное α_s (КХД)': 'strong α_s (QCD)',
    'масса W-бозона (m_W)': 'W-boson mass (m_W)', 'частота источника ω': 'source frequency ω', 'масса частицы m': 'particle mass m',
    'Результат квантового расчёта': 'Quantum Calculation Result',
    '⚡ Детектор БАК / LEP (МК)': '⚡ LHC / LEP Detector (MC)', '💎 2 волновых пакета (3+1)': '💎 2 Wave Packets (3+1)',
    'Детектор столкновений (БАК / LEP)': 'Collision Detector (LHC / LEP)', '⚪ Монте-Карло': '⚪ Monte Carlo',
    'LEP: Z-бозон (91.2 ГэВ)': 'LEP: Z boson (91.2 GeV)', 'БАК: H→γγ (125 ГэВ)': 'LHC: H→γγ (125 GeV)',
    'БАК: t t̄ (350+ ГэВ)': 'LHC: t t̄ (350+ GeV)', 'e⁻e⁺: R-скан (10 ГэВ)': 'e⁻e⁺: R-scan (10 GeV)',
    'энергия пучка, ГэВ': 'beam energy, GeV', 'магнитное поле детектора B': 'detector magnetic field B',
    '▶ Столкнуть (МК)': '▶ Collide (MC)', '▶ Продолжить столкновение': '▶ Resume collision', '⏸ Пауза (БАК)': '⏸ Pause (LHC)',
    'Квантовый пролёт 2 пакетов': 'Quantum Scattering of 2 Wave Packets',
    'прицельный параметр b': 'impact parameter b', 'импульс пучка k': 'beam momentum k', 'связь α': 'coupling α',
    '▶ Столкнуть 2 волновых пакета': '▶ Collide 2 Wave Packets',
    '🕳️ Шварцшильд + Хокинг': '🕳️ Schwarzschild + Hawking', '💎 3+1 граф Z[τ]⁴': '💎 3+1 Graph Z[τ]⁴',
    'Чёрная дыра: свет, диск и отскок': 'Black Hole: Light, Disk & Bounce', '🔷 ОТО + 💎 часы Z[τ]⁴': '🔷 GR + 💎 Z[τ]⁴ Clocks',
    'масса дыры M': 'black hole mass M', 'лучей света (фотоны)': 'light rays (photons)',
    'момент орбитального тела L/M': 'orbital angular momentum L/M',
    'излучение Хокинга': 'Hawking radiation', '🔥 диск Z[τ]⁴': '🔥 Z[τ]⁴ disk',
    '💎 падение внутрь → 6D-отскок (нет ∞)': '💎 infall → 6D bounce (no ∞)',
    '▶ Запустить чёрную дыру': '▶ Run Black Hole', '▶ Продолжить ЧД': '▶ Resume BH', '⏸ Пауза (ЧД)': '⏸ Pause (BH)',
    'Квантовый пакет на графе Z[τ]⁴': 'Quantum Packet on Z[τ]⁴ Graph', '💎 3+1 граф (фон v(r))': '💎 3+1 Graph (v(r) bg)',
    'масса M (размер горизонта)': 'mass M (horizon radius)',
    'показать причинные связи i ≺ j (красные внутрь, зелёные наружу)': 'show causal links i ≺ j (red inward, green outward)',
    '▶ Запустить 3+1 пакет на графе': '▶ Run 3+1 Packet on Graph', '▶ Продолжить 3+1 пакет': '▶ Resume 3+1 Packet', '⏸ Пауза (3+1 пакет)': '⏸ Pause (3+1 Packet)'
  });

  addExact({
    '💥 6 эпох': '💥 6 Epochs', '🌌 Λ + D': '🌌 Λ + D', '🌑 Рождение D': '🌑 D Creation', '⚖ Замер Λ': '⚖ Measure Λ',
    'Эволюция Вселенной: 6 эпох': 'Universe Evolution: 6 Epochs', '🔷 3D-физика + масштабы τ': '🔷 3D Physics + τ Scales',
    '💥 Запустить 6 эпох': '💥 Run 6 Epochs', '▶ Продолжить 6 эпох': '▶ Resume 6 Epochs', '⏸ Пауза (6 эпох)': '⏸ Pause (6 Epochs)',
    '0. Зерно': '0. Grain', '1. Инфляция': '1. Inflation', '2. EW (v)': '2. EW (v)',
    '3. КХД': '3. QCD', '4. CMB': '4. CMB', '5. Эра Λ': '5. Λ Era',
    'Космология: Λ + D + барионы': 'Cosmology: Λ + D + Baryons', '🔷 Бессрезовый 3D N-body': '🔷 Sliceless 3D N-body',
    'ΛCDM (наш мир)': 'ΛCDM (our universe)', 'Пыль (Λ=0)': 'Dust (Λ=0)',
    'Только барионы': 'Baryons only', 'Де Ситтер (Λ)': 'de Sitter (Λ)', 'тёмная энергия Ω_Λ': 'dark energy Ω_Λ',
    '▶ Расширение вселенной': '▶ Run Expansion', '▶ Продолжить расширение': '▶ Resume Expansion', '⏸ Пауза (космос)': '⏸ Pause (Cosmos)',
    'Рождение D (Боголюбов)': 'D Creation (Bogoliubov)', '🔷 Точные ОДУ (m_D)': '🔷 Exact ODEs (m_D)',
    '▶ Посчитать рождение D': '▶ Compute D Production',
    'Прибор Λ (4D-кошка Соркина)': 'Λ Instrument (4D Sorkin Cat)', 'размер причинного ромба T': 'causal diamond size T',
    '▶ Померить Λ в 3+1 ромбе': '▶ Measure Λ in 3+1 Diamond',
    '💎 Большой мир': '💎 Big World', '⧗ Конус 3+1': '⧗ 3+1 Cone', '◐ 1+1 и VRAM': '◐ 1+1 & VRAM',
    'Большой мир 3+1 (формулой)': 'Big 3+1 World (Formula)',
    'копить сквозь время': 'accumulate across time', 'тонкий срез (реалтайм)': 'thin slice (real-time)',
    'полуокно H': 'half-window H', 'от t₀': 'from t₀', 'до t₁': 'to t₁',
    '▶ Построить большой мир': '▶ Build Big World', '▶ Набрать': '▶ Sweep', 'все': 'all',
    'Кристалл 3+1 и световой конус': '3+1 Crystal & Light Cone', '💎 Порядок i ≺ j': '💎 Order i ≺ j',
    '▶ Построить кристалл 3+1': '▶ Build 3+1 Crystal',
    'Кристалл 1+1 и фазон (сдвиг окна)': '1+1 Crystal & Phason (Window Shift)',
    '▶ Показать 1+1': '▶ Show 1+1', 'Случайный': 'Random', 'тень': 'shadow',
    'Калькулятор размера мира (GPU / CPU)': 'World Size Calculator (GPU / CPU)',
    'высота H': 'height H', 'радиус R': 'radius R', 'считаю…': 'estimating…',
    'Подогнать максимум под железо': 'Auto-fit to Hardware',
    'квантовый мир:': 'quantum world:', 'темп (быстро)': 'rate (fast)', 'полная геометрия (кэш)': 'full geometry (cached)',
    'Фильтр:': 'Filter:', 'Все': 'All', 'Кварки': 'Quarks', 'Лептоны': 'Leptons',
    'Свет/бозоны': 'Light/Bosons', 'Атомы': 'Atoms', 'Спин ½': 'Spin ½',
    'кадр': 'frame', 'ЛКМ крутить · ПКМ сдвиг · колесо зум · WASD полёт': 'LMB orbit · RMB pan · wheel zoom · WASD fly',
    'Числа мира — выведено из 10D золотого кристалла Z[τ]¹⁰': 'Numbers of Nature — Derived from the 10D Golden Quasicrystal Z[τ]¹⁰',
    'Золотая плотность ρ*': 'Golden Density ρ*', 'Константы СМ (0 связей!)': 'SM Couplings (0 inputs!)',
    'Бозон Хиггса (λ(M_UV)=0)': 'Higgs Boson (λ(M_UV)=0)', 'Атом H на 3+1 кристалле': 'H Atom on 3+1 Crystal',
    '10D радион (α = 4/9)': '10D Radion (α = 4/9)', 'Тёмная материя D (0 пар.)': 'Dark Matter D (0 params)',
    'Что задаётся как начальные условия (не параметры теории)': 'Initial Conditions Only (Not Free Theory Parameters)',
    'Величина': 'Quantity', 'Значение': 'Value', 'Откуда / опыт': 'Source / Experiment', 'Статус': 'Status'
  });

  addExact({
    '3D-опыты на кристалле': '3D Crystal Experiments', '3D-показы опытов': '3D Experiment Shows',
    'Записанные сцены': 'Recorded Scenes', 'параметры': 'params', 'Загрузка 3D…': 'Loading 3D…',
    '▶ Проиграть': '▶ Play', '🔄 Пересчитать вживую': '🔄 Recompute Live', '✕ Стоп': '✕ Stop',
    'порог яркости': 'brightness threshold',
    'Две щели (интерференция)': 'Double Slit (Interference)', 'Наблюдатель и квантовый стиратель': 'Observer & Quantum Eraser',
    'Эффект Хонга–Оу–Мандела': 'Hong–Ou–Mandel Effect', 'Атом водорода 3D': 'Hydrogen Atom 3D',
    'Молекула водорода H₂ 3D': 'Hydrogen Molecule H₂ 3D', 'Рассеяние пакета на мишени': 'Wave Packet Scattering',
    'Глюонная трубка кварк–антикварк': 'Quark–Antiquark Gluon Tube', 'Рождение пар из вакуума': 'Vacuum Pair Production',
    'Параметры опыта (можно менять перед «🔄 Пересчитать вживую»):': 'Experiment parameters (editable before "🔄 Recompute Live"):',
    'Лаборатория': 'Laboratory', '⚙ Приборы': '⚙ Instruments', 'Посчитать': 'Run Test',
    'результат': 'result', 'графики': 'charts', 'объём 3D': '3D volume', 'очередь': 'queue',
    'прогоны этого опыта': 'runs of this test', 'величина': 'quantity', 'значение': 'value',
    'закреплённый': 'pinned', 'эталон': 'reference', 'открепить': 'unpin',
    'закрепить для сравнения': 'pin for comparison', 'пусто': 'empty', '← к опытам': '← back to tests',
    'пульт · сервер на связи': 'console · server online', 'просмотрщик · готовые прогоны': 'viewer · saved runs',
    'в допуске': 'within tolerance', 'рядом': 'near', 'мимо': 'off', 'приборы опыта': 'experiment instruments',
    'Ядро, приборы чтения, готовая физика и 10D Квантовый ПК': 'Core, Readout Instruments, Physics & 10D Quantum PC',
    'Алгоритмы на 10D кристалле': '10D Crystal Algorithms', '▶ Запустить на 10D кристалле': '▶ Run on 10D Crystal',
    'Железо и автолимит кубитов (GPU / CPU)': 'Hardware & Auto Qubit Limits (GPU / CPU)',
    'Паспорт 10D кристаллической ячейки': '10D Crystal Cell Passport',
    'Калькулятор QEC [[5, 1, 3]]': 'QEC [[5, 1, 3]] Calculator', 'Посчитать порог QEC': 'Compute QEC Threshold',
    'Причинный 10D ромб-DAG (11 событий, 12 звеньев, 3 каскада)': 'Causal 10D Diamond DAG (11 events, 12 links, 3 stages)',
    'Устройство': 'Device', 'Память': 'Memory', '1Q-ячейка': '1Q cell', 'Режим': 'Mode',
    'Ошибка': 'Error', 'На 1000': 'Per 1000', 'Идеал': 'Ideal', '1 замер': '1 shot', '3 повт.': '3 reps', '5 повт.': '5 reps',
    'Пик x': 'Peak x', 'Непр. дробь s/r': 'Continued frac s/r', 'Вероятность': 'Probability',
    'Разбиение': 'Partition', 'Разрез': 'Cut', 'Раунд': 'Round', 'Исход': 'Outcome', 'Корр.': 'Corr.', 'Арбитр': 'Arbiter', 'время t →': 'time t →',
    '💎 100% Кристалл-волновод (0 statevector)': '💎 100% Crystal Waveguide (0 statevector)',
    '🔢 Шор (факторизация N)': '🔢 Shor (factor N)', '⚗ VQE H₂ (химия)': '⚗ VQE H₂ (chemistry)',
    '✂ QAOA Max-Cut': '✂ QAOA Max-Cut', '🔎 Гровер (поиск)': '🔎 Grover (search)',
    '📡 Телепортация + DAG': '📡 Teleportation + DAG', '🛡️ BB84 (криптография)': '🛡️ BB84 (QKD)',
    '🧲 Изинг 1D (симулятор)': '🧲 1D Ising (simulator)', '🎯 QPE (оценка фазы)': '🎯 QPE (phase est.)',
    '🚀 Clifford (до 120K куб.)': '🚀 Clifford (up to 120K q)',
    'Прикладные прототипы': 'Applied Prototypes', '⚖ Арбитр DAG': '⚖ DAG Arbiter',
    '🗂 Кэш DAG': '🗂 Causal Cache', '🧊 Сверхпроводник Z[τ]²': '🧊 Z[τ]² Superconductor',
    'Что это решает': 'What this solves', 'Что видно справа': 'What you see on the right',
    '▶ Запустить сценарий': '▶ Run Scenario', '▶ Запустить и сравнить с TTL': '▶ Run & Compare vs TTL',
    '▶ Посчитать BdG + сверхток D_s': '▶ Compute BdG + Supercurrent D_s',
    'Выберите сценарий слева и нажмите «▶ Запустить».': 'Choose a scenario on the left and click "▶ Run".',
    'Сила притяжения U (БКШ)': 'Attraction strength U (BCS)',
    'Арбитр конкурентности на причинном DAG': 'Concurrency Arbiter on Causal DAG',
    'Кэш с причинной инвалидацией vs TTL': 'Causal Invalidation Cache vs TTL',
    'Сверхпроводник на квазикристалле Z[τ]² (BdG)': 'Superconductor on Z[τ]² Quasicrystal (BdG)',
    'Аудит и контроли К1–К6': 'Audit & Controls K1–K6', 'Сравнение с TTL = 5 с': 'Comparison vs TTL = 5 s',
    'Сводка BdG + джозефсоновский сверхток': 'BdG + Josephson Supercurrent Summary',
    'Решётка': 'Lattice', 'Псевдощель': 'Pseudogap', 'Метрика': 'Metric', 'Событие': 'Event', 'Ключ': 'Key', 'Повтор': 'Repeat'
  });

  addSub([
    ['О проекте в двух строках:', 'About the project in two lines:'],
    ['все 6 вкладок растут из одного дискретного правила 10D золотого квазикристалла', 'all 6 tabs emerge from one discrete rule of the 10D golden quasicrystal'],
    ['событие есть, если его тень попадает в шар', 'an event exists iff its shadow lies in the ball'],
    ['причинность — световой конус', 'causality is the light cone'],
    ['физический мост в эВ/ГэВ проверяется в опыте', 'the physical bridge to eV/GeV is verified in test'],
    ['▶ Посчитать: ', '▶ Compute: '],
    ['Выбери элемент (H..Ca) или квантовый сектор ниже, настрой нужные константы и нажми одну кнопку', 'Pick an element (H..Ca) or quantum sector below, adjust constants, and press one button'],
    ['— 3D-облако и график появятся сразу.', '— the 3D cloud and chart appear immediately.'],
    ['Единицы стенда:', 'Bench units:'],
    ['(модельные кристальные; перевод в физические эВ — см. «Числа природы» и опыт', '(dimensionless crystal units; physical eV bridge — see Nature Numbers and test'],
    ['Выбери пресет или настрой пучки и нажми', 'Pick a preset or configure beams and press'],
    ['Нажми «▶ Столкнуть» — справа появится анимация синего и золотого пакетов.', 'Press "▶ Collide" — an animation of the blue and gold packets appears on the right.'],
    ['Выбери атом или сектор выше и нажми', 'Pick an atom or sector above and press'],
    ['На экране:', 'On screen:'],
    ['Выбран режим.', 'Mode selected.'],
    ['Настрой параметры слева (под каждым ползунком указано, на что он влияет) и нажми главную оранжевую кнопку запуска.',
      'Adjust parameters on the left (each slider shows what it affects) and press the main orange Run button.'],
    ['живая 3D-эволюция частиц. Клик по сцене кладёт, пинает или взрывает тела (выбирается в «Действие кликом» слева).',
      'live 3D particle evolution. Clicking the canvas places, kicks, or blasts bodies (choose tool on the left).'],
    ['стартовая расстановка на сетке. Нажми', 'initial setup on the grid. Press'],
    ['слева — частицы начнут притягиваться, связываться или распадаться.', 'on the left — particles will attract, bind, or decay.'],
    ['3D-плотность вероятности |ψ(x)|², вычисленная прямо на 3+1 кристалле (без аналитических формул орбиталей). Чем ярче точка — тем чаще там находится электрон.',
      '3D probability density |ψ(x)|² computed directly on the 3+1 crystal (no analytic orbital formulas). Brighter points mean higher electron density.'],
    ['собственное состояние атома на антицепи кристалла. Кликай по строкам таблицы уровней слева, чтобы переключать орбитали и сравнивать энергию E−m и радиус ⟨r⟩.',
      'atomic eigenstate on the crystal antichain. Click level rows on the left to switch orbitals and compare energy E−m and radius ⟨r⟩.'],
    ['детектор коллайдера в магнитном поле B_z: заряженные треки закручиваются (радиус ∝ p / (|Q|·B)), нейтральные летят по прямой пунктиром.',
      'collider detector in magnetic field B_z: charged tracks curve (radius ∝ p / (|Q|·B)), neutral particles travel straight (dashed).'],
    ['камера детектора. Выбери эталонный эксперимент (Z-полюс, H→γγ, t t̄) или задай энергию пучков и нажми «▶ Столкнуть».',
      'detector chamber. Pick a reference run (Z pole, H→γγ, t t̄) or set beam energy and press "▶ Collide".'],
    ['честное квантовое рассеяние двух волновых пакетов на 3+1 кристалле (резольвента K⁻²): лёгкий пакет отклоняется полем тяжёлого.',
      'direct quantum scattering of two wave packets on the 3+1 crystal (K⁻² resolvent): the light packet deflects in the heavy center field.'],
    ['окрестность и внутренность чёрной дыры (M задаётся ползунком). Замедление собственных часов τ и таблица сверки с кристаллом — в левой панели.',
      'exterior and interior of a black hole (M set by slider). Proper clock dilation τ and crystal benchmark table are shown on the left.'],
    ['квантовый пакет |ψ|² на 4 251 реальных узлах 3+1 кристалла Z[τ]⁴. Из зоны под красным горизонтом наружу выходит ровно 0 причинных связей; у 6D-ядра волна останавливается без сингулярности.',
      'quantum wave packet |ψ|² on 4,251 real nodes of the 3+1 crystal Z[τ]⁴. Exactly 0 causal links escape the red horizon; at the 6D core the wave halts without a singularity.'],
    ['6 эпох эволюции Вселенной — живая 3D-динамика от кварковой плазмы и рождения D к протонам, рекомбинации H+γ и ускорению Λ. Переключай эпохи кнопками слева.',
      '6 epochs of cosmic evolution — live 3D dynamics from quark plasma and D creation to protons, H+γ recombination, and Λ acceleration. Jump epochs on the left.'],
    ['3D-расширение Вселенной. Тёмная материя D собирает барионы в сгустки, а тёмная энергия Λ ускоряет разлёт (на графике слева красная пунктирная — мир без D).',
      '3D cosmic expansion. Dark matter D pulls baryons into halos while dark energy Λ accelerates expansion (red dashed line on the left = universe without D).'],
    ['причинный ромб 3+1 кристалла для замера Λ по 4D-кошке Соркина: флуктуация суммы знаков ±ħ даёт ν ≈ 1 и α ≈ 0.025 в наблюдаемом окне.',
      '3+1 crystal causal diamond measuring Λ via 4D Sorkin cat: ±ħ sign fluctuations yield ν ≈ 1 and α ≈ 0.025 inside the observed window.'],
    ['3+1 золотой кристалл (ткань пространства-времени). Кликни по любой точке, чтобы подсветить её причинный конус прошлого и будущего.',
      '3+1 golden crystal (spacetime fabric). Click any event to highlight its causal past and future light cone.'],
    ['прямой срез большого 3+1 кристалла по формуле без марша. Переключай режим «копить / срез» и двигай ползунки времени t₀…t₁.',
      'direct formula slice of a large 3+1 crystal with no march. Toggle accumulate/slice and sweep time sliders t₀…t₁.']
  ]);

  addSub([
    ['Положи частицы пресетом или кликом на сетке и нажми', 'Place particles via a preset or canvas click and press'],
    ['— мир будет идти сам в реальном времени.', '— the world evolves in real time.'],
    ['Квантовые 3D-показы: у каждого можно настроить параметры (k₀, щели, связь α, β) и пересчитать вживую на GPU/CPU. Единицы: модельные (ħ = c = m_lat = 1).',
      'Quantum 3D shows: tune parameters (k₀, slits, coupling α, β) and recompute live on GPU/CPU. Units: dimensionless crystal (ħ = c = m_lat = 1).'],
    ['Размер 3D-объёма: чем меньше, тем чаще взаимодействия.', '3D box size: smaller box means more frequent interactions.'],
    ['Сила кулоновского притяжения и отталкивания зарядов.', 'Strength of Coulomb attraction and repulsion.'],
    ['Натяжение глюонной струны между кварками (удерживает протоны и мезоны).', 'QCD gluon string tension binding quarks into protons and mesons.'],
    ['Гравитация между массами (поставь 6–12 для устойчивых орбит).', 'Gravity between masses (set 6–12 for stable orbits).'],
    ['Сила притяжения электронов к ядру: выше α → плотнее 3D-облако и глубже энергия связи.', 'Electron–nucleus coupling: higher α → tighter 3D cloud and deeper binding.'],
    ['Сила глюонного обмена для 2–3 кварков из текущей сборки (R+G+B связываются, R+R+R отталкиваются).', 'Gluon exchange coupling for 2–3 quarks (R+G+B bind, R+R+R repel).'],
    ['Определяет радиус слабого обмена Юкавы e^(−m_W r): больше m_W → короче взаимодействие.', 'Sets weak Yukawa range e^(−m_W r): larger m_W → shorter range.'],
    ['Энергия внешнего поля: пары рождаются только выше порога ω > 2m.', 'External field frequency: pairs are created only above threshold ω > 2m.'],
    ['Масса электрона на антицепи: влияет на радиус орбиталей a₀ = 1/(mα).', 'Particle mass on the antichain: sets orbital radius a₀ = 1/(mα).'],
    ['Больше M → шире горизонт r_s=2M, но ниже температура Хокинга T_H=1/(8πM).', 'Larger M → wider horizon r_s=2M, lower Hawking temperature T_H=1/(8πM).'],
    ['Ближе b_crit свет захватывается (красные), дальше — линзируется (жёлтые).', 'Inside b_crit photons are captured (red); outside they are lensed (gold).'],
    ['Закрутка зелёного тела: при малом L/M падает на горизонт, при большом — держит орбиту.', 'Angular momentum of the green body: low L/M plunges, high L/M orbits.'],
    ['Ускоряет расширение пространства (при Ω_Λ = 0 расширение только тормозится).', 'Accelerates expansion (at Ω_Λ = 0 expansion only decelerates).'],
    ['Серые невидимые частицы D (P_R=−1): их гравитация стягивает барионы в каркас галактик.', 'Invisible dark fermions D (P_R=−1): their gravity pulls baryons into galactic halos.'],
    ['Задаёт √s: при превышении порога открываются тяжёлые каналы (c, b, Z, H, t).', 'Sets √s: above threshold heavy channels open (c, b, Z, H, t).'],
    ['Сильнее поле — сильнее закручивает треки заряженных частиц (нейтральные γ и ν летят прямо).', 'Stronger field curves charged tracks more tightly (neutral γ and ν go straight).'],
    ['Смещение пучков поперёк траектории: меньше b — сильнее рассеяние.', 'Transverse beam offset: smaller b → stronger scattering.'],
    ['Скорость налёта лёгкого пакета мимо тяжёлого.', 'Incoming momentum of the light wave packet.'],
    ['Сила взаимодействия между двумя волновыми пакетами.', 'Interaction strength between the two wave packets.'],
    ['кварк R / ядро', 'quark R / nucleus'], ['кварк G', 'quark G'], ['кварк B / e⁻', 'quark B / e⁻'],
    ['фотон γ / атом H', 'photon γ / H atom'], ['тёмная D', 'dark D'],
    ['ядро (событие кристалла)', 'nucleus (crystal event)'], ['высокая плотность |ψ|²', 'high density |ψ|²'], ['внешняя оболочка', 'outer shell'],
    ['плотность орбитали |ψ_n|²', 'orbital density |ψ_n|²'],
    ['лептоны (e/μ/τ)', 'leptons (e/μ/τ)'], ['кварки / адроны', 'quarks / hadrons'], ['нейтральные (γ/ν, пунктир)', 'neutral (γ/ν, dashed)'],
    ['лёгкий пакет (e⁻)', 'light packet (e⁻)'], ['тяжёлый центр (ядро)', 'heavy center (nucleus)'],
    ['горизонт r_s / захват света', 'horizon r_s / light capture'], ['аккреционный диск и линзированный свет', 'accretion disk & lensed light'],
    ['падение и 6D-отскок (нет ∞)', 'infall & 6D bounce (no ∞)'],
    ['горизонт r_+ / связи внутрь', 'horizon r_+ / inward links'], ['внутреннее 6D-ядро r_-', 'inner 6D core r_-'],
    ['плотность пакета |ψ|²', 'packet density |ψ|²'], ['связи наружу (вне r_+)', 'outward links (outside r_+)'],
    ['кварки / протоны', 'quarks / protons'], ['тёмная материя D (гало)', 'dark matter D (halos)'],
    ['электроны / атомы H', 'electrons / H atoms'], ['реликтовые фотоны CMB', 'CMB photons'],
    ['обычное вещество (барионы)', 'ordinary matter (baryons)'], ['тёмная материя D', 'dark matter D'], ['эффект ускорения Λ', 'Λ acceleration'],
    ['события со знаком +ħ', 'events with +ħ sign'], ['события со знаком −ħ', 'events with −ħ sign'],
    ['причинное прошлое (x ≺ p)', 'causal past (x ≺ p)'], ['причинное будущее (p ≺ x)', 'causal future (p ≺ x)'], ['вне светового конуса', 'spacelike separated'],
    ['глубокие узлы (носители материи)', 'deep nodes (matter carriers)'], ['средний слой тени', 'mid shadow layer'], ['край теневого окна', 'shadow window rim'],
    ['⭐ Главные 12', '⭐ Key 12'], ['Все (', 'All ('], ['поиск опыта…', 'search test…'],
    ['Честность реализации:', 'Implementation honesty:'], ['считаю на 10D DAG…', 'running on 10D DAG…'],
    ['✓ готово', '✓ done'], ['ошибка', 'error'],
    ['ГэВ', 'GeV'], ['МэВ', 'MeV'], ['кэВ', 'keV'], ['эВ', 'eV'], ['ГБ', 'GB'], ['МБ', 'MB'],
    ['барионы n_b', 'baryons n_b'], ['тёмные фермионы D', 'dark fermions D'],
    ['пучок A', 'beam A'], ['пучок B', 'beam B'], ['анти', 'anti'], ['событий', 'events'],
    ['прогон ', 'run '], ['в допуске', 'pass'], ['опыт ', 'test '],
    ['тест LiteBIRD/CMB-S4', 'LiteBIRD/CMB-S4 test'], ['опыт 125.25', 'exp 125.25'], ['опыт −13.598', 'exp −13.598'],
    ['5917 меток', '5917 labels'], ['0 связей!', '0 inputs!'], ['0 пар.', '0 params']
  ]);

  const OBSERVED = new WeakSet();
  let LANG = 'ru';
  try { const s = localStorage.getItem('gl-lang'); if (s === 'en' || s === 'ru') LANG = s; } catch(e){}

  function translateString(s){
    if (!s || typeof s !== 'string') return s;
    const trimmed = s.trim();
    if (!trimmed) return s;
    if (Object.prototype.hasOwnProperty.call(EXACT, trimmed)){
      return s.replace(trimmed, EXACT[trimmed]);
    }
    let out = s, changed = false;
    for (let i = 0; i < SUBSTR.length; i++){
      const [ru, en] = SUBSTR[i];
      if (out.includes(ru)){ out = out.split(ru).join(en); changed = true; }
    }
    return changed ? out : s;
  }

  function processTextNode(node){
    if (!node || !node.parentNode) return;
    const tag = node.parentNode.tagName;
    if (tag === 'SCRIPT' || tag === 'STYLE' || tag === 'CODE') return;
    const cur = node.nodeValue || '';
    if (!ORIG_TEXT.has(node)){
      ORIG_TEXT.set(node, cur);
    } else if (LANG === 'en' && /[А-Яа-яЁё]/.test(cur)) {
      ORIG_TEXT.set(node, cur);
    }
    const orig = ORIG_TEXT.get(node);
    const target = LANG === 'en' ? translateString(orig) : orig;
    if (cur !== target) node.nodeValue = target;
  }

  addExact({
    'Лаборатория': 'Laboratory',
    'Интерактивный научный прибор: моделирование частиц, атомов, столкновений, чёрных дыр и космологии.':
      'Interactive scientific instrument: particles, atoms, collisions, black holes, and cosmology.',
    'ℹ справка': 'ℹ Help',
    'Симулятор 3D': '3D Simulator',
    'Квантовый ПК': 'Quantum PC',
    '3D-опыты': '3D Shows',
    'Тесты (209)': 'Tests (209)',
    'Числа природы': 'Nature Numbers',
    'Прототипы': 'Prototypes',
    'Сцена и фон': 'Scene & Background',
    'Загрузить сцену': 'Load Scene',
    '3D-облако |ψ|² →': '3D Cloud |ψ|² →',
    '∞ без остановки': '∞ continuous',
    '∞ без остановки (живой поток)': '∞ continuous (live stream)',
    'замкнуто (тор)': 'periodic (torus)',
    'открытое': 'open',
    'поток частиц': 'particle flow',
    'Добавить фоновую среду (пыль / квантовые облака)': 'Add background (dust / quantum clouds)',
    'Палитра частиц (ручная расстановка)': 'Particle palette (manual placement)',
    'Поиск и авто-стоп на событии': 'Search & auto-stop on event',
    'Ждать событие (авто-стоп)': 'Wait for event (auto-stop)',
    'Расширять мир': 'Expand world',
    'Силы, размер мира и константы': 'Forces, world size & constants',
    'Действие кликом на 3D-сцене': '3D canvas click action',
    '▶ Запустить': '▶ Start',
    '▶ Продолжить': '▶ Resume',
    '⏸ Пауза': '⏸ Pause',
    'скорость:': 'speed:',
    'На экране': 'On screen',
    'Построить сетку 3+1': 'Build 3+1 lattice',
    'Сетка 3+1': '3+1 Lattice',
    'Большой мир': 'Large World',
    '1+1 и VRAM': '1+1 & VRAM',
    '6 эпох': '6 Epochs',
    'Λ + D': 'Λ + D',
    'Рождение D': 'D Production',
    'Замер Λ': 'Measure Λ',
    'Шварцшильд + Хокинг': 'Schwarzschild + Hawking',
    '3+1 граф Z[τ]⁴': '3+1 Graph Z[τ]⁴',
    'Детектор БАК / LEP (МК)': 'LHC / LEP Detector (MC)',
    '2 волновых пакета (3+1)': '2 Wave Packets (3+1)',
    'Запустить чёрную дыру': 'Run Black Hole',
    'Запустить 3+1 пакет': 'Run 3+1 Packet',
    'Запустить рождение D': 'Run D Production',
    'Запустить расширение': 'Run Expansion',
    'Измерить Λ (3+1 ромб)': 'Measure Λ (3+1 diamond)',
    'Запустить 6 эпох': 'Run 6 Epochs',
    'Столкнуть 2 волновых пакета': 'Collide 2 Wave Packets',
    'Арбитр DAG': 'DAG Arbiter',
    'Кэш DAG': 'DAG Cache',
    'Сверхпроводник': 'Superconductor',
    'Запустить': 'Run',
    'Проверить на сервере': 'Run on server',
    'Причинный граф событий': 'Causal Event Graph',
    'Граф зависимостей и сброса': 'Dependency & Invalidation Graph',
    'Причинный DAG vs TTL': 'Causal DAG vs TTL',
    'Параметры живого расчёта': 'Live Calculation Parameters',
    '▶ Проиграть': '▶ Play',
    '🔄 Пересчитать с параметрами': '🔄 Recalculate with params',
    '🔄 Пересчитать вживую': '🔄 Recalculate live',
    'Две щели (интерференция)': 'Double Slit (interference)',
    'Наблюдатель и квантовый стиратель': 'Observer & Quantum Eraser',
    'Эффект Хонга–Оу–Мандела': 'Hong–Ou–Mandel Effect',
    'Атом водорода 3D': 'Hydrogen Atom 3D',
    'Молекула водорода H₂ 3D': 'Hydrogen Molecule H₂ 3D',
    'Рассеяние пакета на мишени': 'Packet Scattering on Target',
    'Глюонная трубка кварк–антикварк': 'Quark–Antiquark Gluon Tube',
    'Рождение пар из вакуума': 'Vacuum Pair Production',
    '⭐ Главные 12': '⭐ Key 12',
    'Все (209)': 'All (209)',
  });

  function processAttrs(el){
    if (!el || el.nodeType !== 1) return;
    for (const a of ['title', 'placeholder', 'aria-label']){
      if (!el.hasAttribute(a)) continue;
      let rec = ORIG_ATTR.get(el);
      if (!rec){ rec = {}; ORIG_ATTR.set(el, rec); }
      const cur = el.getAttribute(a) || '';
      if (!(a in rec) || (LANG === 'en' && /[А-Яа-яЁё]/.test(cur))) rec[a] = cur;
      const orig = rec[a];
      const target = LANG === 'en' ? translateString(orig) : orig;
      if (cur !== target) el.setAttribute(a, target);
    }
  }

  function walk(root){
    if (!root) return;
    if (root.nodeType === 3){ processTextNode(root); return; }
    if (root.nodeType === 1){
      if (root.tagName === 'SCRIPT' || root.tagName === 'STYLE') return;
      processAttrs(root);
      if (root.shadowRoot){
        observeRoot(root.shadowRoot);
        walk(root.shadowRoot);
      }
    }
    let ch = root.firstChild;
    while (ch){ walk(ch); ch = ch.nextSibling; }
  }

  let scheduled = false;
  const pendingRoots = new Set();
  function scheduleWalk(r){
    pendingRoots.add(r);
    if (scheduled) return;
    scheduled = true;
    requestAnimationFrame(() => {
      scheduled = false;
      const list = Array.from(pendingRoots);
      pendingRoots.clear();
      if (LANG !== 'en') return;
      for (const r of list) walk(r);
    });
  }

  function observeRoot(root){
    if (!root || OBSERVED.has(root)) return;
    OBSERVED.add(root);
    const mo = new MutationObserver(muts => {
      if (LANG !== 'en') return;
      for (const m of muts){
        if (m.type === 'characterData') scheduleWalk(m.target);
        else if (m.type === 'childList') m.addedNodes.forEach(n => scheduleWalk(n));
      }
    });
    mo.observe(root, { childList: true, subtree: true, characterData: true });
  }

  function updateBtn(){
    const btn = document.getElementById('lang-btn');
    if (btn) btn.textContent = LANG === 'en' ? '🌐 RU' : '🌐 EN';
    document.documentElement.lang = LANG;
  }

  function setLang(lang){
    LANG = lang === 'en' ? 'en' : 'ru';
    try { localStorage.setItem('gl-lang', LANG); } catch(e){}
    updateBtn();
    walk(document.body);
    document.querySelectorAll('lab-qc,lab-pult,lab-scenes,lab-prototypes,lab-ctor').forEach(el => {
      if (el.shadowRoot){ observeRoot(el.shadowRoot); walk(el.shadowRoot); }
    });
  }

  window.GL_I18N = {
    get lang(){ return LANG; },
    setLang,
    t: translateString,
    refresh: () => { if (LANG === 'en') setLang('en'); }
  };

  function boot(){
    observeRoot(document.body);
    const btn = document.getElementById('lang-btn');
    if (btn) btn.onclick = () => setLang(LANG === 'en' ? 'ru' : 'en');
    updateBtn();
    const hookShadows = () => {
      document.querySelectorAll('lab-qc,lab-pult,lab-scenes,lab-prototypes,lab-ctor').forEach(el => {
        if (el.shadowRoot) observeRoot(el.shadowRoot);
      });
      if (LANG === 'en') setLang('en');
    };
    hookShadows();
    setTimeout(hookShadows, 400);
    setTimeout(hookShadows, 1500);
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot);
  else boot();
})();
