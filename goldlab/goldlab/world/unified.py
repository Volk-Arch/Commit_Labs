"""ЕДИНЫЙ ОПЕРАТОР МИРА F (план IV; журнал §629). Ядро строит И эволюционирует: Z_{n+1} = F(Z_n), Z = (срез, вещество ψ).
Один оператор, три чтения одного H: solve_slice (геометрия/поле из счёта вещества) → propagate (ψ по модам среза) → levels (стационарные решения того же H).
Все чтения — массы, поля, атомы, гравитация, Λ — представления одного F, без смены правил между ними.

Геометрия среза — ИЗ СЧЁТА ВЕЩЕСТВА, не статичный кристалл:
  плотность массы ρ(r) → m(r) = ∫4πr'²ρ dr' (масса внутри), Φ(r) = −[m(r)/r + 4π∫_r^∞ ρ r' dr'] (счёт 1/σ, ньютон. потенциал плотности);
  f = 1+2Φ, h = 1/(1−2m/r), f·h = 1 (§524, счёт=объём) — обобщение law.slice_shape (шар постоянной плотности) на любое вещество;
  → bent.embed/world_on_cut (события на изогнутом срезе в R^{1,7}, порядок — путь по срезу, Optic точно) → slice.slice_build (моды «общего будущего», k(λ), Dord).
  Без уравнения Эйнштейна; сверка — physics.reference.einstein_ball (h точно всюду, f снаружи точно, внутри до 0.7%, §541).

Вещество — квантовые состояния на модах ТОГО ЖЕ среза (world/lab.Lab31, W=готовый срез). Обратная связь вещество→геометрия ОПЕРАТОРНАЯ
(темп N=1+Φ, H=√N·H₀·√N §467; поле U из счёта law.count_field31/static31) — не mean-field из ⟨x⟩ (§626/§628: среднее поле теряет квантовую корреляцию).

Самосогласованность: стационарные решения (атом/барион/звезда) — неподвижные точки F (итерация геометрия↔вещество до сходимости);
динамика — эволюция ψ с перестройкой геометрии из текущей плотности.
ПРИНЦИП: мир задаётся МИНИМАЛЬНЫМИ начальными данными — сорт/место/импульс частиц (как T_μν в ОТО) + ρ; массы сортов ВЫВОДЯТСЯ кристаллом
(matter_source: instruments.masses.spectrum → crystal_mass → body_M), связи — бегом sm_running (от опыта при M_Z), геометрия — из счёта.
НЕ подбирать цифры константами (m/α/M/Rs): подобранное — калибровка прибора (как atom31s с названными m/α), не предсказание мира. Предсказание — из сортов.
Время счёта не ограничено (world_on_cut — минуты на мир, кэш work/order). Архитектура полная: stationary и step — один и тот же solve_slice/propagate.
"""
import numpy as np
from scipy.integrate import cumulative_trapezoid
from goldlab.world import law, bent
from goldlab.world import slice as sl
from goldlab.world.lab import Lab31
from goldlab.world.mir import cheb, c_exp


# ---------- solve_slice: геометрия из плотности вещества ----------
def mass_enclosed(rho_r, r):
    """m(r) = ∫₀^r 4πr'²ρ(r') dr' — масса внутри радиуса (счёт вещества)."""
    r = np.asarray(r, float); rho_r = np.asarray(rho_r, float)
    return cumulative_trapezoid(4 * np.pi * r ** 2 * rho_r, r, initial=0.0)


def phi_count(rho_r, r):
    """Φ(r) = −[m(r)/r + 4π∫_r^∞ ρ(r')r' dr'] — потенциал счёта 1/σ сферической плотности (ньютон. потенциал массы).
    Для шара постоянной плотности совпадает с law.body_count (снаружи −M/r, внутри −M(3Rs²−r²)/(2Rs³)). Возвращает (Φ, m)."""
    r = np.asarray(r, float); rho_r = np.asarray(rho_r, float)
    m = mass_enclosed(rho_r, r)
    tail_int = 4 * np.pi * r * rho_r
    tail = np.trapezoid(tail_int, r) - cumulative_trapezoid(tail_int, r, initial=0.0)   # ∫_r^∞
    Phi = -(m / np.maximum(r, 1e-12) + tail)
    Phi[0] = -tail[0]                                                                    # r=0: m/r → 0 (m ~ r³)
    return Phi, m


def slice_from_density(rho_r, r, omega=0.25):
    """форма среза из произвольной сферической плотности массы rho_r(r) — обобщение law.slice_shape (шар) на любое вещество.
    f=1+2Φ, h=1/(1−2m/r), f·h=1 (§524); Φ — счёт 1/σ плотности (phi_count). Без Эйнштейна. Для шара = law.slice_shape (сверка einstein_ball).
    ω — калибровка вложения (закрутка среза в R^{1,7}): метрика f,h от неё не зависит (f=1−ω²A², A=√(1−f)/ω); при произвольной плотности
    вложение требует достаточно большого ω (A′² ≤ h−1) — подбираем адаптивно, физика не меняется. Возвращает таблицу bent.embed (+ 'omega')."""
    r = np.asarray(r, float); rho_r = np.asarray(rho_r, float)
    Phi, m = phi_count(rho_r, r)
    f = 1 + 2 * Phi
    h = 1 / (1 - 2 * m / np.maximum(r, 1e-12)); h[0] = 1.0
    M = float(m[-1]); om = float(omega)
    for _ in range(16):
        try:
            tab = bent.embed(r, f, h, om, M); break
        except ValueError:
            om *= 2.0                                                          # вложение невозможно при этом ω — увеличиваем калибровку (f,h те же)
    else:
        raise ValueError('вложение среза невозможно даже при большом ω (проверить f,h)')
    tab['m'] = m; tab['Rs'] = float(r[-1]); tab['omega'] = om; return tab


def geometry_from_matter(source, omega=0.25, h=12.0, R=9.0, T=3.0, rho=1.0, seed=0, r_out=None, n=4000, verbose=False):
    """solve_slice: геометрия среза из вещества. source = {'M','Rs'} (шар постоянной плотности) или {'rho_r','r'} (произвольная плотность).
    таблица среза (slice_from_density / law.slice_shape) → bent.world_on_cut (события+порядок, ромб собственного 4-объёма §536) → slice.slice_build (моды/Dord).
    Возвращает срез (dict, как store.build_bent31, но без записи файла) — готов для Lab31(W=срез)."""
    if 'rho_r' in source:
        r_src = np.asarray(source['r'], float); rho_src = np.asarray(source['rho_r'], float)
        r_fine = np.linspace(0.0, r_out or h + 8, n)                              # мелкая сетка на весь срез (как slice_shape) — иначе край таблицы Optic короток
        rho_fine = np.interp(r_fine, r_src, rho_src, left=rho_src[0], right=0.0)
        tab = slice_from_density(rho_fine, r_fine, omega)
    else:
        tab = law.slice_shape(source['M'], source['Rs'], omega, r_out=r_out or h + 8, n=n); tab['omega'] = float(omega)
    om = float(tab['omega'])                                                     # фактическая калибровка вложения (адаптивная у плотности)
    c = np.zeros(4)
    X = bent.world_on_cut(tab, om, c, bent.diamond_size(tab, c, h), rho, seed=seed, diamond=True, verbose=verbose)
    S = sl.slice_build(rho, h, R, T, X=X, full=True)
    S['XA'] = S['XA'][:, :4]; S['xc'] = S['xc'][:4]
    S['tabr'] = tab['r']; S['tabf'] = tab['f']; S['tabh'] = tab['h']; S['M'] = float(tab.get('M', 0.0)); S['omega'] = om
    return S


def matter_source(particles, r_out=20.0, nbins=200):
    """источник вещества из частиц ПО СОРТУ — начальные данные (сорт, место, импульс), НЕ подобранные M/Rs.
    Масса каждого сорта выведена кристаллом (instruments.masses.spectrum → world.particle.crystal_mass, ГэВ) → единицы мира G·m=ℓ_P·m/M_P (instruments.bent.body_M).
    Радиальная плотность массы — из вкладов частиц по их местам. Возвращает {'rho_r','r'} для geometry_from_matter.
    Принцип: мир задаётся минимальными начальными данными (сорта/места/импульсы + ρ), массы/связи/геометрия ВЫВОДЯТСЯ, не подбираются константами."""
    from goldlab.instruments import masses as Mm
    from goldlab.instruments.bent import body_M
    Mm.use_in_world()
    r_grid = np.linspace(0.0, r_out, nbins + 1); r_mid = 0.5 * (r_grid[1:] + r_grid[:-1])
    shell_vol = 4 * np.pi / 3 * (r_grid[1:] ** 3 - r_grid[:-1] ** 3)
    mass_in_bin = np.zeros(nbins)
    for p in particles:
        M = body_M(1, p.sort)                                                    # выведенная масса сорта в единицах мира (не подобрана)
        rp = float(np.linalg.norm(np.asarray(p.x, float)))
        bi = int(np.clip(np.digitize(rp, r_grid) - 1, 0, nbins - 1))
        mass_in_bin[bi] += M
    return {'rho_r': mass_in_bin / np.maximum(shell_vol, 1e-12), 'r': r_mid}


# ---------- единый оператор F ----------
class UnifiedF:
    """единый оператор мира F: Z = (срез, вещество). solve_slice (геометрия из вещества) → levels/propagate (вещество на том же срезе).
    Стационарные решения — неподвижные точки (stationary); динамика — step с перестройкой геометрии. Один H, без смены правил."""
    def __init__(self, source, omega=0.25, h=12.0, R=9.0, T=3.0, rho=1.0, seed=0, wall=5.0, wallw=1.0):
        self.source = source; self.omega = omega; self.h = h; self.R = R; self.T = T; self.rho = rho; self.seed = seed
        self.wall = wall; self.wallw = wallw; self.slice = None; self.lab = None; self.transfer_norm = 1.0

    def solve_slice(self, verbose=False):
        """перестроить геометрию среза из текущего вещества (self.source) и прибор вещества на ней."""
        self.slice = geometry_from_matter(self.source, self.omega, self.h, self.R, self.T, self.rho, self.seed, verbose=verbose)
        self.lab = Lab31(wall=self.wall, wallw=self.wallw, W=self.slice)
        return self.slice

    def levels(self, m, U=None, rate=None, nlev=8):
        """стационарные решения вещества массы m на текущем срезе (H=√N·H₀·√N+U+стенка): (E−m, ⟨r⟩, состояния)."""
        if self.lab is None: self.solve_slice()
        return self.lab.levels(m, U, rate, nlev)

    def field(self, coupling, lamg=0.75, how='σ̂'):
        """поле из счёта на текущем срезе (law.static31/count_field31)."""
        if self.lab is None: self.solve_slice()
        return self.lab.field(coupling, lamg, how)

    def stationary(self, m, iters=6, mix=0.5, nbins=48, r_max=None, verbose=False):
        """самосогласованное стационарное решение: нижнее состояние вещества массы m задаёт плотность → геометрию → вещество… до неподвижной точки.
        Атом/барион/звезда — неподвижные точки F (план IV). Плотность |ψ|² бьётся по радиусам в ρ(r), источник перестраивается (mix — смешивание для устойчивости).
        Возвращает историю энергий E−m (сходимость = неподвижная точка). Геометрия перестраивается из вещества на каждой итерации (world_on_cut, минуты)."""
        self.solve_slice(verbose=verbose)
        r_out = self.h + 8                                                       # таблица среза покрывает весь срез; вещество внутри R, дальше ρ=0
        r_grid = np.linspace(1e-6, r_out, nbins + 1); r_mid = 0.5 * (r_grid[1:] + r_grid[:-1])
        shell_vol = 4 * np.pi / 3 * (r_grid[1:] ** 3 - r_grid[:-1] ** 3)
        hist = []; prev_rho = None
        for it in range(iters):
            ev, rr, EV = self.lab.levels(m, nlev=1)
            dens = np.abs(EV[:, 0]) ** 2; dens /= dens.sum()
            bi = np.clip(np.digitize(self.lab.rA, r_grid) - 1, 0, nbins - 1)
            rho_r = np.bincount(bi, weights=dens, minlength=nbins) * m / np.maximum(shell_vol, 1e-12)
            if prev_rho is not None: rho_r = (1 - mix) * prev_rho + mix * rho_r
            prev_rho = rho_r; self.source = {'rho_r': rho_r, 'r': r_mid}
            hist.append(float(ev[0]))
            if verbose: print('  F stationary it=%d: E−m=%.5f, M_вещества=%.4f' % (it, ev[0], m), flush=True)
            if it < iters - 1: self.solve_slice(verbose=verbose)
        return hist

    def step(self, psi, dt, m, U=None, rate=None):
        """динамический шаг F: эволюция ψ на текущем срезе (propagate), затем перестройка геометрии из новой плотности (solve_slice).
        ψ — амплитуды на модах среза; после перестройки события среза ДРУГИЕ (иные места и число) — ψ переносится пространственной
        интерполяцией: амплитуда со старых событий берётся в ближайшие новые события (cKDTree, адиабатически при умеренном изгибе)
        и проецируется на новые моды; норма сохраняется. transfer_norm — ‖проекция‖ до перенормировки (качество переноса). Возвращает (ψ_new, slice)."""
        if self.lab is None: self.solve_slice()
        Vb = self.lab.Vb; k = self.lab.k
        E = np.sqrt(k ** 2 + m * m); Uw = self.lab.wall + (0 if U is None else U)
        if rate is None: Hb = Vb.T @ (Uw[:, None] * Vb) + np.diag(E)
        else: S = Vb.T @ (np.sqrt(rate)[:, None] * Vb); Hb = S @ (E[:, None] * S) + Vb.T @ (Uw[:, None] * Vb)
        R = 1.05 * float(np.abs(np.linalg.eigvalsh(Hb)).max())
        psi_new = cheb(lambda v: Hb @ v, R, c_exp(R, dt), psi)
        dens = np.abs(Vb @ psi_new) ** 2; dens /= dens.sum()
        # перестройка геометрии из новой плотности и перенос ψ на новые моды (события среза меняются — интерполяция + проекция)
        nbins = 48; r_grid = np.linspace(1e-6, self.h + 8, nbins + 1); r_mid = 0.5 * (r_grid[1:] + r_grid[:-1])
        shell_vol = 4 * np.pi / 3 * (r_grid[1:] ** 3 - r_grid[:-1] ** 3)
        bi = np.clip(np.digitize(self.lab.rA, r_grid) - 1, 0, nbins - 1)
        rho_r = np.bincount(bi, weights=dens, minlength=nbins) * m / np.maximum(shell_vol, 1e-12)
        Vold = Vb @ psi_new                                                            # амплитуда на СТАРЫХ событиях среза
        xa_old = self.lab.W['XA'][:, 1:] - self.lab.W['xc'][1:]
        self.source = {'rho_r': rho_r, 'r': r_mid}; self.solve_slice()
        xa_new = self.lab.W['XA'][:, 1:] - self.lab.W['xc'][1:]
        from scipy.spatial import cKDTree
        idx = cKDTree(xa_old).query(xa_new)[1]                                         # ближайшее старое событие для каждого нового (адиабатический перенос)
        raw = self.lab.Vb.T @ Vold[idx]                                                # проекция интерполированной ψ на НОВЫЕ моды
        self.transfer_norm = float(np.linalg.norm(raw))                                # качество переноса: ‖проекция‖ до перенормировки
        psi_on_new = raw / self.transfer_norm                                          # норма сохранена
        return psi_on_new, self.slice


# ---------- единый F на ЧИСТОМ движке (§729, шаг 3 унификации G4) ----------
class CleanF:
    """Единый оператор F на ЧИСТОМ движке обмена (§729): вещество — марш пропагатора+обмен `rules31.ExchangeWorld`
    (канон порядка), НЕ моды среза Lab31. Геометрия из вещества (bent path-order) — следующий подшаг; пока плоский мир
    (цилиндр) для сверки решателя вещества. levels(m,U) — связанная частота марша (E−m=ω−m); stationary — неподвижная точка
    (плотность |phi|² → поле → марш). Один движок ExchangeWorld, один читатель hinv, одно поле count_field (§727–728)."""
    def __init__(self, rho=1.0, al=0.8, H=12.0, R=5.0, TAU_COUNT=False, FIELD='links', LS=1.0):
        from goldlab.world import regions as Wd, rules31 as R31
        X = Wd.gold31(rho, 'cylinder', H=H, Rc=R, Rs=50.0).X
        self.ew = R31.ExchangeWorld(X, rho, al, LS=LS, TAU_COUNT=TAU_COUNT, FIELD=FIELD)
        self.rho = rho; self.al = al; self.H = H; self.R = R
    def levels(self, m, U=None, coupled=True, ref=None):
        """стационарное решение вещества массы m на чистом движке: связанная частота марша single (фаза G1). E−m=ω−m.
        U — внешнее поле (override поля ядра); coupled=False — свободная частица (ω≈m)."""
        w = self.ew.single(m, coupled, ref=ref, U=U)
        return w - m
    def phi(self, m, U=None, coupled=True):
        """амплитуда связанного состояния на событиях (для плотности |phi|² самосогласованности)."""
        return self.ew.single(m, coupled, U=U, raw=True)
    def solve_bent(self, source, omega=0.25, seed=0, verbose=False):
        """геометрия из вещества на ИЗОГНУТОМ порядке (§730, bent path-order §527): source {'M','Rs'}/{rho_r,r} →
        slice_from_density/slice_shape → bent.world_on_cut (Ordered, порядок=путь по срезу Optic) → ExchangeWorld (Cb из rel_bits).
        Вещество на том же изогнутом порядке, TAU_COUNT (счётный интервал). Без модов среза — чистый движок."""
        from goldlab.world import bent, law, rules31 as R31
        if 'rho_r' in source:
            tab = slice_from_density(np.asarray(source['rho_r'], float), np.asarray(source['r'], float), omega)
        else:
            om = float(omega)
            for _ in range(16):
                try:
                    tab = law.slice_shape(source['M'], source['Rs'], om, r_out=self.H + 8); break
                except ValueError:
                    om *= 2.0                                                          # вложение невозможно при этом ω — увеличиваем (f,h те же)
            else:
                raise ValueError('вложение среза невозможно даже при большом ω')
            tab['omega'] = om
        om = float(tab['omega']); c = np.zeros(4)
        X = bent.world_on_cut(tab, om, c, bent.diamond_size(tab, c, self.H), self.rho, seed=seed, diamond=True, verbose=verbose)
        self.ew = R31.ExchangeWorld(X, self.rho, self.al, TAU_COUNT=True)   # path-order (§527), счётный интервал
        self.bent_tab = tab
        return self.ew
    def stationary(self, m, iters=6, mix=0.5, nbins=48, verbose=False):
        """самосогласованная неподвижная точка на чистом движке: плотность |phi|² → гравитационный потенциал счёта (phi_count)
        → марш single → плотность… (аналог UnifiedF.stationary, но вещество на ExchangeWorld, не на модах среза).
        Геометрия пока плоская (потенциал из плотности, без перестройки событий) — bent path-order следующий подшаг."""
        r = self.ew.r; n = self.ew.n
        r_grid = np.linspace(1e-6, self.R + 5, nbins + 1); r_mid = 0.5 * (r_grid[1:] + r_grid[:-1])
        shell_vol = 4 * np.pi / 3 * (r_grid[1:] ** 3 - r_grid[:-1] ** 3)
        hist = []; prev_rho = None; U = None
        for it in range(iters):
            phi = self.ew.single(m, True, U=U, raw=True)
            dens = np.abs(phi) ** 2; dens /= max(dens.sum(), 1e-30)
            bi = np.clip(np.digitize(r, r_grid) - 1, 0, nbins - 1)
            rho_r = np.bincount(bi, weights=dens, minlength=nbins) * m / np.maximum(shell_vol, 1e-12)
            if prev_rho is not None: rho_r = (1 - mix) * prev_rho + mix * rho_r
            prev_rho = rho_r
            Phi, _ = phi_count(rho_r, r_mid)                                            # гравитационный потенциал счёта плотности
            U = np.interp(r, r_mid, Phi)                                                # на события
            w = self.ew.single(m, True, U=U)
            hist.append(float(w - m))
            if verbose: print('  CleanF stationary it=%d: E−m=%.5f' % (it, w - m), flush=True)
        return hist
    def stationary_bent(self, source, m, iters=3, mix=0.5, nbins=48, verbose=False):
        """ПОЛНАЯ изогнутая stationary (§731, движок закончен): геометрия из вещества на ИЗГНУТОМ порядке (bent path-order)
        ПЕРЕСТРАИВАЕТСЯ на каждой итерации. Вещество на изогнутом порядке (гравитация в path-order/интервале), плотность |phi|²
        → source → solve_bent (события+порядок заново) → вещество… неподвижная точка F. Аналог UnifiedF.stationary, но на чистом
        движке ExchangeWorld (не моды среза). Дорого: world_on_cut минуты на мир (Optic) — оптимизация потом (§726 stream/разреженность)."""
        self.solve_bent(source, verbose=verbose)
        r_grid = np.linspace(1e-6, self.H + 8, nbins + 1); r_mid = 0.5 * (r_grid[1:] + r_grid[:-1])
        shell_vol = 4 * np.pi / 3 * (r_grid[1:] ** 3 - r_grid[:-1] ** 3)
        hist = []; prev_rho = None
        for it in range(iters):
            phi = self.ew.single(m, False, raw=True)                                   # вещество на изогнутом порядке (гравитация в path-order)
            w = self.ew.single(m, False)
            dens = np.abs(phi) ** 2; dens /= max(dens.sum(), 1e-30)
            bi = np.clip(np.digitize(self.ew.r, r_grid) - 1, 0, nbins - 1)
            rho_r = np.bincount(bi, weights=dens, minlength=nbins) * m / np.maximum(shell_vol, 1e-12)
            if prev_rho is not None: rho_r = (1 - mix) * prev_rho + mix * rho_r
            prev_rho = rho_r
            hist.append(float(w - m))
            if verbose: print('  CleanF bent stationary it=%d: E−m=%.5f N=%d' % (it, w - m, self.ew.n), flush=True)
            if it < iters - 1: self.solve_bent({'rho_r': rho_r, 'r': r_mid}, verbose=verbose)   # геометрия из вещества заново
        return hist
