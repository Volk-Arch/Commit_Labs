"""ЛАБОРАТОРИЯ — один движок: мир из файла (world/store.py) + вставленные частицы (world/particle.py) → движение и взаимодействие (журнал track31-doc §514).
Своих правил здесь нет: оператор — оператор порядка на цепочке мира (world/threads.py), масса — поворот β·θ на глубоких событиях (θ — из сорта: отношения масс
кристалла), поле — счёт (world/law.py), тяготение — темп событий от вставленной массы. Античастица — та же частица с перевёрнутыми битами (заряд обратный),
она живёт по тому же оператору (положительные уровни) — моря нет.
  Lab11 — срез 1+1 (цепочка мира11): одна и две частицы (одна амплитуда на парах мест), электрическое поле и тяготение между ними.
  Lab31 — срез 3+1 (мир31): моды среза из порядка, энергия √(k² + m²), ядро — вставленная частица (самая длинная цепочка мира), поле и тяготение из счёта."""
import numpy as np
from goldlab.world import store, law
from goldlab.world.threads import order_op
from goldlab.world.mir import cheb, c_exp

# =====================================================================  1+1
class Lab11:
    def __init__(self, L=200.0, kmin=1):
        self.x, self.s, self.r, self.depth = store.chain(L); self.n = len(self.x); self.kmin = kmin; self._b = {}
        self.X2 = np.kron(self.x, [1, 1])
    # ---- частица: сорт → угол поворота θ (щель сетки с отношением масс кристалла) ----
    def H0(self, theta): return order_op(self.x[:, None], [0], np.where(self.depth >= self.kmin, theta, 0.0)).toarray()
    def bands(self, theta):
        key = round(float(theta), 12)
        if key not in self._b: e, W = np.linalg.eigh(self.H0(theta)); self._b[key] = (e, W, float(np.abs(e).min()))
        return self._b[key]
    def theta_for_gap(self, gap):
        lo, hi = 0.0, 1.5
        for _ in range(40):
            mid = (lo + hi) / 2; lo, hi = (mid, hi) if self.bands(mid)[2] < gap else (lo, mid)
        return (lo + hi) / 2
    def insert(self, particles, top=0.3):
        """вставить частицы: каждой — θ своего сорта (щели с отношениями масс кристалла, тяжёлому — top), пакет у места x с импульсом k (выше щели)."""
        from goldlab.world.particle import grid_masses
        gaps = grid_masses(particles, top); out = []
        for p, gp in zip(particles, gaps):
            th = self.theta_for_gap(gp); e, W, m = self.bands(th); out.append(dict(p=p, theta=th, e=e, W=W, m=m, f=self.packet(e, W, p.x, p.k, p.width)))
        return out
    def packet(self, e, W, x0, k0=0.0, w=6.0):
        g = np.exp(-(self.x - x0) ** 2 / (2 * w * w) + 1j * k0 * (self.x - x0)); P = W[:, e > 0]; f = P @ (P.conj().T @ np.kron(g, [1, 0])); return f / np.linalg.norm(f)
    # ---- две частицы ----
    def pair(self, a, b):
        psi = np.outer(a['f'], b['f'])
        if a['p'].sort == b['p'].sort and a['p'].anti == b['p'].anti: psi = psi + psi.T if a['p'].boson else psi - psi.T          # одинаковые: бозоны (свет) — симметрично, фермионы — антисимметрично
        return psi / np.linalg.norm(psi)
    def field(self, a, b, g):
        """электрическое поле пары — счёт (law.coulomb11) с зарядами из сортов."""
        return law.coulomb11(self.x, a['p'].charge, b['p'].charge, g)
    def step(self, psi, a, b, V, dt=1.0):
        """шаг без тяготения: ½ поля, каждая частица по своему оператору (точно в своём базисе), ½ поля."""
        h = np.exp(-0.5j * V * dt); psi = h * psi; c = a['W'].conj().T @ psi @ b['W'].conj(); c *= np.exp(-1j * (a['e'][:, None] + b['e'][None, :]) * dt)
        return h * (a['W'] @ c @ b['W'].T)
    def gravity_op(self, a, b, kappa, V=None):
        """оператор пары с тяготением: H = √N₁(H₁⊗1)√N₁ + √N₂(1⊗H₂)√N₂ + V; N — темп от массы другой частицы (её щель — энергия поворотов)."""
        N1, N2 = law.pair_rates11(self.x, a['m'], b['m'], kappa); S1, S2 = np.sqrt(N1), np.sqrt(N2); H1 = self.H0(a['theta']); H2 = self.H0(b['theta'])
        def mul(v): out = S1 * (H1 @ (S1 * v)) + S2 * ((S2 * v) @ H2.T); return out if V is None else out + V * v
        R = 1.05 * (max(np.abs(a['e']).max(), np.abs(b['e']).max()) * 2 * float(max(N1.max(), N2.max()))) + (0 if V is None else float(np.abs(V).max()))
        return mul, R
    def evolve_op(self, psi, mul, R, steps, dt=1.0, probe=None):
        c = c_exp(R, dt); out = []
        for _ in range(steps):
            if probe is not None: out.append(probe(psi))
            psi = cheb(mul, R, c, psi)
        return psi, out
    def run(self, psi, a, b, V, steps, dt=1.0, probe=None):
        out = []
        for _ in range(steps):
            if probe is not None: out.append(probe(psi))
            psi = self.step(psi, a, b, V, dt)
        return psi, out
    # ---- приборы, которыми смотрят на пару (только чтение) ----
    def separation(self, psi): return float((np.abs(psi) ** 2 * np.abs(self.X2[:, None] - self.X2[None, :])).sum())
    def positions(self, psi):
        w = np.abs(psi) ** 2; return float((w.sum(1) * self.X2).sum()), float((w.sum(0) * self.X2).sum())

    # ---- излучение: заряд в нити испускает свет (одно возбуждение: «электрон» и «электрон + свет») ----
    def emit(self, theta, g, X=None, i0=2, ts=None, ge=None):
        """электрон (положительные частоты, моря нет) связан нитью ½g·|x − X| с неподвижным противоположным зарядом в X, начинает в уровне i0 и может перейти ниже,
        выпустив свет вершиной (law.emission_vertex, g_e = √g). Свет — безмассовая амплитуда (θ = 0). Возвращает P(t) начального уровня, плотность света по местам,
        энергию света, доли по ветвям и золотое правило Γ = 2πΣ|M|²δ(ΔE − ω)."""
        x = self.x; X = x.mean() if X is None else X; ge = np.sqrt(g) if ge is None else ge; ts = np.linspace(0, 500, 51) if ts is None else ts
        e0, W0 = self.bands(theta)[:2]; Pp = W0[:, e0 > 0]; Ub = np.kron(0.5 * g * np.abs(x - X), [1, 1])
        ee, cb = np.linalg.eigh(np.diag(e0[e0 > 0]) + Pp.conj().T @ (Ub[:, None] * Pp)); We = Pp @ cb
        eg, Wg = self.bands(0.0)[:2]; pg = eg > 1e-9; eg, Wg = eg[pg], Wg[:, pg]; low = list(range(i0))
        M, chi = law.emission_vertex(We, i0, low, Wg, ge)
        D = np.concatenate([[ee[i0]], (ee[low][:, None] + eg[None, :]).ravel()]); H = np.diag(D).astype(complex); H[0, 1:] = np.conj(M.ravel()); H[1:, 0] = M.ravel()
        w, V = np.linalg.eigh(H); cc = V.conj().T[:, 0]; P = []; dens = []; Eph = []
        for t in ts:
            c = V @ (np.exp(-1j * w * t) * cc); P.append(abs(c[0]) ** 2); B = c[1:].reshape(len(low), -1)
            dens.append((abs(np.einsum('jk,ak->ja', B, chi)) ** 2).sum(0)); Eph.append(float((abs(B) ** 2 * eg[None, :]).sum() / max((abs(B) ** 2).sum(), 1e-30)))
        br = (abs(B) ** 2).sum(1); P = np.array(P); ok = (P > 0.05) & (ts > 0.12 * ts[-1]); G = -np.polyfit(ts[ok], np.log(P[ok]), 1)[0] if ok.sum() > 2 else np.nan
        A = np.abs(M) ** 2; Dl = ee[low][:, None] + eg[None, :]; eta = 0.01               # золотое правило через резольвенту: Γ = −2 Im Σ(E), Σ = Σ_k |M|²/(E − E_jk + iη), η — несколько шагов частот
        E1 = ee[i0] + (A / (ee[i0] - Dl + 1j * eta)).sum().real                            # уровень со своим (лэмбовским) сдвигом
        Gj = -2 * (A / (E1 - Dl + 1j * eta)).sum(1).imag
        return dict(ts=ts, P=P, dens=np.array(dens), Eph=np.array(Eph), branch=br / br.sum(), Gamma=G, golden=Gj, levels=ee[:i0 + 1], X=X, ge=ge)

def spectrum(C, top=np.pi, npts=6001):
    steps = len(C); win = np.hanning(2 * steps)[steps:]; om = np.linspace(0, top, npts)
    S = np.abs(np.exp(1j * np.outer(om, np.arange(steps))) @ (np.asarray(C) * win)); return om, S / S.max()

def peaks(om, S, lo, thr=0.05):
    return [om[i] for i in range(1, len(om) - 1) if S[i] > S[i - 1] and S[i] > S[i + 1] and S[i] > thr and om[i] > lo]

# =====================================================================  3+1
class Lab31:
    """срез 3+1 из порядка (мир31): моды — оператор «общее будущее» Q, энергия √(k² + m²) (в полосе разрешения по закону Вейля);
    вставленная частица-ядро — самая длинная цепочка мира от нижней вершины к центру среза (её мировая линия); поле — счёт событий ядра (law.count_field31)
    или его установившаяся часть на расстоянии из порядка σ̂ (law.static31); тяготение — темп N = 1 + Φ, H = √N·H₀·√N."""
    def __init__(self, wall=5.0, wallw=1.0, world='мир31', W=None):
        W = self.W = store.load(world) if W is None else W; self.A = W['A']; self.R = float(W['R']); self.g = float(W['g'])   # W — готовый срез (единый оператор F строит геометрию из вещества, world/unified.py)
        self.inb = W['kk'] <= float(W['Kres']); self.Vb = W['V'][:, self.inb]; self.k = W['kk'][self.inb]
        self.ic = int(W['ic']); sig = W['Dord'][:, self.ic]; self.sigma = np.where(np.isfinite(sig), sig, np.nanmax(np.where(np.isfinite(sig), sig, np.nan)))
        self.rA = np.linalg.norm(W['XA'][:, 1:] - W['xc'][1:], axis=1); self.wall = np.where(W['rhA'] > self.R - wallw, wall, 0.0); self._chain = None
    def nucleus(self):
        """мировая линия ядра: самая длинная цепочка от нижней вершины мира к центру среза (индексы событий мира) и число событий в её интервале."""
        if self._chain is None:
            from goldlab.world.slice import rel_rows, longest_chain
            X = self.W['X']; n = len(X); c = int(self.A[self.ic]); p0 = int(np.argmin(self.W['th']))
            Iv = np.nonzero(rel_rows(X, np.array([p0]))[0] & rel_rows(X, np.arange(n), np.array([c]))[:, 0])[0]; Iv = np.r_[p0, Iv]
            ch = Iv[longest_chain(X[Iv], rel_rows(X, Iv, Iv))]; self._chain = (ch[ch != c], len(Iv) - 1)
        return self._chain
    def green(self):
        """K⁻² — резольвента лапласиана порядка (моды/k из оператора Q): матрица Green конечного среза (шар Неймана), БЕЗ расстояния.
        Единый корректный инструмент: поле ядра green()[:,ic], e–e отталкивание green(), гравитация Φ=green()@dens (вместо biased static31(Dord)).
        Короткое расстояние регулирует полоса мод Kres. Поле = точное (1s/точное=0.994, §660–662). Делегирует прибору instruments.resolvent (§773)."""
        from goldlab.instruments import resolvent
        return resolvent.green(self.W)
    def field(self, coupling, lamg=0.75, how='счёт'):
        """поле ядра на событиях среза. **'резольвента'** — K⁻² лапласиана порядка (моды/k из оператора Q): гладкое, равно точному полю
        конечного среза (шар Неймана), БЕЗ расстояния и без 1/r руками (poisson31/slice4 §7, 1s/точное=1.001) — корректный метод; короткое
        расстояние регулирует полоса мод Kres (физическое разрешение), отдельный Λ не нужен;
        'счёт' — запаздывающая сумма по цепочке ядра (count_field31, сходится к статике при длинной истории, мир молод — ±25%);
        'σ̂' — static31 на расстоянии из порядка (ПРИБЛИЖЕНИЕ: biased σ̂ ~2–3% + бесконечное пространство без конечных поправок; для точной работы — резольвента)."""
        if how == 'резольвента':
            from goldlab.instruments import resolvent
            return resolvent.field(self.W, coupling)
        if how == 'счёт': ch, ni = self.nucleus(); return law.count_field31(self.W, ch, ni, coupling, lamg)
        return law.static31(self.sigma, coupling, lamg, self.g)
    def levels(self, m, U=None, rate=None, nlev=8):
        """уровни частицы массы m: H = √N·H₀·√N + U + стенка в полосе мод; возвращает (E − m, ⟨r⟩, состояния на событиях среза)."""
        Vb, E = self.Vb, np.sqrt(self.k ** 2 + m * m); Uw = self.wall + (0 if U is None else U)
        if rate is None: Hb = Vb.T @ (Uw[:, None] * Vb) + np.diag(E)
        else: S = Vb.T @ (np.sqrt(rate)[:, None] * Vb); Hb = S @ (E[:, None] * S) + Vb.T @ (Uw[:, None] * Vb)
        ev, EV = np.linalg.eigh(Hb); EV = Vb @ EV[:, :nlev]; return ev[:nlev] - m, (EV ** 2 * self.rA[:, None]).sum(0), EV

    def _pair_ops(self, m1, m2, coupling, lamg, Kmax, U1, U2, kappa, shift):
        """операторы пары в полосе мод: matvec на матрице амплитуд C (мода₁ × мода₂). Тяготение пары (kappa) — тот же темп, что у ядра, но источник — партнёр:
        частица 1 в событии a идёт с темпом N₁(a, b) = 1 + Φ(σ̂_ab; ½κm₂), частица 2 — N₂ = 1 + Φ(σ̂_ab; ½κm₁) (пара событий считается один раз — как в 1+1, law.pair_rates11);
        H = √N₁·h₁·√N₁ + √N₂·h₂·√N₂ на парах событий (масса — внутри h, поэтому темп замедляет и повороты)."""
        sel = self.k <= Kmax; Vb = self.Vb[:, sel]; kk = self.k[sel]; M = Vb.shape[1]
        G = self.green(); rs = float(self.W['rho_s']); U = -4 * np.pi * coupling * rs * G   # электрическое взаимодействие — резольвента K⁻² (без расстояния, §663)
        D = self.W['Dord']; D = np.where(np.isfinite(D), D, np.nanmax(np.where(np.isfinite(D), D, np.nan)))   # расстояние — только для гравитации-темпа (конвенция body_count)
        h1 = Vb.T @ ((self.wall + (0 if U1 is None else U1))[:, None] * Vb) + np.diag(np.sqrt(kk ** 2 + m1 * m1) - (m1 if shift else 0))
        h2 = Vb.T @ ((self.wall + (0 if U2 is None else U2))[:, None] * Vb) + np.diag(np.sqrt(kk ** 2 + m2 * m2) - (m2 if shift else 0))
        E = lambda C: Vb @ C @ Vb.T; P = lambda S: Vb.T @ S @ Vb
        if not kappa:
            def mv(C): return h1 @ C + C @ h2.T + P(U * E(C))
        else:
            if shift: h1 = h1 + m1 * np.eye(M); h2 = h2 + m2 * np.eye(M)          # темп действует на всю энергию (с массой); сдвиг — после
            s1 = np.sqrt(np.maximum(1 + law.static31(D, 0.5 * kappa * m2, lamg, self.g), 0.01)); s2 = np.sqrt(np.maximum(1 + law.static31(D, 0.5 * kappa * m1, lamg, self.g), 0.01))   # гравитация-темп — static31 (конвенция body_count, отношения)
            def mv(C):
                S = E(C); X1 = P(s1 * S); X2 = P(s2 * S); out = P(s1 * E(h1 @ X1)) + P(s2 * E(X2 @ h2.T)) + P(U * S)
                return out - (m1 + m2) * C if shift else out
        return mv, M, Vb, U, h1, h2

    def pair_levels(self, m1, m2, coupling, lamg=0.75, Kmax=1.5, k=3, U1=None, U2=None, kappa=None):
        """две частицы на срезе — одна амплитуда на парах событий: H = h₁ ⊗ 1 + 1 ⊗ h₂ + U(σ̂_ab), h = E(k) + U₁ (поле ядра, если есть) + стенка;
        U — установившаяся часть счёта на расстоянии из порядка между событиями среза (law.static31): coupling > 0 — притяжение (частица и античастица),
        < 0 — отталкивание (два одноимённых заряда); kappa — тяготение пары темпом (_pair_ops); моды до Kmax. Возвращает нижние уровни − (m₁ + m₂) и число мод."""
        from scipy.sparse.linalg import LinearOperator, eigsh
        mv_, M, *_ = self._pair_ops(m1, m2, coupling, lamg, Kmax, U1, U2, kappa, False)
        def mv(v): return mv_(v.reshape(M, M)).ravel()
        ev = eigsh(LinearOperator((M * M, M * M), matvec=mv, dtype=float), k=k, which='SA', tol=1e-8)[0]; return np.sort(ev) - m1 - m2, M

    def pair_evolve(self, m1, m2, coupling, x1, k1, x2, k2, ts, lamg=0.75, Kmax=1.5, w1=1.6, w2=1.0, U1=None, U2=None, dens=False, progress=None, kappa=None, mom=False):
        """две частицы во времени на срезе — одна амплитуда на парах событий: ψ(t) = e^{−iHt}ψ₀, H как в pair_levels (энергии отсчитаны от m₁ + m₂; kappa — тяготение пары темпом);
        ψ₀ — произведение пакетов, вставленных в места x₁, x₂ с импульсами k₁, k₂ (место и импульс — вставка частицы; места событий — только для чтения).
        Возвращает средние места обеих частиц по времени (T × 2 × 3) и норму в полосе."""
        from goldlab.world.mir import cheb, c_exp
        xa = self.W['XA'][:, 1:] - self.W['xc'][1:]
        mv, M, Vb, U, h1, h2 = self._pair_ops(m1, m2, coupling, lamg, Kmax, U1, U2, kappa, True)
        def pk(x0, k0, w): f = Vb.T @ np.exp(-((xa - x0) ** 2).sum(1) / (4 * w * w) + 1j * xa @ k0); return f / np.linalg.norm(f)
        C = np.outer(pk(np.asarray(x1, float), np.asarray(k1, float), w1), pk(np.asarray(x2, float), np.asarray(k2, float), w2))
        sh = (m1 + m2) if kappa else 0.0
        R = float(np.abs(np.linalg.eigvalsh(h1 - (m1 * np.eye(M) if kappa else 0))).max() + np.abs(np.linalg.eigvalsh(h2 - (m2 * np.eye(M) if kappa else 0))).max() + np.abs(U).max()) * 1.05
        if kappa: R += 1.05 * (m1 + m2) * float(np.abs(law.static31(np.array([1e-9]), kappa * max(m1, m2), lamg, self.g))[0])   # запас на темп
        out = []; D_ = []; t = 0.0; Pm = []
        if mom:                                                                     # прибор импульса по модам (§589): p_j = (i/2)[h², y_j] в полосе, h² = k² + m² — свободная часть
            kk = self.k[self.k <= Kmax]; Y = [Vb.T @ (xa[:, j][:, None] * Vb) for j in range(3)]
            Pop = lambda m: [0.5j * ((kk ** 2)[:, None] - (kk ** 2)[None, :]) * Yj for Yj in Y]; P1, P2 = Pop(m1), Pop(m2)
        for tt in ts:
            if tt > t + 1e-12: C = cheb(mv, R, c_exp(R, tt - t), C); t = tt
            S = Vb @ C @ Vb.T; q = np.abs(S) ** 2; n = q.sum(); out.append(np.stack([q.sum(1) @ xa, q.sum(0) @ xa]) / n)
            if mom:
                nc = (np.abs(C) ** 2).sum(); Pm.append([[float(np.real(np.vdot(C, Pj @ C)) / nc) for Pj in P1], [float(np.real(np.vdot(C, C @ Pj.T)) / nc) for Pj in P2]])
            if dens: D_.append((q.sum(1) / n, q.sum(0) / n))
            if progress and progress(len(out) / len(ts)) is False: break
        if mom: return np.array(out), np.array(Pm)
        return (np.array(out), D_) if dens else np.array(out)
