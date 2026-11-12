"""Лёгкие кварки, шаг 2: уравнение щели (одетый вакуум) на СРЕЗЕ — слое событий золотого кристалла (три расстояния в отношении τ).
КАНОН (19–20 окт., dirac-doc §64): кварк меряет расстояние вдоль среза СЧЁТОМ событий (x_j = j·ā); на счётной цепочке точная производная — синк
(h0_count), масса локальная; закон поля цвета — по настоящим x, без нулевой моды (vlin). «По линейке» (h0_order/h0_order2 на настоящих x) знак моря
на квазикристалле путает низкие и зернистые импульсы — свободный кварк получает ложную щель, растущую при измельчении (второе дно §53.1 в новом виде).
Ранние варианты (стаггер-фермион h0, равномерная/фибоначчиева цепочка chain) оставлены для истории: у стаггера нет точной киральности (пион 0.28g).
Море — знак одночастичного гамильтониана: Π = sign(h), заполненные — Π = −1. Взаимодействие — мгновенный линейный закон цвета (большое N, только обмен —
это и есть уравнение щели Барса — Грина в координатах): h = h₀ + Σ, Σ_jk = (σ/2)|x_j − x_k|·Π_jk, σ = πγ. Итерация до самосогласования.
Конденсат на цвет ⟨ψ̄ψ⟩/N = (1/L)Σ_j (−1)^j ⟨n_j⟩ (середина цепочки). Мезоны — малые колебания моря во времени (зависящий от времени Хартри — Фок = RPA):
i dΠ/dt = [h[Π], Π], толчок псевдоскаляром, частоты отклика = массы мезонов. Эталон — bars_green.py (γ = 1, g = √2: пион 0 при m = 0, конденсат −1/√6).
Цепочки: UNI — равномерная (контроль), GOLD — слой золотого кристалла (фибоначчиева цепочка: два расстояния в отношении τ)."""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import os, math, time, numpy as np
TAU = (1 + 5 ** 0.5) / 2; SG = float(os.environ.get("SG", "-1")); OMIN = float(os.environ.get('OMIN', '0.25'))

def chain(kind, n, a):
    if kind == 'UNI': return np.arange(n) * a
    # фибоначчиева цепочка = слой золотого кристалла: точки x = j + (тень в окне) — сечение и проекция (то же правило, что core.crystal в 1D)
    # прямое: слово Фибоначчи L S L L S … длиной n, L = a·τ^{1/2}, S = a·τ^{−1/2} (среднее ≈ a)
    w = 'L'
    while len(w) < n: w = ''.join('LS' if c == 'L' else 'L' for c in w)
    d = np.array([TAU ** 0.5 if c == 'L' else TAU ** -0.5 for c in w[:n - 1]]); d *= a * (n - 1) / d.sum()
    return np.r_[0.0, np.cumsum(d)]

def h0(x, m, hop):
    n = len(x); d = np.diff(x); H = np.zeros((n, n), complex)
    if hop == 'bond': t = 1 / (2 * d)                                   # t_j = 1/(2 a_j)
    else: t = 1 / (2 * d.mean()) * np.ones_like(d)
    for j in range(n - 1): H[j, j + 1] = -1j * t[j]; H[j + 1, j] = 1j * t[j]
    H += np.diag(m * (-1.0) ** np.arange(n)); return H

def sign_h(H):
    e, V = np.linalg.eigh(H); return (V * np.sign(e)) @ V.conj().T, e

def vlin(x):
    """Закон поля цвета в 1+1: |x − y| (функция Грина ∂²) БЕЗ нулевой моды — двойное центрирование с весами ячеек (нейтральность по цвету;
    в импульсах это конечная часть Адамара: у −2/q² нет q = 0). Без этого постоянная ~L/3 ведёт моря в «симметричную» фазу."""
    d = np.diff(x); w = np.r_[d[0], 0.5 * (d[1:] + d[:-1]), d[-1]]; w = w / w.sum(); R = np.abs(x[:, None] - x[None, :])
    J = np.eye(len(x)) - np.ones((len(x), 1)) @ w[None, :]; return J @ R @ J.T

def gap(x, m, sig, hop, seed=0.6, it=600, mix=0.5, tol=1e-7):
    D = vlin(x); H0 = h0(x, m, hop); Pi, _ = sign_h(h0(x, m + seed, hop)); res = 1.0
    for k in range(it):
        H = H0 + SG * 0.5 * sig * D * Pi; Pn, e = sign_h(H); res = np.abs(Pn - Pi).max(); Pi = mix * Pn + (1 - mix) * Pi
        if res < tol: break
    H = H0 + SG * 0.5 * sig * D * Pi; Pi, e = sign_h(H); return Pi, H, e, res, k

def condensate(x, Pi):
    n = len(x); mid = slice(n // 4, 3 * n // 4); nj = 0.5 * (1 - np.real(np.diag(Pi))); s = (-1.0) ** np.arange(n)
    return (s[mid] * nj[mid]).sum() / (x[mid][-1] - x[mid][0] + np.diff(x).mean())

def tdhf(x, m, sig, hop, Pi0, T=60.0, dt=0.05, eps=1e-3, kick='ps'):
    """Малые колебания моря: Π(0) = e^{iεG}Π₀e^{−iεG}, i dΠ/dt = [h[Π], Π] (шаг — экспонента h в середине шага, 2-й порядок). Сигнал — ⟨G⟩(t) − ⟨G⟩₀."""
    n = len(x); D = vlin(x); H0 = h0(x, m, hop); mid = (np.arange(n) > n // 4) & (np.arange(n) < 3 * n // 4)
    G = np.zeros((n, n), complex); s = (-1.0) ** np.arange(n)
    for j in range(n - 1):                                               # псевдоскаляр ψ̄iγ5ψ на стаггерах ~ i(c†_j c_{j+1} − h.c.)(−1)^j·(весом середины)
        if mid[j]: G[j, j + 1] = 1j * s[j]; G[j + 1, j] = -1j * s[j]
    e, V = np.linalg.eigh(G); U = (V * np.exp(1j * eps * e)) @ V.conj().T; Pi = U @ Pi0 @ U.conj().T
    obs = lambda P: np.real(np.trace(G @ P)); o0 = obs(Pi0); ts, sg = [], []
    for k in range(int(T / dt) + 1):
        ts.append(k * dt); sg.append(obs(Pi) - o0)
        H = H0 + SG * 0.5 * sig * D * Pi; e, V = np.linalg.eigh(H); Uh = (V * np.exp(-0.5j * dt * e)) @ V.conj().T; Pm = Uh @ Pi @ Uh.conj().T   # пол-шага
        H = H0 + SG * 0.5 * sig * D * Pm; e, V = np.linalg.eigh(H); Uf = (V * np.exp(-1j * dt * e)) @ V.conj().T; Pi = Uf @ Pi @ Uf.conj().T
    return np.array(ts), np.array(sg)

def freqs(ts, sg, wmax=6.0, k=3):
    om = np.linspace(0.02, wmax, 3000); win = np.hanning(len(ts)); S = np.abs(np.array([(sg * win * np.exp(-1j * w * ts)).sum() for w in om])); S /= S.max()
    pk = [(om[i], S[i]) for i in range(1, len(om) - 1) if S[i] > S[i - 1] and S[i] > S[i + 1] and S[i] > 0.05]
    return sorted(sorted(pk, key=lambda z: -z[1])[:k], key=lambda z: z[0])

def rpa(x, m, sig, hop, Pi, k=6):
    """Линейный отклик моря (RPA = малые колебания ЗХФ) прямо как задача на собственные: в базисе ХФ δΠ имеет блоки ph и hp;
    ω[X; Y] = [[Δ − 2cW₁, −2cW₂], [2cW₃, −Δ + 2cW₄]][X; Y], c = SG·σ/2, W_{ab,cd} = Σ_xy ψ_a*(x)ψ_c(x)V_xy ψ_d*(y)ψ_b(y). Возвращает низшие ω > 0 и max |Im ω|."""
    D = vlin(x); H = h0(x, m, hop) + SG * 0.5 * sig * D * Pi; e, V = np.linalg.eigh(H); P = np.nonzero(e > 0)[0]; Hh = np.nonzero(e < 0)[0]
    c = SG * 0.5 * sig; Vp, Vh = V[:, P], V[:, Hh]; npp, nh = len(P), len(Hh)
    # W1_{ph,p'h'} = Σ ψ_p*(x)ψ_p'(x) V ψ_h'*(y)ψ_h(y);  W2_{ph,h'p'} = Σ ψ_p*ψ_h'(x) V ψ_p'*ψ_h(y)
    Tpp = np.einsum('xa,xb->abx', Vp.conj(), Vp); Thh = np.einsum('xa,xb->abx', Vh.conj(), Vh); Tph = np.einsum('xa,xb->abx', Vp.conj(), Vh)
    W1 = np.einsum('acx,xy,dby->abcd', Tpp, D, Thh, optimize=True)            # a=p, c=p', d=h', b=h  → (p, h, p', h')
    W2 = np.einsum('acx,xy,dby->abcd', Tph, D, Tph, optimize=True)   # a=p, c=h', d=p', b=h → (p, h, h', p')
    Nph = npp * nh; A = np.diag((e[P][:, None] - e[Hh][None, :]).ravel()) - 2 * c * W1.reshape(Nph, Nph)
    B = -2 * c * W2.transpose(0, 1, 3, 2).reshape(Nph, Nph)                 # (p,h | p',h') для Y_{h'p'}
    M = np.block([[A, B], [-B.conj(), -A.conj()]]); w = np.linalg.eigvals(M)
    pos = np.sort(w.real[(w.real > 1e-6) & (np.abs(w.imag) < 1e-6)]); return pos[:k], np.abs(w.imag).max()


def vlin_dof(xd, xs):
    """vlin для степеней свободы: позиции xd (каждая — одна из точек xs), центрирование по точкам."""
    Vs = vlin(xs); idx = np.searchsorted(xs, xd); return Vs[np.ix_(idx, idx)]

def gap_h(H0, D, sig, Pi0, it=2000, mix=0.5, tol=1e-8):
    Pi = Pi0; res = 1.0
    for k in range(it):
        H = H0 + SG * 0.5 * sig * D * Pi; Pn, e = sign_h(H); res = np.abs(Pn - Pi).max(); Pi = mix * Pn + (1 - mix) * Pi
        if res < tol: break
    H = H0 + SG * 0.5 * sig * D * Pi; Pi, e = sign_h(H); return Pi, H, e, res, k

def rpa_h(H0, D, sig, Pi, k=6, sparse_n=None):
    H = H0 + SG * 0.5 * sig * D * Pi; e, V = np.linalg.eigh(H); P = np.nonzero(e > 0)[0]; Hh = np.nonzero(e < 0)[0]; c = SG * 0.5 * sig
    Vp, Vh = V[:, P], V[:, Hh]; npp, nh = len(P), len(Hh)
    Tpp = np.einsum('xa,xb->abx', Vp.conj(), Vp); Thh = np.einsum('xa,xb->abx', Vh.conj(), Vh); Tph = np.einsum('xa,xb->abx', Vp.conj(), Vh)
    W1 = np.einsum('acx,xy,dby->abcd', Tpp, D, Thh, optimize=True); W2 = np.einsum('acx,xy,dby->abcd', Tph, D, Tph, optimize=True)
    Nph = npp * nh; A = np.diag((e[P][:, None] - e[Hh][None, :]).ravel()) - 2 * c * W1.reshape(Nph, Nph); B = -2 * c * W2.transpose(0, 1, 3, 2).reshape(Nph, Nph)
    M = np.block([[A, B], [-B.conj(), -A.conj()]])
    if sparse_n:
        from scipy.sparse.linalg import eigs
        w = eigs(M, k=sparse_n, sigma=0.0, return_eigenvectors=False)
    else: w = np.linalg.eigvals(M)
    pos = np.sort(w.real[(w.real > 1e-6) & (np.abs(w.imag) < 1e-5)]); return pos[:k], np.abs(w.imag).max()

def slac(n, a):
    j = np.arange(n); d = j[:, None] - j[None, :]; Dm = np.where(d != 0, (-1.0) ** d / (np.where(d != 0, d, 1) * a), 0.0); return Dm      # sinc-производная

def cells(xs):
    d = np.diff(xs); return np.r_[d[0], 0.5 * (d[1:] + d[:-1]), d[-1]]

def h0_order(xs, m):
    """Свободный кварк на срезе БЕЗ решётки: знак моря Π₀ — из вакуума порядка (функция интервала; на срезе интервал = Δx):
    ядра p/E → (i m/π)K1(m|r|)·sign r (при m = 0 — 1/(πr), Гильберт), m/E → (m/π)K0(m|r|) (диагональ — среднее по ячейке);
    энергия E = √(−Δ + m²), Δ — лапласиан цепочки (локальный, без двойников). h₀ = ½{Π₀, E} (в непрерывном [Π₀, E] = 0 и h₀ = Π₀E).
    Киральная симметрия при m = 0 точная (R и L не смешиваются) — поэтому голдстоун обязан выйти точно."""
    from scipy.special import k0, k1
    from scipy.integrate import quad
    n = len(xs); w = cells(xs); r = xs[:, None] - xs[None, :]; sw = np.sqrt(w[:, None] * w[None, :]); off = ~np.eye(n, dtype=bool)
    P1 = np.zeros((n, n), complex); Pm = np.zeros((n, n))
    if m > 0:
        P1[off] = (1j * m / math.pi) * k1(m * np.abs(r[off])) * np.sign(r[off]) * sw[off]; Pm[off] = (m / math.pi) * k0(m * np.abs(r[off])) * sw[off]
        for j in range(n): Pm[j, j] = 2 * quad(lambda u: (m / math.pi) * k0(m * u), 0, w[j] / 2)[0]
    else: P1[off] = 1j / (math.pi * r[off]) * sw[off]
    d = np.diff(xs); S = np.zeros((n, n))
    for j in range(n - 1): c = 1 / d[j]; S[j, j] += c; S[j + 1, j + 1] += c; S[j, j + 1] -= c; S[j + 1, j] -= c
    Lap = S / sw; ev, U = np.linalg.eigh(Lap + m * m * np.eye(n)); E = (U * np.sqrt(np.maximum(ev, 0))) @ U.T
    Pi0 = np.block([[P1, Pm], [Pm, -P1]]); EE = np.block([[E, np.zeros((n, n))], [np.zeros((n, n)), E]])
    if os.environ.get('PSIGN', '1') == '1': Pi0, _ = sign_h(Pi0)          # выборка ядра на точках — не инволюция (символ (1 − |k|a/π)·sign k); знак выборки — инволюция
    if os.environ.get('COMM', '1') == '1':
        # на неравномерной цепочке знак моря Π₀ и энергия E не коммутируют (на равномерной — коммутируют, общие плоские волны); ½{Π₀, E} тогда
        # смешивает низкие состояния с высокими (ошибка растёт с измельчением). Берём часть E, коммутирующую с Π₀: E' = ½(E + Π₀EΠ₀), h₀ = Π₀E'.
        Ec = 0.5 * (EE + Pi0 @ EE @ Pi0); h = Pi0 @ Ec; return 0.5 * (h + h.conj().T)
    return 0.5 * (Pi0 @ EE + EE @ Pi0)

def layer(rho, L, scale):
    from goldlab.world import regions as Wd
    w = Wd.gold11(rho, L); t, x = w.X[:, 0], w.X[:, 1]; lv = np.unique(np.round(t, 9)); j = np.argmin(np.abs(lv))
    return np.sort(x[np.abs(t - lv[j]) < 1e-9]) * scale

def condensate2(Pi, xs, mid=None):
    n = len(xs); w = cells(xs); mid = slice(n // 4, 3 * n // 4) if mid is None else mid
    loc = -0.5 * np.real(np.diag(Pi[:n, n:]) + np.diag(Pi[n:, :n]))          # ⟨ψ̄ψ⟩ на ячейку: ψ̄ψ = ψ†σ_xψ (киральный базис), ⟨…⟩ = −½tr(σ_x Π)
    return loc[mid].sum() / w[mid].sum()

def tdhf2(H0, D, sig, Pi, xs, T=40.0, dt=0.02, eps=1e-4, kick='ps', P=0.0):
    """Псевдоскалярный толчок и чтение ⟨ψ̄iγ5ψ⟩(t): частоты = массы мезонов (низшая сильная — основной мезон)."""
    n = len(xs); mid = np.zeros(n); mid[n // 4:3 * n // 4] = 1
    if P != 0.0:                                           # мезон с импульсом: профиль толчка — гаусс на cos(Px) (стоячая волна ±P)
        xc_ = 0.5 * (xs[0] + xs[-1]); wd = 0.25 * (xs[-1] - xs[0]); mid = np.exp(-((xs - xc_) / wd) ** 2) * np.cos(P * (xs - xc_))
    z = np.zeros((n, n))
    Gk = (np.block([[z, -1j * np.diag(mid)], [1j * np.diag(mid), z]]) if kick == 'ps'          # псевдоскаляр ψ†σ_yψ
          else np.block([[z, np.diag(mid)], [np.diag(mid), z]]))                                  # скаляр ψ̄ψ = ψ†σ_xψ
    ee, VV = np.linalg.eigh(Gk); U = (VV * np.exp(1j * eps * ee)) @ VV.conj().T; P = U @ Pi @ U.conj().T
    Hf = lambda P_: H0 + SG * 0.5 * sig * D * P_
    def step(P_, h, tau):
        e_, V_ = np.linalg.eigh(h); Uu = (V_ * np.exp(-1j * tau * e_)) @ V_.conj().T; return Uu @ P_ @ Uu.conj().T
    ts, sg = [], []
    for s in range(int(T / dt)):
        ts.append(s * dt); sg.append(np.real(np.trace(Gk @ P))); Pm = step(P, Hf(P), dt / 2); P = step(P, Hf(Pm), dt)
    ts = np.array(ts); sg = np.array(sg); sg = sg - np.polyval(np.polyfit(ts, sg, 1), ts); om = np.linspace(OMIN, 8, 8000)   # медленный дрейф (недосошедшаяся щель) — вычесть
    S = np.abs(np.exp(-1j * np.outer(om, ts)) @ (sg * np.hanning(len(ts)))); S /= S.max()
    pk = [(om[i], S[i]) for i in range(1, len(om) - 1) if S[i] > S[i - 1] and S[i] > S[i + 1] and S[i] > 0.1]
    return sorted(pk)[:4]

def run_order(xs, mg, sig=math.pi, rpa_ok=True, td=False, T=40.0, coord=None, kick='ps', P=0.0):
    """coord: 'ruler' — кварк по настоящим x точек среза; 'count' — по счёту событий вдоль среза (x_j = j·ā, ā — среднее расстояние; это координата
    из порядка, как время = счёт), взаимодействие — по настоящим x (VX=count — тоже по счёту)."""
    coord = coord or os.environ.get('COORD', 'count'); hv = os.environ.get('H0V', 'slac'); hf = {'2': h0_order2, '1': h0_order, 'slac': h0_count, 'four': h0_fourier}[hv]
    xc = xs[0] + np.arange(len(xs)) * (xs[-1] - xs[0]) / (len(xs) - 1); xk = xc if coord == 'count' else xs; xv = xc if os.environ.get('VX', 'ruler') == 'count' else xs
    m = math.sqrt(2) * mg; n = len(xs); H0 = hf(xk, m); D = vlin_dof(np.r_[xv, xv], xv)
    Pi0, _ = sign_h(hf(xk, m + 0.6)); Pi, H, e, res, k = gap_h(H0, D, sig, Pi0)
    Pf, _ = sign_h(H0); out = {'res': res, 'cond': condensate2(Pi, xk), 'condf': condensate2(Pf, xk)}
    if rpa_ok: out['rpa'] = rpa_h(H0, D, sig, Pi, k=4)[0] / math.sqrt(2)
    if td: out['td'] = [(w_ / math.sqrt(2), h_) for w_, h_ in tdhf2(H0, D, sig, Pi, xk, T=T, kick=kick, P=P)]
    return out


def h0_order2(xs, m):
    """Вариант Б: масса — локальная (mσ_x), «импульс» D = ½{H, √(−Δ)}: H — знак выборки ядра 1/(πr) (вакуум порядка безмассового кварка, Гильберт),
    √(−Δ) — лапласиан цепочки. h₀ = [[D, m], [m, −D]], h₀² = diag(D² + m²): масса не проходит через выборку логарифмического ядра K0.
    Киральная симметрия при m = 0 точная, двойников нет (знак k — у Гильберта, модуль — у лапласиана)."""
    n = len(xs); w = cells(xs); r = xs[:, None] - xs[None, :]; sw = np.sqrt(w[:, None] * w[None, :]); off = ~np.eye(n, dtype=bool)
    Hk = np.zeros((n, n), complex); Hk[off] = 1j / (math.pi * r[off]) * sw[off]; Hs, _ = sign_h(Hk)
    d = np.diff(xs); S = np.zeros((n, n))
    for j in range(n - 1): c = 1 / d[j]; S[j, j] += c; S[j + 1, j + 1] += c; S[j, j + 1] -= c; S[j + 1, j] -= c
    ev, U = np.linalg.eigh(S / sw); A = (U * np.sqrt(np.maximum(ev, 0))) @ U.T; Dm = 0.5 * (Hs @ A + A @ Hs)
    return np.block([[Dm, m * np.eye(n)], [m * np.eye(n), -Dm]])


def h0_count(xs, m):
    """Вариант В (канон): кварк меряет расстояние СЧЁТОМ событий вдоль среза: x_j = j·ā. На такой «счётной» цепочке точная производная —
    синк-производная (у плоских волн D(k) = k во всей зоне: ни двойников, ни подмешивания зерна; киральность при m = 0 точная); масса — локальная mσ_x."""
    n = len(xs); a = (xs[-1] - xs[0]) / (n - 1); Dm = slac(n, a)
    return np.block([[-1j * Dm, m * np.eye(n)], [m * np.eye(n), 1j * Dm]])


def h0_fourier(xs, m, M=8192):
    """Вариант Г (канон с 20 окт., §65): ни синка, ни лапласиана руками. На счётной цепочке (шаг ā) берутся:
    • направление моря n̂(k) — Фурье-образ (по счёту) ЯДРА ВАКУУМА ПОРЯДКА на этой цепочке: p/E → (i m/π)K1·sign r, m/E → (m/π)K0 (выборка как есть, нормировка);
    • модуль энергии — массовая поверхность E(k) = √(k² + m²) (вакуум порядка — функция интервала; на кристалле проверено прибором дисперсии, §59).
    h₀(k) = n̂(k)·E(k) → обратно в координаты (кольцо длины M·ā, ядро обрезается до среза). При m = 0 направление — точно sign k (киральность точная);
    у края зоны выборка K0 даёт «массу зерна» (как Уилсон), на физических импульсах направление совпадает с (k, m)/E до 1–3°."""
    from scipy.special import k0, k1
    from scipy.integrate import quad
    n = len(xs); a = (xs[-1] - xs[0]) / (n - 1); j = np.fft.fftfreq(M, 1.0 / M).astype(int); r = j * a; nz = j != 0; rr = np.where(nz, r, 1.0)
    if m > 0:
        K1 = np.where(nz, (1j * m / math.pi) * k1(m * np.abs(rr)) * np.sign(rr), 0); d0 = 2 * quad(lambda u: (m / math.pi) * k0(m * u), 0, a / 2)[0] / a
        K0 = np.where(nz, (m / math.pi) * k0(m * np.abs(rr)), d0)
    else: K1 = np.where(nz, 1j / (math.pi * rr), 0); K0 = np.zeros(M)
    P1 = np.real(np.fft.fft(K1) * a); Pm = np.real(np.fft.fft(K0) * a)            # Фурье по счёту: k_q = 2πq/(Mā)
    k = 2 * math.pi * np.fft.fftfreq(M, a); nrm = np.sqrt(P1 ** 2 + Pm ** 2); nrm[nrm == 0] = 1; E = np.sqrt(k * k + m * m)
    hp = np.fft.ifft(P1 / nrm * E) / a; hm = np.fft.ifft(Pm / nrm * E) / a           # ядра «импульс» и «масса» в координатах счёта
    idx = np.arange(n); dj = (idx[:, None] - idx[None, :]) % M
    Hp = hp[dj] * a; Hm = hm[dj] * a                                                  # матрицы (базис — события с весом ā)
    Hp = 0.5 * (Hp + Hp.conj().T); Hm = 0.5 * (Hm + Hm.conj().T)
    return np.block([[Hp, Hm], [Hm, -Hp]])


if __name__ == '__main__':
    os.environ.setdefault('H0V', 'slac'); os.environ.setdefault('VX', 'ruler'); T0 = time.time()
    xs = layer(4.0, float(os.environ.get('LL', '22')), float(os.environ.get('SC', '0.29'))); d = np.diff(xs)
    print('срез кристалла ρ = 4: %d событий, длина %.2f, расстояния %s (среднее %.3f); единицы γ = 1, g = √2' % (len(xs), xs[-1] - xs[0], np.unique(np.round(d, 4)).tolist(), d.mean()), flush=True)
    o = run_order(xs, 0.0, rpa_ok=False, coord='count'); print('m = 0, кварк по счёту: конденсат/N = %+.4f (Житницкий −1/√6 = −0.4082), невязка щели %.0e   %.0f с' % (o['cond'], o['res'], time.time() - T0), flush=True)
    for mg in [float(v) for v in os.environ.get('MS', '0.5').split(',')]:
        o = run_order(xs, mg, rpa_ok=False, td=True, T=float(os.environ.get('TT', '80')), coord='count')
        print('m/g = %.2f, кварк по счёту: мезон (низшая частота отклика)/g = %.4f; конденсат − свободный = %+.4f   %.0f с' % (mg, o['td'][0][0], o['cond'] - o['condf'], time.time() - T0), flush=True)
    if os.environ.get('RULER', '1') == '1':
        os.environ['H0V'] = '2'; o = run_order(xs, 0.5, rpa_ok=False, td=True, T=float(os.environ.get('TT', '80')), coord='ruler'); os.environ['H0V'] = 'slac'
        print('m/g = 0.50, кварк ПО ЛИНЕЙКЕ (знак ядра на настоящих x): мезон/g = %.4f   %.0f с' % (o['td'][0][0], time.time() - T0), flush=True)
    if os.environ.get('GOLD', '1') == '1':
        x2 = layer(4.0, 14, 0.46); o = run_order(x2, 0.0, rpa_ok=True, coord='count')
        print('m = 0, RPA на срезе %d событий: низшие ω/g = %s (голдстоун — первая)   %.0f с' % (len(x2), ' '.join('%.4f' % v for v in o['rpa']), time.time() - T0), flush=True)


def rpa_fluct(H0, D, sig, Pi, xs, wmin=1e-3):
    """Поправка 1/N к конденсату от колебаний моря (мезоны как бозоны, RPA): ⟨a†_p a_p'⟩ = Σ_ν Σ_h Y*_{ph}Y_{p'h}, ⟨a†_h a_h'⟩ − δ = −Σ_ν Σ_p Y*_{ph'}Y_{ph};
    нормировка X†X − Y†Y = 1; нулевая (голдстоун) мода исключается (в конечном объёме это вращение конденсата целиком). Возвращает δ⟨ψ̄ψ⟩ на цвет × N
    (т.е. поправка = возвращённое / N) и список частот."""
    n = len(xs); H = H0 + SG * 0.5 * sig * D * Pi; e, V = np.linalg.eigh(H); P = np.nonzero(e > 0)[0]; Hh = np.nonzero(e < 0)[0]; c = SG * 0.5 * sig
    Vp, Vh = V[:, P], V[:, Hh]; npp, nh = len(P), len(Hh)
    Tpp = np.einsum('xa,xb->abx', Vp.conj(), Vp); Thh = np.einsum('xa,xb->abx', Vh.conj(), Vh); Tph = np.einsum('xa,xb->abx', Vp.conj(), Vh)
    W1 = np.einsum('acx,xy,dby->abcd', Tpp, D, Thh, optimize=True); W2 = np.einsum('acx,xy,dby->abcd', Tph, D, Tph, optimize=True)
    Nph = npp * nh; A = np.diag((e[P][:, None] - e[Hh][None, :]).ravel()) - 2 * c * W1.reshape(Nph, Nph); B = -2 * c * W2.transpose(0, 1, 3, 2).reshape(Nph, Nph)
    M = np.block([[A, B], [-B.conj(), -A.conj()]]); w, Z = np.linalg.eig(M)
    rho_pp = np.zeros((npp, npp), complex); rho_hh = np.zeros((nh, nh), complex); used = []
    for i in np.argsort(w.real):
        if w[i].real <= wmin or abs(w[i].imag) > 1e-6: continue
        X = Z[:Nph, i].reshape(npp, nh); Y = Z[Nph:, i].reshape(npp, nh); nr = (np.abs(X) ** 2).sum() - (np.abs(Y) ** 2).sum()
        if nr <= 1e-12: continue
        X, Y = X / math.sqrt(nr), Y / math.sqrt(nr); used.append(w[i].real)
        rho_pp += Y.conj() @ Y.T; rho_hh -= (Y.T @ Y.conj()).T
    drho = Vp @ rho_pp @ Vp.conj().T + Vh @ rho_hh @ Vh.conj().T
    mid = slice(n // 4, 3 * n // 4); w_ = cells(xs)
    loc = np.real(np.diag(drho[:n, n:]) + np.diag(drho[n:, :n]))           # δ⟨ψ†σ_xψ⟩ на ячейку
    return loc[mid].sum() / w_[mid].sum(), np.array(used)

def rpa_dispersion(H0, D, sig, Pi, xs, nmodes=12):
    """Закон дисперсии мезонов из RPA: для каждой низшей моды ν — переходная плотность псевдоскаляра ρ_ν(x) = Σ X_ph (ψ_p†σ_yψ_h)(x) + Y_ph (ψ_h†σ_yψ_p)(x);
    её импульс k_ν — по максимуму спектра (окно середины среза). Возвращает (ω, k) — проверка E² − k² = M² без толчков и чтения во времени."""
    n = len(xs); H = H0 + SG * 0.5 * sig * D * Pi; e, V = np.linalg.eigh(H); P = np.nonzero(e > 0)[0]; Hh = np.nonzero(e < 0)[0]; c = SG * 0.5 * sig
    Vp, Vh = V[:, P], V[:, Hh]; npp, nh = len(P), len(Hh)
    Tpp = np.einsum('xa,xb->abx', Vp.conj(), Vp); Thh = np.einsum('xa,xb->abx', Vh.conj(), Vh); Tph = np.einsum('xa,xb->abx', Vp.conj(), Vh)
    W1 = np.einsum('acx,xy,dby->abcd', Tpp, D, Thh, optimize=True); W2 = np.einsum('acx,xy,dby->abcd', Tph, D, Tph, optimize=True)
    Nph = npp * nh; A = np.diag((e[P][:, None] - e[Hh][None, :]).ravel()) - 2 * c * W1.reshape(Nph, Nph); B = -2 * c * W2.transpose(0, 1, 3, 2).reshape(Nph, Nph)
    M = np.block([[A, B], [-B.conj(), -A.conj()]]); w, Z = np.linalg.eig(M)
    sy = lambda u, v: -1j * u[:n].conj() * v[n:] + 1j * u[n:].conj() * v[:n]           # ψ_u†σ_yψ_v поточечно
    win = np.hanning(n); ks = np.linspace(0, math.pi / (xs[1] - xs[0]), 400); out = []
    for i in np.argsort(w.real):
        if w[i].real <= 0.05 or abs(w[i].imag) > 1e-6: continue
        X = Z[:Nph, i].reshape(npp, nh); Y = Z[Nph:, i].reshape(npp, nh)
        rho = np.zeros(n, complex)
        for a_ in range(npp):
            for b_ in range(nh):
                if abs(X[a_, b_]) > 1e-4 or abs(Y[a_, b_]) > 1e-4: rho += X[a_, b_] * sy(Vp[:, a_], Vh[:, b_]) + Y[a_, b_] * sy(Vh[:, b_], Vp[:, a_])
        S = np.abs(np.exp(-1j * np.outer(ks, xs)) @ (rho * win)); out.append((w[i].real, ks[np.argmax(S)]))
        if len(out) >= nmodes: break
    return out
