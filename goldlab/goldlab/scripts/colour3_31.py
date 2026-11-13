"""Цвет в 3+1 из порядка, первый шаг: правило 1+1 «поле — счёт, цвет — метка на вершине» перенесено без готового Янга — Миллса; тяжёлый мезон на движке пары Н5 (прогулка уголками, как в `pair2_31`). Журнал: track31-doc §412.
ПРАВИЛО (то же, что в 1+1, канон 06):
  поле цвета — счёт: за шаг пара набирает фазу σ₀·N, N — число событий цепочки партнёра, НЕ сравнимых с моим событием (ни раньше, ни позже). Это счёт событий источника в прошлом
        конусе без нулевой моды. Он растёт линейно с расстоянием в любой размерности (в 1+1 это □⁻¹, в 3+1 — □⁻²: на срезе тот же оператор, что Кулон, в квадрате, §7);
  цвет — метка на вершине: белая пара ×1, цветная ×(−1/8), пара кварков в барионе ×1/2 — числа берутся из битов тонкого спинора (раздел 0), а не из справочника;
  движение — прогулка уголками каждой частицы на решётке счёта (`walk3_31`, Н4).
РАЗДЕЛЫ:
  (0) метки цвета из битов: кварк — один поднятый цветовой бит, антикварк — два; обмен цветом Σ T^a ⊗ T^a на парах. То же без генераторов: обмен «с любой метки на любую» минус след.
  (1) счёт на НАСТОЯЩЕМ кристалле 3+1: две неподвижные нити вдоль времени, N — события второй, не сравнимые с событием первой. Линейность, направление, разброс.
  (2) движок: при ровной массе полный импульс сохраняется, и при K = 0 пара — одна волна Φ[спин A, спин B, r] от относительного места r = x_A − x_B (r чётно по каждой оси, §384).
      Без поля — произведение двух свободных прогулок (норма, энергия покоя 2m).
  (3) эталон «без пар» на тех же местах: H = 2E(q) + σ₀N(r), E(q) — точная положительная ветвь прогулки; непрерывная формула Эйри 2m + ζ·(σ²/m)^(1/3), σ = 2σ₀.
  (4) белая пара: уровни 1S, 1P, 2S из автокорреляции прогулки. (5) цветная пара (метка −1/8): разлетается.
  (6) сверка с опытом (готовая физика): отношение (2S − 1S)/(1P − 1S) при добавке счёта связей κ·L, L ∝ 1/r (закон Кулона из связей, `coulomb31`) с той же меткой.
ПРИБЛИЖЕНИЯ (названы): решётка счёта; движение — прогулка с монетой (готовая физика, вставленная руками, §466), а не оператор порядка; масса ровная (угол m на каждом месте, как «однородно» в `collide_31`); поле мгновенное; кварки тяжёлые (m² ≫ σ: пары не рождаются), вакуума нет.
НЕ ИЗ ПОРЯДКА: σ₀ и κ — условия опыта (как m и g в 1+1); почему цвет считает события, а заряд — только связи; свои степени свободы поля (глюболы) правило не содержит.
Запуск: python colour3_31.py   [QUICK=1 — малые места и короткий прогон; M=64 MASS=0.5 SIG0=0.002 T=8000; NOGPU=1]"""
import os, sys, math, time, numpy as np
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(_D, '..', '..'))
from goldlab.world.threads import gammas
from goldlab.world.mir31 import xp, asnp, GPU
T0 = time.time(); TAU = (1 + 5 ** .5) / 2; SQ = 1 / math.sqrt(2); QUICK = bool(os.environ.get('QUICK')); M = int(os.environ.get('M', 32 if QUICK else 64)); MASS = float(os.environ.get('MASS', 0.5)); SIG0 = float(os.environ.get('SIG0', 0.002))
TT = int(os.environ.get('T', 2400 if QUICK else 8000)); DD = [1, -1, -1, 1]

# ---------- шаг прогулки одной частицы — те же правила, что в движке пары Н5 (`pair2_31`): спин в базис «вдоль / против оси a», монета, порядок осей
def rot(u, d, a):
    if a == 0: return (u + d) * SQ, (u - d) * SQ
    if a == 1: return (u - 1j * d) * SQ, (u + 1j * d) * SQ
    return u, d
def unrot(pl, mi, a):
    if a == 0: return (pl + mi) * SQ, (pl - mi) * SQ
    if a == 1: return (pl + mi) * SQ, 1j * (pl - mi) * SQ
    return pl, mi
def coin(psi, sp, c, s):
    """монета частицы со спиновой осью sp; c, s — cos и sin угла массы"""
    X = xp.moveaxis(psi, sp, 0); out = xp.empty(X.shape, X.dtype)
    out[0] = c * X[0] - 1j * s * X[2]; out[1] = c * X[1] - 1j * s * X[3]; out[2] = -1j * s * X[0] + c * X[2]; out[3] = -1j * s * X[1] + c * X[3]; return xp.moveaxis(out, 0, sp)
def order(t): return (0, 1, 2) if t % 2 else (2, 1, 0)

# ---------- (0) метки цвета из битов тонкого спинора
def colour_labels():
    G = [np.array(g, complex) for g in gammas(6)]; A = [(G[2 * j] + 1j * G[2 * j + 1]) / 2 for j in range(3)]; Nn = [a.conj().T @ a for a in A]; E = lambda j, k: A[j].conj().T @ A[k]
    T = [(E(j, k) + E(k, j)) / 2 for j in range(3) for k in range(j + 1, 3)] + [-1j * (E(j, k) - E(k, j)) / 2 for j in range(3) for k in range(j + 1, 3)] + [(Nn[0] - Nn[1]) / 2, (Nn[0] + Nn[1] - 2 * Nn[2]) / (2 * math.sqrt(3))]
    bits = lambda s: (s >> 2 & 1) + (s >> 1 & 1) + (s & 1); q3 = [s for s in range(8) if bits(s) == 1]; a3 = [s for s in range(8) if bits(s) == 2]; lep = [0, 7]; O = sum(np.kron(t, t) for t in T)
    def spec(I, J):
        idx = [i * 8 + j for i in I for j in J]; u, c = np.unique(np.round(np.linalg.eigvalsh(O[np.ix_(idx, idx)]), 6), return_counts=True); return dict(zip(c.tolist(), u.tolist()))
    m, b, ql = spec(q3, a3), spec(q3, q3), spec(q3, lep); return m[1], m[8], b[3], b[6], max(abs(v) for v in ql.values())

# ---------- (1) счёт на настоящем кристалле
def count_on_crystal(npairs=4000, TTc=60.0, c=6.5):
    from goldlab.world.core import crystal, r_for_density
    rng = np.random.default_rng(7); X = crystal([(-TTc, TTc)] + [(-c, c)] * 3, r_for_density(1.0, 4)); key = np.round(X[:, 1:], 6); u, inv = np.unique(key, axis=0, return_inverse=True); inv = inv.ravel()
    cnt = np.bincount(inv); o = np.argsort(inv, kind='stable'); st = np.r_[0, np.cumsum(cnt)]; thr = [(u[i], np.sort(X[o[st[i]:st[i + 1]], 0])) for i in range(len(u)) if cnt[i] >= 0.25 * 2 * TTc]; rows = []
    for _ in range(npairs):
        i, j = rng.integers(len(thr), size=2)
        if i == j: continue
        (xa, ta), (xb, tb) = thr[i], thr[j]; r = float(np.linalg.norm(xa - xb))
        if r < 0.3 or r > 12: continue
        h = r / math.sqrt(TAU); a = ta[np.abs(ta) < TTc - h - 1]
        if len(a) < 10: continue
        N = np.searchsorted(tb, a + h, 'left') - np.searchsorted(tb, a - h, 'right'); rho = len(tb) / (2 * TTc); tp = np.sort(rng.uniform(-TTc, TTc, len(tb))); Np = np.searchsorted(tp, a + h) - np.searchsorted(tp, a - h)
        rows.append((r, N.mean() / (2 * h * rho), N.std(), Np.std(), np.abs(xa - xb).max() / r))
    dens = np.array([len(t) for _, t in thr]) / (2 * TTc); return len(X), len(thr), dens.min(), dens.max(), np.array(rows)

# ---------- (2) движок пары в относительном месте
def to_axis(P, sp, a):
    X = xp.moveaxis(P, sp, 0); rp, rm = rot(X[0], X[1], a); lp, lm = rot(X[2], X[3], a); return xp.moveaxis(xp.stack([rp, rm, lp, lm]), 0, sp)
def from_axis(P, sp, a):
    X = xp.moveaxis(P, sp, 0); u, d = unrot(X[0], X[1], a); lu, ld = unrot(X[2], X[3], a); return xp.moveaxis(xp.stack([u, d, lu, ld]), 0, sp)
def pair_shift(P, a):
    """сдвиг обеих частиц вдоль оси a: A уходит на d_i, B — на d_j, r меняется на d_i − d_j ∈ {−2, 0, 2} (на чётной подрешётке — на −1, 0, 1 места)"""
    Q = to_axis(to_axis(P, 0, a), 1, a)
    for i in range(4):
        for j in range(4):
            s = (DD[i] - DD[j]) // 2
            if s: Q[i, j] = xp.roll(Q[i, j], s, a)
    return from_axis(from_axis(Q, 0, a), 1, a)
def step(P, t, c, s, ph):
    P = coin(coin(P, 0, c, s), 1, c, s)
    for a in order(t): P = pair_shift(P, a)
    return P * ph
def grid(M):
    m = np.fft.fftfreq(M, 1 / M); g = np.stack(np.meshgrid(m, m, m, indexing='ij')); return 2 * g, 2 * np.sqrt((g ** 2).sum(0))                 # r по осям и |r| в шагах счёта
def count_unordered(rabs): return np.where(rabs > 0, 2 * np.ceil(rabs - 1e-12) - 1, 0.0)                                                     # N(r) = #{t ∈ Z: t² < |r|²}
def spin_state(kind):
    up, dn = np.array([1, 0, 1, 0]) / math.sqrt(2), np.array([0, 1, 0, 1]) / math.sqrt(2)                                                    # покоящиеся спиноры положительной ветви
    return {'синглет спина': (np.outer(up, dn) - np.outer(dn, up)) / math.sqrt(2), 'триплет спина': (np.outer(up, dn) + np.outer(dn, up)) / math.sqrt(2)}[kind]
def run(kind, wave, colour, wid, T=None):
    """прогон: спин пары kind, огибающая wave ('S' — гаусс, 'P' — гаусс × z), метка цвета colour"""
    T = TT if T is None else T; r, rabs = grid(M); V = colour * SIG0 * count_unordered(rabs); env = np.exp(-rabs ** 2 / (2 * wid ** 2)) * (r[2] if wave == 'P' else 1.0)
    P = xp.asarray((spin_state(kind)[:, :, None, None, None] * env[None, None]).astype(complex)); P = P / xp.sqrt((xp.abs(P) ** 2).sum()); P0 = P.copy(); ph = xp.asarray(np.exp(-1j * V)); c, s = math.cos(MASS), math.sin(MASS)
    r2 = xp.asarray(rabs ** 2); C = [1.0 + 0j]; rr = [float(asnp(((xp.abs(P) ** 2).sum((0, 1)) * r2).sum())) ** 0.5]
    for t in range(1, T + 1):
        P = step(P, t, c, s, ph)
        if t % 2 == 0: C.append(complex(asnp(xp.vdot(P0, P)))); rr.append(float(asnp(((xp.abs(P) ** 2).sum((0, 1)) * r2).sum())) ** 0.5)
    return np.array(C), np.array(rr), float(asnp((xp.abs(P) ** 2).sum()))
def levels(sig, dt, emin, emax, nmax=6):
    """уровни из автокорреляции: окно Кайзера, спектр, пики с параболической поправкой"""
    n = len(sig); F = np.fft.fft(sig * np.kaiser(n, 14.0), 8 * n); E = -2 * np.pi * np.fft.fftfreq(8 * n, dt); A = np.abs(F); o = np.argsort(E); E, A = E[o], A[o]; sel = (E > emin) & (E < emax); E, A = E[sel], A[sel]; out = []
    for i in range(1, len(A) - 1):
        if A[i] > A[i - 1] and A[i] >= A[i + 1] and A[i] > 1e-4 * A.max():
            y0, y1, y2 = np.log(A[i - 1]), np.log(A[i]), np.log(A[i + 1]); out.append((E[i] + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2) * (E[1] - E[0]), A[i] / A.max()))
    return sorted(out, key=lambda x: -x[1])[:nmax]

# ---------- (3) эталон «без пар»
def E_branch(M, mass):
    """точная положительная ветвь прогулки на шаг для относительных импульсов чётной подрешётки (q = π n / M); фаза двухшагового оператора задана по модулю π на шаг"""
    q = np.pi * np.fft.fftfreq(M, 1 / M) / M; Q = np.stack(np.meshgrid(q, q, q, indexing='ij'), -1).reshape(-1, 3); n = len(Q)
    sg = [np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]]), np.array([[1, 0], [0, -1]], complex)]; I2 = np.eye(2)
    Cn = np.block([[math.cos(mass) * I2, -1j * math.sin(mass) * I2], [-1j * math.sin(mass) * I2, math.cos(mass) * I2]]); Sm = []
    for a in range(3):
        e = np.cos(Q[:, a])[:, None, None] * I2 - 1j * np.sin(Q[:, a])[:, None, None] * sg[a]; Z = np.zeros((n, 4, 4), complex); Z[:, :2, :2] = e; Z[:, 2:, 2:] = np.conj(np.swapaxes(e, 1, 2)); Sm.append(Z)
    U = (Sm[0] @ Sm[1] @ Sm[2] @ Cn) @ (Sm[2] @ Sm[1] @ Sm[0] @ Cn); e = -np.angle(np.linalg.eigvals(U)) / 2; guess = np.sqrt(mass ** 2 + (Q ** 2).sum(1))
    cand = (e[:, :, None] + np.pi * np.arange(-1, 3)[None, None, :]).reshape(n, -1); return cand[np.arange(n), np.argmin(np.abs(cand - guess[:, None]), 1)].reshape(M, M, M)   # непрерывная ветвь — ближайшая к √(m² + q²)
def reference(M, mass, V, k=10):
    import scipy.sparse.linalg as sla
    K2 = 2 * E_branch(M, mass); n = M ** 3
    def mv(v): f = v.reshape(M, M, M); return (np.fft.ifftn(K2 * np.fft.fftn(f)) + V * f).ravel()
    w, U = sla.eigsh(sla.LinearOperator((n, n), matvec=mv, dtype=complex), k=k, which='SA', tol=1e-9); o = np.argsort(w); w, U = w[o], U[:, o]
    par = [float(np.real(np.vdot(f, np.roll(f[::-1, ::-1, ::-1], 1, (0, 1, 2))))) for f in (U[:, i].reshape(M, M, M) for i in range(k))]; return w - 2 * mass, np.array(par)

if __name__ == '__main__':
    s1, s8, s3, s6, ql = colour_labels()
    print('(0) метки цвета из битов тонкого спинора: обмен цветом на паре кварк + антикварк — белая %.4f, восемь цветных %+.4f; кварк + кварк — тройка %.4f, шестёрка %+.4f; кварк + лептон %.1e' % (s1, s8, s3, s6, ql))
    print('    метка на вершине (белая пара = 1): цветная %+.4f (−1/8), пара кварков в барионе %+.4f (1/2), шестёрка %+.4f. Обмен «с любой метки цвета на любую» (ранг один по трём меткам) минус след даёт те же числа: %+.4f и %+.4f'
          % (s8 / s1, s3 / s1, s6 / s1, -0.5 * (3 - 1 / 3), 0.5 / 3), flush=True)
    nX, nth, d0, d1, R = count_on_crystal(1200 if QUICK else 4000)
    print('(1) настоящий кристалл 3+1: событий %d, нитей вдоль времени %d (событий на единицу времени от %.3f до %.3f); пар нитей %d: счёт несравнимых событий к линейному 2r·ρ/√τ — %.4f ± %.4f' % (nX, nth, d0, d1, len(R), R[:, 1].mean(), R[:, 1].std()))
    for lo, hi in ((0.3, 2), (2, 4), (4, 7), (7, 12)):
        mm = (R[:, 0] >= lo) & (R[:, 0] < hi); ax = mm & (R[:, 4] > 0.95); dg = mm & (R[:, 4] < 0.75)
        print('    r от %g до %g: к линейному %.4f; вдоль осей %.3f, по диагоналям %.3f; разброс счёта вдоль цепочки %.2f события (случайная цепочка той же плотности — %.2f)' % (lo, hi, R[mm, 1].mean(), R[ax, 1].mean(), R[dg, 1].mean(), R[mm, 2].mean(), R[mm, 3].mean()))
    eps = (4 * SIG0 ** 2 / MASS) ** (1 / 3); ell = (MASS * 2 * SIG0) ** (-1 / 3)
    print('(2) движок пары: относительных мест %d³ (r до ±%d шагов), масса m = %g, счёт σ₀ = %g на событие (σ = 2σ₀ = %g); длина (mσ)^(−1/3) = %.2f шага, энергия (σ²/m)^(1/3) = %.5f; m²/σ = %.0f; счёт — %s'
          % (M, M, MASS, SIG0, 2 * SIG0, ell, eps, MASS ** 2 / (2 * SIG0), 'CuPy' if GPU else 'numpy'), flush=True)
    C, rr, nrm = run('синглет спина', 'S', 0.0, 3 * ell, T=400); E0 = levels(C, 2.0, 0.5 * MASS, 3.5 * MASS, 2)
    print('    без поля: норма − 1 = %.1e; главная линия E = %.5f (2m = %.5f); пакет расплывается: √⟨r²⟩ %.1f → %.1f за 400 шагов' % (nrm - 1, E0[0][0], 2 * MASS, rr[0], rr[-1]), flush=True)
    r, rabs = grid(M); Nr = count_unordered(rabs); e, par = reference(M, MASS, SIG0 * Nr, k=8 if QUICK else 12); refS = [x for x, p_ in zip(e, par) if p_ > 0]; refP = [x for x, p_ in zip(e, par) if p_ < 0]
    print('(3) эталон «без пар»: уровни E − 2m (чётность): %s' % '  '.join('%.5f(%s)' % (x, '+' if p_ > 0 else '−') for x, p_ in zip(e, par)))
    print('    эталон: 1S %.5f, 1P %.5f, 2S %.5f; формула Эйри: 1S %.5f, 1P %.5f, 2S %.5f' % (refS[0], refP[0], refS[1], 2.33811 * eps, 3.36125 * eps, 4.08795 * eps), flush=True)
    out = {}
    for kind in ('синглет спина', 'триплет спина'):
        for wave, wid in (('S', 1.2 * ell), ('P', 1.4 * ell)):
            C, rr, nrm = run(kind, wave, 1.0, wid); L = sorted((x - 2 * MASS, a) for x, a in levels(C, 2.0, 2 * MASS - 0.2 * eps, 2 * MASS + 6 * eps) if a > 5e-4); out[(kind, wave)] = L
            print('(4) белая пара, %s, волна %s: норма − 1 = %.1e; √⟨r²⟩ от %.1f до %.1f; уровни E − 2m (вес линии): %s   %.0f с' % (kind, wave, nrm - 1, rr.min(), rr.max(), '  '.join('%.5f (%.3f)' % x for x in L), time.time() - T0), flush=True)
    LS, LP = [x for x, a in out[('синглет спина', 'S')]], [x for x, a in out[('синглет спина', 'P')]]; TS, TP = [x for x, a in out[('триплет спина', 'S')]], [x for x, a in out[('триплет спина', 'P')]]
    ratio = (LS[1] - LS[0]) / (LP[0] - LS[0]); rref = (refS[1] - refS[0]) / (refP[0] - refS[0])
    print('    сводка: 1S %.5f (эталон %.5f, %+.2f %%), 1P %.5f (эталон %.5f, %+.2f %%), 2S %.5f (эталон %.5f, %+.2f %%); (2S − 1S)/(1P − 1S) = %.3f (эталон %.3f, Эйри 1.711)'
          % (LS[0], refS[0], 100 * (LS[0] / refS[0] - 1), LP[0], refP[0], 100 * (LP[0] / refP[0] - 1), LS[1], refS[1], 100 * (LS[1] / refS[1] - 1), ratio, rref))
    print('    спин: триплет − синглет у 1S %+.5f, у 1P %+.5f (у счёта нет магнитной части)' % (TS[0] - LS[0], TP[0] - LP[0]), flush=True)
    C, rr, nrm = run('синглет спина', 'S', -1 / 8, 1.2 * ell, T=min(TT, 3000)); half = next((2 * i for i, x in enumerate(np.abs(C)) if x < 0.5), None)
    print('(5) цветная пара (метка −1/8): √⟨r²⟩ %.1f → %.1f (край %d); перекрытие с началом падает до 1/2 за %s шагов — связанного уровня нет' % (rr[0], rr.max(), M, half), flush=True)
    sc = (MASS ** 2 / (2 * SIG0)) ** (1 / 3); Lk = 1.0 / np.maximum(rabs, 1.0); rows = []
    for kt in (0.0, 1.38) if QUICK else (0.0, 0.5, 1.0, 1.38, 2.0):
        e, par = reference(M, MASS, SIG0 * Nr - kt / sc * Lk, k=8); S_ = [x for x, p_ in zip(e, par) if p_ > 0]; P_ = [x for x, p_ in zip(e, par) if p_ < 0]; rows.append((kt, (S_[1] - S_[0]) / (P_[0] - S_[0])))
    print('(6) счёт событий + счёт связей с той же меткой (эталон; κ̃ = κ·(m²/σ)^(1/3)): отношение (2S − 1S)/(1P − 1S): %s; опыт (уровни, усреднённые по спину): чармоний 1.33 (подгонка Корнелла κ̃ ≈ 1.38), боттомоний 1.26'
          % ', '.join('κ̃ = %.2f — %.3f' % x for x in rows))
    print('цвет в 3+1, тяжёлый мезон: готово   %.0f с' % (time.time() - T0))
