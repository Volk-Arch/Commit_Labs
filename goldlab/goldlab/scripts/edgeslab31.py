"""Форма незнания кромки на больших высотах (журнал track31-doc §504; задание docs/ЗАДАНИЕ-РАСЧЁТ.md). Те же миры и тот же счёт, что в `edgespread31`
(`unit.molecules_edge` и `unit.molecules`: сиды 5000 + s и 9000 + s, сдвиг окна, буст до 0.6, поворот), но мир строится не во всём 4D-ящике, а только в слое под срезом,
который счёт и читает: ящик для T = 28 — 28 млн событий и 3 ГБ на мир, слой — 0.2 млн и 0.1 ГБ. События слоя те же (то же правило `world.core.numbers`, тот же порядок
сложения тени), будущее кандидата ищется среди соседей по дереву, а не перебором всех событий слоя. Поэтому доступны T = 40–110 и тысячи миров.
  1. Печать в формате `edgespread31`: по каждому T и L — среднее, разброс, разброс/среднее, асимметрия, эксцесс, доля нулей; γ; ошибки — бутстрэпом по мирам.
  2. Кто набирает разброс — таблица по корзинам быстроты буста η: среднее и разброс в корзине (в долях общего среднего), доля общей дисперсии.
  3. То же по корзинам η·T (на сколько срез наблюдателя уходит от слоёв времени кристалла на поперечнике кромки).
  CHECK=1 — сверка: счёт по мирам этим путём и прибором (`unit.molecules_edge`, `unit.molecules`) — должен совпасть мир в мир (до 20 миров на размер).
  ETA=<число> — у всех миров быстрота буста заданная (направление, поворот, сдвиг окна, сдвиг времени — те же): разброс при известной скорости наблюдателя.
  FRAME=<номер мира> — у всех миров оси наблюдателя одни (буст, поворот и сдвиг времени мира с этим номером), свой у каждого только сдвиг окна: незнание одной тени.
  DIR=x,y,z — направление буста в осях кристалла у всех миров (иначе своё у каждого); вместе с ETA — густота вдоль оси и у золотого буста η₀ = 1.0613.
  PHASE=1 — сдвиг времени u и временная часть сдвига окна разыграны равномерно по всем неэквивалентным положениям среза среди слоёв времени кристалла
            (в приборе: u — на (0, 1), сдвиг окна — в шаре 0.9·r; при бусте, близком к нулю, от этого зависят и среднее, и разброс).
  Итог — work/edgeslab31[_eta<η>][_frame<s>][_phase].npz: счёт по мирам (edge_<T>, rind_<L>) и параметры миров (par_edge, par_rind: η, сдвиг времени u, направление буста (3), сдвиг окна (4)).
Запуск:  TS=6,10,14,20,28,40,56,80 LS=8,12,16,24,32,48 NSEED=400 PROC=5 python edgeslab31.py"""
import os, sys, math, time, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from multiprocessing import Pool
from scipy.spatial import cKDTree
from goldlab.world.core import numbers, ST, SI, TAU, TAU_
from goldlab.instruments.unit import r4, unit, N_MOL

TS = [float(v) for v in os.environ.get('TS', '6,10,14').split(',') if v]; LS = [float(v) for v in os.environ.get('LS', '8,12').split(',') if v]
NSEED = int(os.environ.get('NSEED', '120')); PROC = int(os.environ.get('PROC', str(os.cpu_count() or 1))); CHUNK = 10; ETA_MAX = 0.6
ETA = os.environ.get('ETA'); ETA = None if ETA in (None, '') else float(ETA); CHECK = bool(os.environ.get('CHECK')); EBOX = math.exp(max(ETA_MAX, ETA or 0))
FRAME = os.environ.get('FRAME'); FRAME = None if FRAME in (None, '') else int(FRAME); PHASE = bool(os.environ.get('PHASE'))
DIR = os.environ.get('DIR'); DIR = None if DIR in (None, '') else np.array([float(v) for v in DIR.split(',')]) / np.linalg.norm([float(v) for v in DIR.split(',')])   # направление буста в осях кристалла (задание B, §516)
WORK = os.environ.get('GOLDLAB_WORK', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'work')); os.makedirs(WORK, exist_ok=True)

# ---------- мир: те же случайные числа и те же формулы, что в приборе unit (lorentz, world), но события — только в слое под срезом ----------
def frame(seed, eta_fix=None):
    """буст и поворот мира (как unit.lorentz), затем сдвиг времени u; eta_fix подменяет быстроту. (Lam, u, η, направление буста)"""
    rs = np.random.default_rng(seed); n = rs.normal(size=3); n /= np.linalg.norm(n); eta = rs.uniform(0, ETA_MAX); eta = eta if eta_fix is None else eta_fix
    if DIR is not None: n = DIR
    ch, sh = math.cosh(eta), math.sinh(eta); B = np.eye(4); B[0, 0] = ch; B[0, 1:] = sh * n; B[1:, 0] = sh * n; B[1:, 1:] += (ch - 1) * np.outer(n, n)
    q, _ = np.linalg.qr(rs.normal(size=(3, 3))); R = np.eye(4); R[1:, 1:] = q; return R @ B, rs.uniform(0, 1), eta, n
def window_shift(seed, rho=1.0):
    """сдвиг окна тени и радиус окна — как в unit.world('crystal', …, seed)"""
    rs = np.random.default_rng(seed); r = r4(rho); v = rs.normal(size=4); return v / np.linalg.norm(v) * r * 0.9 * rs.random() ** 0.25, r
def phase(seed):
    """положение среза среди слоёв времени, равномерно по всем неэквивалентным: сдвиг времени на c·√τ (c = a + bτ) вместе со сдвигом тени на c′·√|τ′| мира не меняет,
    поэтому (u, сдвиг окна по времени) — точка на торе; берём её равномерно в ячейке, натянутой на c = 1 и c = τ. (u, сдвиг окна по времени)"""
    a, b = np.random.default_rng(seed).random(2); return (a + b * TAU) * ST, (a + b * TAU_) * SI
def slab_events(seed, rho, R0, Lam, u, depth, half, ball, s0=None):
    """События кристалла unit.world('crystal', rho, [(−R0, R0)]⁴, seed), у которых в осях наблюдателя (Y = X·Lamᵀ, Y0 −= u) время −depth < Y0 < 0, а место — в шаре радиуса half
    (ball) или в ящике |Y_k| < half[k]. Возвращает X — надмножество (отбор по Y делает вызывающий теми же строками, что прибор); порядок событий не важен."""
    s, r = window_shift(seed, rho); s[0] = s[0] if s0 is None else s0; r2 = r * r; q0, q1 = u - depth, u; Li = np.linalg.inv(Lam)                    # X = Li·(Y + u·e0), Y0 + u ∈ (q0, q1)
    hw = np.abs(Li[:, 0]) * depth / 2 + (np.linalg.norm(Li[:, 1:], axis=1) * half if ball else np.abs(Li[:, 1:]) @ np.asarray(half, float)) + 1e-6
    ctr = Li[:, 0] * (q0 + q1) / 2; lo = np.maximum(ctr - hw, -R0); hi = np.minimum(ctr + hw, R0)
    c, cp = numbers(lo[0] / ST, hi[0] / ST, (s[0] - r) / SI, (s[0] + r) / SI); tv = c * ST; w0 = (cp * SI - s[0]) ** 2; o = np.argsort(tv); tv, w0 = tv[o], w0[o]
    (c1, w1), (c2, w2), (c3, w3) = [(c, (cp - s[k]) ** 2) for k in (1, 2, 3) for c, cp in [numbers(lo[k], hi[k], s[k] - r, s[k] + r)]]
    i1, i2 = [a.ravel() for a in np.meshgrid(np.arange(len(c1)), np.arange(len(c2)), indexing='ij')]; k = w1[i1] + w2[i2] <= r2 + 1e-9; i1, i2 = i1[k], i2[k]
    i1 = np.repeat(i1, len(c3)); i2 = np.repeat(i2, len(c3)); i3 = np.tile(np.arange(len(c3)), len(i1) // max(len(c3), 1)); k = (w1[i1] + w2[i2]) + w3[i3] <= r2 + 1e-9
    i1, i2, i3 = i1[k], i2[k], i3[k]; x = np.column_stack([c1[i1], c2[i2], c3[i3]])
    A = Lam[1:, 1:] - np.outer(Lam[1:, 0], Lam[0, 1:]) / Lam[0, 0]; b = Lam[1:, 0] / Lam[0, 0]; Yc = x @ A.T + b * (q0 + q1) / 2     # место в осях наблюдателя при времени в середине слоя
    k = (np.linalg.norm(Yc, axis=1) < half + np.linalg.norm(b) * depth / 2 + 1e-6) if ball else (np.abs(Yc) < np.asarray(half, float) + np.abs(b) * depth / 2 + 1e-6).all(1)
    i1, i2, i3, x = i1[k], i2[k], i3[k], x[k]; g = x @ Lam[0, 1:]                                                  # Y0 + u = Lam00·t + g
    a = np.searchsorted(tv, (q0 - g) / Lam[0, 0] - 1e-9, 'left'); cnt = np.searchsorted(tv, (q1 - g) / Lam[0, 0] + 1e-9, 'right') - a
    rep = np.repeat(np.arange(len(x)), cnt); ti = a[rep] + np.arange(len(rep)) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    k = ((w0[ti] + w1[i1[rep]]) + w2[i2[rep]]) + w3[i3[rep]] <= r2                                                # тот же порядок сложения тени, что в world.core.crystal
    return np.column_stack([tv[ti[k]], x[rep[k]]])

# ---------- счёт молекул: те же условия, что unit.count_edge и unit.count ----------
def lone_future(X, past, cand, t):
    """для каждого кандидата p₋ — его единственное событие прошлого Σ в будущем (номер в X) или −1; соседи по месту — деревом (будущее под срезом ближе, чем |t|)"""
    Xp = X[past]; nb = cKDTree(Xp[:, 1:]).query_ball_point(X[cand, 1:], -t[cand] + 1e-9); out = np.full(len(cand), -1)
    for m, i in enumerate(cand):
        idx = np.asarray(nb[m], int); d = Xp[idx] - X[i]; fut = (d[:, 0] > 0) & (d[:, 0] ** 2 - (d[:, 1:] ** 2).sum(1) > 1e-12)
        if np.count_nonzero(fut) == 1: out[m] = past[idx[np.nonzero(fut)[0][0]]]
    return out
def count_edge(X, T, D):
    """молекулы через кромку ромба высоты T (unit.count_edge)"""
    t = X[:, 0]; r = np.sqrt((X[:, 1:] ** 2).sum(1)); past = np.nonzero(t < 0)[0]
    cand = past[(r[past] > t[past] + T / 2) & (t[past] > -D) & (r[past] < t[past] + T / 2 + D)]; j = lone_future(X, past, cand, t); j = j[j >= 0]
    return int(np.count_nonzero(r[j] < t[j] + T / 2))
def count_rind(X, D, L):
    """молекулы через плоский горизонт x = t поперечника L (unit.count)"""
    t, x = X[:, 0], X[:, 1]; tr = np.abs(X[:, 2:]).max(1); past = np.nonzero(t < 0)[0]
    cand = past[(x[past] > t[past]) & (tr[past] < L / 2) & (t[past] > -D) & (x[past] < D)]; j = lone_future(X, past, cand, t); j = j[j >= 0]
    return int(np.count_nonzero(x[j] < t[j]))
def edge_one(T, s, D=2.5, S0=5000, rho=1.0, eta_fix=None):
    """мир s ансамбля unit.molecules_edge(T, D, S0=5000): счёт на кромке"""
    Lam, u, eta, n = frame(700 + S0 + (s if FRAME is None else FRAME), eta_fix); R0 = (T / 2 + D + 1) * EBOX + D * EBOX + (4 if PHASE else 0); u, s0 = phase(40000 + S0 + s) if PHASE else (u, None)
    X = slab_events(S0 + s + 1, rho, R0, Lam, u, D + 0.5, T / 2 + D + 0.5, True, s0); Y = X @ Lam.T; Y[:, 0] -= u
    rr = np.sqrt((Y[:, 1:] ** 2).sum(1)); sel = (Y[:, 0] < 0) & (Y[:, 0] > -D - 0.5) & (rr < T / 2 + D + 0.5); return count_edge(Y[sel], T, D)
def rind_one(L, s, D=3.0, S0=9000, rho=1.0, eta_fix=None):
    """мир s ансамбля unit.molecules('crystal', 1.0, L, D, S0=9000): счёт на плоском горизонте"""
    Lam, u, eta, n = frame(100 + S0 + (s if FRAME is None else FRAME), eta_fix); R0 = (L / 2 + D + 2) * EBOX + D * EBOX + (4 if PHASE else 0); u, s0 = phase(40000 + S0 + s) if PHASE else (u, None)
    X = slab_events(S0 + s + 1, rho, R0, Lam, u, D + 0.5, [D + 1, L / 2 + D + 1, L / 2 + D + 1], False, s0); Y = X @ Lam.T; Y[:, 0] -= u
    sel = (Y[:, 0] < 0) & (Y[:, 0] > -D - 0.5) & (np.abs(Y[:, 1]) < D + 1) & (np.abs(Y[:, 2:]).max(1) < L / 2 + D + 1); return count_rind(Y[sel], D, L)
def params(tag, s):
    """параметры мира s: η, u, направление буста (3), сдвиг окна (4)"""
    S0, off = (5000, 700) if tag == 'edge' else (9000, 100); Lam, u, eta, n = frame(off + S0 + (s if FRAME is None else FRAME), ETA); sh = window_shift(S0 + s + 1)[0]
    if PHASE: u, sh[0] = phase(40000 + S0 + s)
    return [eta, u, *n, *sh]
def edge_job(a): T, s0 = a; return [edge_one(T, s0 + s, eta_fix=ETA) for s in range(CHUNK)]
def rind_job(a): L, s0 = a; return [rind_one(L, s0 + s, eta_fix=ETA) for s in range(CHUNK)]

# ---------- чтение ----------
def stats(Ns):
    Ns = np.asarray(Ns, float); m, s = Ns.mean(), Ns.std(); z = (Ns - m) / s if s > 0 else Ns * 0
    return dict(mean=m, std=s, rel=s / m, skew=(z ** 3).mean(), kurt=(z ** 4).mean() - 3, zero=(Ns == 0).mean(), n=len(Ns))
def gamma(M):
    """наклон ln(разброс) от ln(среднего) по столбцам M (миры × размеры)"""
    return np.polyfit(np.log(M.mean(0)), np.log(M.std(0)), 1)[0] if M.shape[1] > 1 else float('nan')
def boot(M, f, nb=1000, seed=1):
    """ошибка величины f(M) бутстрэпом по мирам (строки M — миры, одни и те же на всех размерах)"""
    rs = np.random.default_rng(seed); n = len(M); return float(np.std([f(M[rs.integers(0, n, n)]) for _ in range(nb)]))
def table(M, sizes, x, bins, name):
    """по корзинам x: среднее в корзине / общее среднее, разброс в корзине / общее среднее, доля общей дисперсии"""
    print('      %-5s' % name + ''.join('   %5.2f–%-5.2f     ' % (a, b) for a, b in zip(bins[:-1], bins[1:])), flush=True)
    for k, S in enumerate(sizes):
        N = M[:, k]; xs = x(S); m = N.mean(); tot = ((N - m) ** 2).sum(); line = '      %-5g' % S
        for a, b in zip(bins[:-1], bins[1:]):
            q = (xs >= a) & (xs < b); line += '  %4.2f %5.3f %4.2f %3d' % (N[q].mean() / m, N[q].std() / m, ((N[q] - m) ** 2).sum() / tot, q.sum()) if q.sum() > 1 else '         —          '
        print(line, flush=True)

if __name__ == '__main__':
    T0 = time.time()
    if CHECK:                                                              # сверка с прибором: те же миры, счёт мир в мир
        from goldlab.instruments import unit as U
        from goldlab.world.core import crystal
        ns = min(NSEED, 20); plain = ETA is None and FRAME is None and not PHASE
        def box_world(S0, s, R0):                                          # мир во всём ящике, как unit.world: то же правило и тот же сдвиг окна, что у слоя
            sh, r = window_shift(S0 + s + 1); sh[0] = phase(40000 + S0 + s)[1] if PHASE else sh[0]; return crystal([(-R0, R0)] * 4, r, shift=sh)
        def edge_ref(T, s, D=2.5, S0=5000):                                # тело unit.molecules_edge: мир во всём ящике и счёт прибора, оси — из frame()
            Lam, u, eta, n = frame(700 + S0 + (s if FRAME is None else FRAME), ETA); R0 = (T / 2 + D + 1) * EBOX + D * EBOX + (4 if PHASE else 0); u = phase(40000 + S0 + s)[0] if PHASE else u
            Y = box_world(S0, s, R0) @ Lam.T; Y[:, 0] -= u; rr = np.sqrt((Y[:, 1:] ** 2).sum(1))
            return int(U.count_edge(Y[(Y[:, 0] < 0) & (Y[:, 0] > -D - 0.5) & (rr < T / 2 + D + 0.5)], T, D))
        def rind_ref(L, s, D=3.0, S0=9000):                                # тело unit.molecules
            Lam, u, eta, n = frame(100 + S0 + (s if FRAME is None else FRAME), ETA); R0 = (L / 2 + D + 2) * EBOX + D * EBOX + (4 if PHASE else 0); u = phase(40000 + S0 + s)[0] if PHASE else u
            Y = box_world(S0, s, R0) @ Lam.T; Y[:, 0] -= u
            return int(U.count(Y[(Y[:, 0] < 0) & (Y[:, 0] > -D - 0.5) & (np.abs(Y[:, 1]) < D + 1) & (np.abs(Y[:, 2:]).max(1) < L / 2 + D + 1)], D, L)[0])
        for lab, sizes, one, ref, inst in (('кромка T', TS, edge_one, edge_ref, lambda T: U.molecules_edge(T=T, D=2.5, nseed=ns, S0=5000)[2]),
                                           ('плоский горизонт L', LS, rind_one, rind_ref, lambda L: U.molecules('crystal', 1.0, L=L, D=3.0, nseed=ns, S0=9000)[2])):
            for S in sizes:
                t = time.time(); a = [one(S, s, eta_fix=ETA) for s in range(ns)]; t1 = time.time() - t; t = time.time(); b = [int(v) for v in inst(S)] if plain else [ref(S, s) for s in range(ns)]
                print('%s = %g, миров %d: слой %s; %s %s; совпало %s   (слой %.1f с, прибор %.1f с)' % (lab, S, ns, a, 'прибор' if plain else 'ящик и счёт прибора', b, a == b, t1, time.time() - t), flush=True)
        sys.exit()
    out = {}; K = 4 * math.pi / (unit()['a'] ** 2 * N_MOL)
    if ETA is not None: print('быстрота буста у всех миров задана: η = %g' % ETA, flush=True)
    if FRAME is not None: print('оси наблюдателя у всех миров одни — мира %d; свой у каждого только сдвиг окна' % FRAME, flush=True)
    if PHASE: print('положение среза среди слоёв времени разыграно равномерно (u и временная часть сдвига окна — точка на торе)', flush=True)
    with Pool(PROC) as pool:
        for tag, sizes, job, lab in (('edge', TS, edge_job, 'кромка ромба, T'), ('rind', LS, rind_job, 'плоский горизонт, L')):
            if not sizes: continue
            par = np.array([params(tag, s) for s in range(NSEED)]); out['par_' + tag] = par; cols = []; short = lab.split(',')[0]
            for S in sizes:
                Ns = np.array(sum(pool.map(job, [(S, k * CHUNK) for k in range(NSEED // CHUNK)]), [])); out['%s_%g' % (tag, S)] = Ns; cols.append(Ns.astype(float)); st = stats(Ns)
                print('%s = %-5g  миров %4d  среднее %8.1f  разброс %7.1f  разброс/среднее %.3f ± %.3f  (1/√среднее %.3f)  асимм. %+.2f  эксцесс %+.2f  нулей %.3f   %.0f с'
                      % (lab, S, st['n'], st['mean'], st['std'], st['rel'], boot(cols[-1][:, None], lambda m: m.std() / m.mean()), 1 / math.sqrt(max(st['mean'], 1e-9)),
                         st['skew'], st['kurt'], st['zero'], time.time() - T0), flush=True)
            M = np.column_stack(cols); eta = par[:len(M), 0]
            print('   %s: разброс ∝ среднее^γ, γ = %.3f ± %.3f  (1 — согласованное незнание, закон Λ ∝ 1/A; 0.5 — независимые пары, Λ ∝ 1/√A)' % (short, gamma(M), boot(M, gamma)), flush=True)
            if len(sizes) > 3: print('   %s: γ по трём самым большим размерам = %.3f ± %.3f' % (short, gamma(M[:, -3:]), boot(M[:, -3:], gamma)), flush=True)
            if tag == 'edge':
                rel = M[:, -1].std() / M[:, -1].mean(); print('   Λ при «незнание = разброс» (колокол) на самом большом T: Λ·A = %.3f·(среднее/разброс) = %.2f; данные Λ·A_max = 4.20 (§499)' % (K, K / rel), flush=True)
            if FRAME is not None: print('   оси наблюдателя: η = %.3f, сдвиг времени u = %.3f' % (par[0, 0], par[0, 1]), flush=True)
            if ETA is None and FRAME is None:
                print('   %s — кто набирает разброс. В клетке: среднее в корзине / общее среднее, разброс в корзине / общее среднее, доля общей дисперсии, миров' % short, flush=True)
                print('   по быстроте буста η:', flush=True); table(M, sizes, lambda S: eta, [0, 0.03, 0.06, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6], lab.split(', ')[1])
                print('   по η·%s (уход среза от слоёв времени кристалла на поперечнике):' % lab.split(', ')[1], flush=True); table(M, sizes, lambda S: eta * S, [0, 1, 2, 4, 8, 16, 32, 64], lab.split(', ')[1])
    name = 'edgeslab31%s%s' % ('' if ETA is None else '_eta%g' % ETA, '' if FRAME is None else '_frame%d' % FRAME) + ('_phase' if PHASE else '') + '.npz'; np.savez(os.path.join(WORK, name), **out); print('записано: work/%s   %.0f с' % (name, time.time() - T0))
