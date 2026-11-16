"""ВОЛНА ТЯГОТЕНИЯ В ВОЛНОВОЙ ЗОНЕ — тот же счёт, что `gwzone_31` (журнал §565–§566; задание расчётной сессии C), быстрым путём и с честной ошибкой.
Мир, источник, наблюдатели, ядро, часы источника и эталон-линия — те же (мир и цепочка — из `world/stream`, те же формулы и тот же розыгрыш наблюдателей). Другое — как берётся число событий N в интервале (s, a):
`gwzone_31` для каждой пары перебирает полосу мира (`world/stream.count_between`), здесь N = C_S·C_A — произведение матриц «s раньше e» и «e раньше a» по кускам мира (как в `world/law.count_field31`), на видеокарте,
если она есть. N то же до единицы: интервал между любыми двумя событиями кристалла по модулю не меньше 1/(2r)² = 0.11, так что округление сравнения «раньше» не трогает. CHECK=1 — сверка N
с прямым перебором мира на случайных парах.
Что добавлено к печати `gwzone_31` (первая строка кольца — в его формате):
  1. «события, точный τ» — та же сумма по событиям источника, но интервал точный, а не из счёта: отделяет «мало событий источника у конуса» от «τ̂ из числа событий».
  2. Эталон для тела — не линия в центре, а шар постоянной плотности (среднее эталона-линии по точкам шара): у тела волна слабее линии в 3j₁(ΩB)/(ΩB) раз, статика — та же.
  3. NW миров (сдвиги окна; мир 0 — без сдвига, как в `gwzone_31`): наблюдатели одного мира делят одни и те же события источника у конуса и независимыми
     не являются; ошибка «по мирам» — складной нож по мирам.
Переменные `gwzone_31`: H, SRC (chain | ball:B), RINGS, NOBS, OMS, LAMG, OUT; новые: NW (1), W0 (0 — номер первого мира), CHECK, NOGPU.
Файл OUT, один мир: как у `gwzone_31` (Uc<i>, Ux<i>, r<i> по кольцам) и ещё Ut<i> (события, точный τ), Ub<i> (эталон-шар), w<i> (номер мира наблюдателя), a<i> (номер события-наблюдателя в мире).
Файл OUT, набор миров: суммы по наблюдателям каждого мира (функция `sums`); поле в каждом наблюдателе — при FULL=1 в файле …_full.npz.
Запуск: H=26 SRC=ball:1.5 RINGS='4,6;8,10;13,15;18,20' NOBS=1000 OMS=0,0.3,0.6 python goldlab/scripts/gwzonefast_31.py        (проба и сверка: H=16 RINGS='6,8;10,12' NOBS=20)"""
import os, sys, math, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
import numpy as np
from scipy.special import j1
from goldlab.world import stream as WS
from goldlab.world.core import r_for_density
from goldlab.world.mir31 import xp, asnp, GPU

H = float(os.environ.get('H', '45')); NOBS = int(os.environ.get('NOBS', '60')); LAM = float(os.environ.get('LAMG', '0.75'))
SRC = os.environ.get('SRC', 'ball:1.5'); BALL = float(SRC.split(':')[1]) if SRC.startswith('ball') else 0.0
RINGS = [tuple(float(v) for v in p.split(',')) for p in os.environ.get('RINGS', '12,16;24,28;36,40').split(';')]
OMS = [float(v) for v in os.environ.get('OMS', '0,0.3,0.6').split(',')]; NW = int(os.environ.get('NW', '1')); W0 = int(os.environ.get('W0', '0')); CHECK = bool(os.environ.get('CHECK'))
OUT = os.environ.get('OUT', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'work', 'gwzonefast31.npz'))
rp = lambda s: np.where(s < 5, np.sin(0.5 * math.pi * np.clip(s, 0, 5) / 5) ** 2, 1.0)
K = lambda tau: LAM * j1(LAM * tau) / tau

# ---------- мир, источник, наблюдатели — как в gwzone_31 ----------
def build(seed):
    """ромб полувысоты H кристалла плотности 1 (world/stream.diamond); seed = 0 — без сдвига окна (мир gwzone_31), иначе случайный сдвиг окна — тот же розыгрыш, что в world/regions.shifted"""
    if not seed: return WS.diamond(H, 4, 1.0)
    rs = np.random.default_rng(seed); r = r_for_density(1.0, 4); v = rs.normal(size=4); return WS.diamond(H, 4, 1.0, shift=v / np.linalg.norm(v) * r * 0.9 * rs.random() ** 0.25)
def source(X, rho):
    """события источника (номера в мире) и вес события: тело — все события шара; цепочка — самая длинная цепочка у оси"""
    if SRC.startswith('ball'):
        B = BALL; m = np.nonzero((np.linalg.norm(X[:, 1:], axis=1) < B) & (np.abs(X[:, 0]) < H - 1 - B))[0]; return m[np.argsort(X[m, 0])], 1.0 / (rho * 4 / 3 * math.pi * B ** 3)
    m = np.nonzero((np.abs(X[:, 1:]) < 0.6).all(1) & (np.abs(X[:, 0]) < H - 1))[0]; ch = m[WS.longest(X[m])]; S = X[ch]; return ch, (S[-1, 0] - S[0, 0]) / max(len(ch) - 1, 1)
def observers(X, rng):
    r = np.linalg.norm(X[:, 1:], axis=1); out = []
    for lo, hi in RINGS:
        t0 = H - hi - 1.0; c = np.nonzero((np.abs(X[:, 0] - t0) < 0.5) & (r > lo) & (r < hi))[0]; out.append(rng.choice(c, min(NOBS, len(c)), replace=False))
    return out

# ---------- число событий в интервале: произведение матриц порядка по кускам мира ----------
def before(P, Q):
    """матрица «событие P[i] раньше события Q[j]» (то же сравнение, что в gwzone_31: Δt > 0 и Δt² > Δx² + Δy² + Δz²)"""
    d0 = Q[None, :, 0] - P[:, None, 0]; return (d0 > 0) & (d0 * d0 > ((Q[None, :, 1] - P[:, None, 1]) ** 2 + (Q[None, :, 2] - P[:, None, 2]) ** 2) + (Q[None, :, 3] - P[:, None, 3]) ** 2)
def interval_counts(X, CH, A):
    """N[s, a] = число событий e мира с s ≺ e ≺ a. Берутся только события, которые вообще могут лежать между источником и кольцом (отбор по t ± |x|), кусками."""
    S = X[CH]; O = X[A]; r = np.linalg.norm(X[:, 1:], axis=1); u = X[:, 0] - r; v = X[:, 0] + r; rS = np.linalg.norm(S[:, 1:], axis=1); rO = np.linalg.norm(O[:, 1:], axis=1)
    E = X[(u > (S[:, 0] - rS).min() - 1e-9) & (v > (S[:, 0] + rS).min() - 1e-9) & (u < (O[:, 0] - rO).max() + 1e-9) & (v < (O[:, 0] + rO).max() + 1e-9)]
    Sg = xp.asarray(S); Og = xp.asarray(O); N = xp.zeros((len(CH), len(A)), dtype=xp.int64); step = max(1000, min(1 << 22, int(3e7 // max(len(CH), len(A)))))
    for i in range(0, len(E), step):
        e = xp.asarray(E[i:i + step]); N += xp.rint(before(Sg, e).astype(xp.float32) @ before(e, Og).astype(xp.float32)).astype(xp.int64)       # в куске не больше 2²² событий — сумма точная
    return asnp(N), len(E)
def interval_counts_slow(X, s, a):
    """то же перебором всего мира для одной пары (сверка)"""
    d1 = X - X[s]; d2 = X[a] - X; return int(((d1[:, 0] > 0) & (d1[:, 0] ** 2 > (d1[:, 1:] ** 2).sum(1)) & (d2[:, 0] > 0) & (d2[:, 0] ** 2 > (d2[:, 1:] ** 2).sum(1))).sum())

# ---------- поле в наблюдателях ----------
def line_ref(ta, d, t0s, t1s):
    """эталон-линия gwzone_31: покоящийся источник на расстоянии d, наблюдатель в момент ta; U[Ω] = −∫dt·rp·e^{iΩt}·K(τ) по 20000 точкам часов источника. ta, d — векторы."""
    ts = np.linspace(t0s, t1s, 20000); tt = ts - t0s; dts = np.gradient(tt); out = np.empty((len(d), len(OMS)), complex); ph = [dts * rp(tt) * np.exp(1j * Om * tt) for Om in OMS]
    for i in range(0, len(d), 200):
        D0 = ta[i:i + 200, None] - ts[None, :]; s2x = D0 ** 2 - (d[i:i + 200, None] ** 2); Kx = np.where((D0 > 0) & (s2x > 0), K(np.sqrt(np.maximum(s2x, 1e-12))), 0.0)
        for k, p in enumerate(ph): out[i:i + 200, k] = -(Kx * p[None, :]).sum(1)
    return out
def ball_ref(O, t0s, t1s):
    """эталон для тела: шар |x| < B постоянной плотности — среднее эталона-линии по 4000 точкам шара (расстояние до наблюдателя — по сетке с шагом 0.01, отдельно на каждом слое времени)."""
    n = 4000; k = np.arange(n) + 0.5; rad = BALL * (k / n) ** (1 / 3); ct = 1 - 2 * k / n; phi = math.pi * (1 + 5 ** .5) * k; st = np.sqrt(1 - ct * ct)
    P = np.column_stack([rad * st * np.cos(phi), rad * st * np.sin(phi), rad * ct]); out = np.empty((len(O), len(OMS)), complex); tl = np.round(O[:, 0], 9)
    for t in np.unique(tl):
        m = np.nonzero(tl == t)[0]; D = np.linalg.norm(O[m, None, 1:] - P[None, :, :], axis=2); g = np.arange(max(D.min() - 0.02, 1e-3), D.max() + 0.02, 0.01); G = line_ref(np.full(len(g), t), g, t0s, t1s)
        for q in range(len(OMS)): out[m, q] = np.interp(D, g, G[:, q].real).mean(1) + 1j * np.interp(D, g, G[:, q].imag).mean(1)
    return out
def fields(X, CH, A, rho, dtau):
    """в наблюдателях A: счёт (τ̂ из числа событий), та же сумма с точным τ, эталон-линия, эталон-шар; ещё — сколько событий мира перебрано"""
    S = X[CH]; O = X[A]; t0s = S[:, 0].min(); st = S[:, 0] - t0s; N, ne = interval_counts(X, CH, A)
    dS = O[None, :, :] - S[:, None, :]; s2 = dS[..., 0] ** 2 - (dS[..., 1:] ** 2).sum(-1); ok = (dS[..., 0] > 0) & (s2 > 0)
    Kc = np.where(ok, K(np.maximum(WS.tau_hat(N, rho, 4), 1e-9)), 0.0); Kt = np.where(ok, K(np.sqrt(np.maximum(s2, 1e-12))), 0.0)
    W = np.array([dtau * rp(st) * np.exp(1j * Om * st) for Om in OMS]); Uc = -(W @ Kc).T; Ut = -(W @ Kt).T
    Ux = line_ref(O[:, 0], np.linalg.norm(O[:, 1:], axis=1), t0s, S[:, 0].max()); Ub = ball_ref(O, t0s, S[:, 0].max()) if BALL else Ux
    return Uc, Ut, Ux, Ub, N, ok, ne

# ---------- чтение ----------
def fit(U, R, grp=None):
    """q = Σ U·R̄ / Σ|R|² (как в gwzone_31) и складной нож: по наблюдателям (grp = None) или по группам grp (мирам). (q, ошибка |q|, ошибка |q|/|q₀|, ошибка фазы)"""
    T = U * np.conj(R); D = np.abs(R) ** 2
    if grp is not None: g = np.unique(grp); T = np.array([T[grp == k].sum(0) for k in g]); D = np.array([D[grp == k].sum(0) for k in g])
    q = T.sum(0) / D.sum(0); n = len(T)
    if n < 2: z = np.full(len(q), float('nan')); return q, z, z, z
    jk = (T.sum(0) - T) / (D.sum(0) - D); f = lambda y: np.sqrt((n - 1) * np.var(y, axis=0)); return q, f(np.abs(jk)), f(np.abs(jk) / np.abs(jk[:, :1])), f(np.angle(jk))
def sums(d):
    """сжатая запись кольца для набора миров — суммы по наблюдателям каждого мира (их хватает на все таблицы): T<пара> = Σ U·R̄ и D = Σ|R|² (миры × частоты) для пар
    cx счёт/линия, cb счёт/шар, tb точный τ/шар, ct счёт/точный τ; mom — по всем наблюдателям кольца [число, Σs, Σs², Σt, Σt²] для s = Re(Uc/Ub), t = Re(Ut/Ub) при Ω = 0;
    wm — [Σ, Σ²] от |Uc/Ub| по частотам; ur — среднее |U|·r: счёт, точный τ, эталон."""
    g = np.unique(d['w']); S = lambda a: np.array([a[d['w'] == k].sum(0) for k in g]); s = (d['Uc'][:, 0] / d['Ub'][:, 0]).real; t = (d['Ut'][:, 0] / d['Ub'][:, 0]).real; wa = np.abs(d['Uc'] / d['Ub'])
    return dict(Tcx=S(d['Uc'] * np.conj(d['Ux'])), Dx=S(np.abs(d['Ux']) ** 2), Tcb=S(d['Uc'] * np.conj(d['Ub'])), Db=S(np.abs(d['Ub']) ** 2), Ttb=S(d['Ut'] * np.conj(d['Ub'])), Tct=S(d['Uc'] * np.conj(d['Ut'])), Dt=S(np.abs(d['Ut']) ** 2),
                mom=np.array([len(s), s.sum(), (s * s).sum(), t.sum(), (t * t).sum()]), wm=np.array([wa.sum(0), (wa * wa).sum(0)]), nw=np.array([(d['w'] == k).sum() for k in g]),
                ur=np.array([(np.abs(d[key]) * d['r'][:, None]).mean(0) for key in ('Uc', 'Ut', 'Ub')]))

if __name__ == '__main__':
    print('счёт на %s; H = %g, источник %s, Λ = %.2f, Ω = %s, миров %d (с %d-го), наблюдателей на кольцо в мире %d' % ('видеокарте' if GPU else 'процессоре', H, SRC, LAM, OMS, NW, W0, NOBS), flush=True)
    acc = [dict(Uc=[], Ut=[], Ux=[], Ub=[], r=[], w=[], a=[]) for _ in RINGS]; masses = []; ff = [3 * (math.sin(Om * BALL) - Om * BALL * math.cos(Om * BALL)) / (Om * BALL) ** 3 if Om * BALL > 0 else 1.0 for Om in OMS]
    for wd in range(W0, W0 + NW):
        T0 = time.time(); X, RHO = build(wd); CH, DTAU = source(X, RHO); S = X[CH]
        mass = len(CH) * DTAU / (S[-1, 0] - S[0, 0]); masses.append(mass)                 # сумма весов на единицу времени: у эталона 1 (у цепочки — по построению)
        print('мир %d: %d событий, ρ = %.4f, %.0f с; источник (%s): %d событий, t от %.1f до %.1f, вес события %.4f, сумма весов на единицу времени %.4f' % (wd, len(X), RHO, time.time() - T0, SRC, len(CH), S[0, 0], S[-1, 0], DTAU, mass), flush=True)
        obs = observers(X, np.random.default_rng(wd))
        for k, ((lo, hi), A) in enumerate(zip(RINGS, obs)):
            T0 = time.time(); Uc, Ut, Ux, Ub, N, ok, ne = fields(X, CH, A, RHO, DTAU); r = np.linalg.norm(X[A, 1:], axis=1); d = acc[k]
            for key, val in (('Uc', Uc), ('Ut', Ut), ('Ux', Ux), ('Ub', Ub), ('r', r), ('w', np.full(len(A), wd)), ('a', A)): d[key].append(val)
            q, eq, er, ep = fit(Uc, Ux)
            line = '; '.join('Ω = %g: счёт/континуум %.4f, к статике %.4f ± %.4f, фаза %+.4f ± %.4f, |U|·r континуум %.4f' % (Om, abs(q[i]), abs(q[i]) / abs(q[0]), er[i], np.angle(q[i]), ep[i], np.mean(np.abs(Ux[:, i]) * r))
                             for i, Om in enumerate(OMS))
            print('кольцо %g–%g (%d наблюдателей, %.0f с): %s' % (lo, hi, len(A), time.time() - T0, line), flush=True)
            if NW == 1 or CHECK:
                n0 = (ok & (N == 0)).sum(0); print('   событий мира перебрано %d; пар источник–наблюдатель на наблюдателя %.0f, из них без единого события между (у самого конуса) %.1f' % (ne, ok.sum(0).mean(), n0.mean()), flush=True)
            if CHECK:
                rs = np.random.default_rng(1); ii, jj = np.nonzero(ok); pick = rs.choice(len(ii), min(100, len(ii)), replace=False); bad = sum(interval_counts_slow(X, CH[ii[p]], A[jj[p]]) != N[ii[p], jj[p]] for p in pick)
                print('   сверка N с перебором всего мира: пар %d, расхождений %d (N от %d до %d)' % (len(pick), bad, N[ii[pick], jj[pick]].min(), N[ii[pick], jj[pick]].max()), flush=True)
        del X
        if GPU: xp.get_default_memory_pool().free_all_blocks()
    print('ИТОГ по кольцам (все миры вместе; ошибка — складной нож по %s). Эталон «шар» — тело постоянной плотности; у линии волна сильнее в 1/(3j₁(ΩB)/(ΩB)): %s' %
          ('мирам' if NW > 1 else 'наблюдателям: они делят одни события источника, ошибка занижена', ', '.join('Ω = %g — %.3f' % (Om, f) for Om, f in zip(OMS, ff))), flush=True)
    print('сумма весов источника на единицу времени (у эталона 1): среднее по мирам %.4f, от %.4f до %.4f — на неё делится статика, если нужна масса «как у эталона»' % (np.mean(masses), min(masses), max(masses)), flush=True)
    out = dict(H=H, LAM=LAM, OMS=OMS, rings=np.array(RINGS), NW=NW, W0=W0, SRC=SRC, mass=np.array(masses)); small = dict(out)
    for k, ((lo, hi), d) in enumerate(zip(RINGS, acc)):
        d = {key: np.concatenate(val) for key, val in d.items()}; grp = d['w'] if NW > 1 else None; out.update({'%s%d' % (key, k): val for key, val in d.items()}); small.update({'%s%d' % (key, k): val for key, val in sums(d).items()})
        print('кольцо %g–%g, наблюдателей %d:' % (lo, hi, len(d['r'])), flush=True)
        for name, U, R in (('счёт / эталон-линия', d['Uc'], d['Ux']), ('счёт / эталон-шар', d['Uc'], d['Ub']), ('события с точным τ / эталон-шар', d['Ut'], d['Ub']), ('счёт / события с точным τ', d['Uc'], d['Ut'])):
            if not BALL and 'шар' in name: continue
            q, eq, er, ep = fit(U, R, grp)
            print('   %-32s ' % name + '; '.join('Ω = %g: %.4f ± %.4f, к статике %.4f ± %.4f, фаза %+.4f ± %.4f' % (Om, abs(q[i]), eq[i], abs(q[i]) / abs(q[0]), er[i], np.angle(q[i]), ep[i]) for i, Om in enumerate(OMS)), flush=True)
        print('   |U|·r:  ' + '; '.join('Ω = %g: счёт %.4f, события с точным τ %.4f, эталон %.4f' % (Om, np.mean(np.abs(d['Uc'][:, i]) * d['r']), np.mean(np.abs(d['Ut'][:, i]) * d['r']), np.mean(np.abs(d['Ub'][:, i]) * d['r']))
                                      for i, Om in enumerate(OMS)), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
    if NW == 1: np.savez(OUT, **out)                                      # один мир: поле в каждом наблюдателе, как у gwzone_31
    else:                                                                 # набор миров: суммы по мирам; поле в каждом наблюдателе — только по просьбе (FULL=1, файл …_full.npz, десятки МБ)
        np.savez(OUT, **small)
        if os.environ.get('FULL'): np.savez(OUT[:-4] + '_full.npz', **out)
    print('файл:', OUT)
