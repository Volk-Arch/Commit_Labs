"""Счётчик кручения (журнал `track31-doc` §222; мысль пользователя «вдоль бесплатно, поперёк платно — это кручение»): модель 1 + 2 (`tilt_31`). Квадратик из события (x, ℓ) по тонкой оси a:
путь 1 — шаг по толстой нити метки ℓ к следующему событию x⁺, затем шаг по тонкой нити в x⁺ к следующей метке; путь 2 — сначала тонкий шаг к ℓ′ в x, затем толстый шаг метки ℓ′.
Квадратик замкнут, если оба пути приходят в одно событие; доля незамкнутых — плотность «кручения» (дислокаций, ср. бюргерсов вектор фазона §54). Шаги — по счёту вдоль нитей (как в операторе).
Сравнение: (а) перекос поперёк — сдвиг окна по толстой тени, свой у каждой метки, δ·φ(ℓ) (профили §219); (б) сдвиг вдоль — один для всех меток, но зависящий от толстой точки x:
наклон w = δ·(x − x_c)/(L/2) и изгиб w = δ·((x − x_c)/(L/2))² («гравитационный» — неоднородный фазон вдоль мира). Для каждого — ΔE на событие (оператор порядка, −½Σ|λ|) и
Δ(доля незамкнутых квадратиков). Вопрос: ΔE ∝ Δкручения с одним коэффициентом для всех профилей? и замыкаются ли квадратики при сдвиге вдоль?"""
import os, sys, time, numpy as np, scipy.linalg as la
_D = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault('XSPAN', '2000'); os.environ.setdefault('L', '20')
src = open(os.path.join(_D, 'tilt_31.py'), encoding='utf-8').read(); src = src[:src.index("print('модель 1 + 2")]
g = {'__file__': os.path.join(_D, 'tilt_31.py'), '__name__': 'tilt'}; exec(compile(src, 'tilt_31.py', 'exec'), g)
nl, y2, tid, types, I, c, R, L = g['nl'], g['y2'], g['tid'], g['types'], g['I'], g['c'], g['R'], g['L']
xs_all, xps_all, sinc_thread, s1, s2, s3 = g['xs_all'], g['xps_all'], g['sinc_thread'], g['s1'], g['s2'], g['s3']
T0 = time.time()
def world(x0, shift_fn):
    sel = (xs_all >= x0) & (xs_all < x0 + L); xs = xs_all[sel]; xp = xps_all[sel]
    pres = (xp[:, None] - shift_fn(xs)) ** 2 + y2[None, :] < R * R; return xs, pres
def energy(pres):
    N = int(pres.sum()); num = -np.ones(pres.shape, int); num[pres] = np.arange(N)
    Dx = ([], [], []); D1 = ([], [], []); D2 = ([], [], [])
    for l in range(nl): sinc_thread(list(num[pres[:, l], l]), *Dx)
    for xi in range(pres.shape[0]):
        ls = np.where(pres[xi])[0]
        for ax, D in ((0, D1), (1, D2)):
            other = I[ls, 1 - ax]
            for v in np.unique(other):
                gg = ls[other == v]; gg = gg[np.argsort(c[I[gg, ax]])]; sinc_thread(list(num[xi, gg]), *D)
    def M(D):
        A = np.zeros((N, N)); A[np.array(D[0], int), np.array(D[1], int)] = D[2]; return A
    H = np.kron(1j * M(Dx), s1) + np.kron(1j * M(D1), s2) + np.kron(1j * M(D2), s3); H = (H + H.conj().T) / 2
    return -0.5 * np.abs(la.eigvalsh(H)).sum() / N
order = np.argsort(c)                                                                     # c уже отсортированы: индекс = порядок вдоль оси
def torsion(pres):
    nx = pres.shape[0]; nxt_x = -np.ones(pres.shape, int)                                 # следующий толстый шаг метки ℓ из x
    for l in range(nl):
        idx = np.where(pres[:, l])[0]; nxt_x[idx[:-1], l] = idx[1:]
    opn = tot = 0
    for ax in range(2):
        nxt_l = -np.ones(pres.shape, int)                                                 # следующий тонкий шаг по оси ax в точке x
        for xi in range(nx):
            ls = np.where(pres[xi])[0]; other = I[ls, 1 - ax]
            for v in np.unique(other):
                gg = ls[other == v]; gg = gg[np.argsort(c[I[gg, ax]])]; nxt_l[xi, gg[:-1]] = gg[1:]
        for xi, l in np.argwhere(pres):
            x1 = nxt_x[xi, l]; l2 = nxt_l[xi, l]
            if x1 < 0 or l2 < 0: continue
            e1 = (x1, nxt_l[x1, l]); e2 = (nxt_x[xi, l2], l2)
            tot += 1; opn += int(e1 != e2)
    return opn / max(tot, 1), tot
NENS = int(os.environ.get('NENS', '24')); rng = np.random.default_rng(1); X0 = rng.uniform(0, float(os.environ['XSPAN']), NENS)
DS = [float(x) for x in os.environ.get('DS', '0.1,0.2,0.4').split(',')]
def nrm(phi): return phi / np.sqrt((phi ** 2).mean()) if np.ptp(phi) > 0 else phi
across = [('поперёк: постоянный', np.ones(nl)), ('поперёк: радиальный', nrm(y2 - y2.mean()))] + [('поперёк: тип %s' % t, nrm((tid == types.index(tuple(int(ch) for ch in t))) - (tid == types.index(tuple(int(ch) for ch in t))).mean())) for t in ('0101', '1001', '2000')]
profs = [(nm, (lambda phi: (lambda dl, x0: (lambda xs: dl * phi[None, :] + 0 * xs[:, None])))(phi)) for nm, phi in across]
profs += [('вдоль: наклон', lambda dl, x0: (lambda xs: (dl * (xs - x0 - L / 2) / (L / 2))[:, None] + np.zeros((1, nl))))]
profs += [('вдоль: изгиб', lambda dl, x0: (lambda xs: (dl * ((xs - x0 - L / 2) / (L / 2)) ** 2)[:, None] + np.zeros((1, nl))))]
base = []
for x0 in X0:
    xs, pres = world(x0, lambda xs: np.zeros((len(xs), nl))); base.append((energy(pres), *torsion(pres)))
print('модель 1 + 2, куски L = %g × %d: δ = 0 — энергия на событие %.4f, доля незамкнутых квадратиков %.4f (квадратиков на кусок %.0f)   %.0f с'
      % (L, NENS, np.mean([b[0] for b in base]), np.mean([b[1] for b in base]), np.mean([b[2] for b in base]), time.time() - T0), flush=True)
rows = []
for nm, mk in profs:
    out = []
    for dl in DS:
        r_ = []
        for x0, b in zip(X0, base):
            xs, pres = world(x0, mk(dl, x0)); e = energy(pres); t, _ = torsion(pres); r_.append((e - b[0], t - b[1]))
        r_ = np.array(r_); m = r_.mean(0); s = r_.std(0) / np.sqrt(len(r_)); rows.append((nm, dl, m[0], s[0], m[1], s[1]))
        out.append('δ=%g: ΔE %+.4f ± %.4f, Δкруч. %+.4f ± %.4f' % (dl, m[0], s[0], m[1], s[1]))
    print('%-22s %s   %.0f с' % (nm, ' | '.join(out), time.time() - T0), flush=True)
A = np.array([[r[4], r[2]] for r in rows if r[0].startswith('поперёк') and 'постоянный' not in r[0]])
k = (A[:, 0] @ A[:, 1]) / (A[:, 0] @ A[:, 0]); res = A[:, 1] - k * A[:, 0]; cc = np.corrcoef(A[:, 0], A[:, 1])[0, 1]
print('поперёк (неоднородные профили, %d точек): ΔE ≈ k·Δкруч., k = %.3f; корреляция %.3f; остаток (СКО) %.4f при разбросе ΔE %.4f' % (len(A), k, cc, res.std(), A[:, 1].std()))
for r in rows:
    if r[0].startswith('вдоль'): print('  %s δ = %g: ΔE %+.4f, предсказание k·Δкруч. %+.4f' % (r[0], r[1], r[2], k * r[4]))
print('кручение: готово   %.0f с' % (time.time() - T0))
