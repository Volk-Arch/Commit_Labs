"""Подшипник или трение (журнал `track31-doc` §223; образ пользователя: «горбики в ямках — сухое трение; подвижные горбики — подшипник»). Модель 1 + 2 (`torsion_31`).
Для каждого сдвига окна считаются: (1) перескоки — число событий (x, ℓ), которые появились или исчезли относительно δ = 0, на событие; (2) кручение на уровне оператора — ‖[D_x, D_a]‖²_F
на событие (сумма по двум тонким осям; синк-веса, как в операторе); (3) доля незамкнутых квадратиков (§222); (4) ΔE оператора порядка. Вопросы: ΔE = ε·(перескоки) с одним ε для всех
профилей поперёк (сухое трение — цена за каждый перескок)? Вдоль (наклон, изгиб — «гравитация»): перескоки есть, а цены нет (подшипник)? Какая из мер кручения лучше всего следит за ценой?"""
import os, sys, time, numpy as np, scipy.linalg as la
_D = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(_D, 'torsion_31.py'), encoding='utf-8').read(); src = src[:src.index("NENS = int(")]
g = {'__file__': os.path.join(_D, 'torsion_31.py'), '__name__': 'tors'}; exec(compile(src, 'torsion_31.py', 'exec'), g)
world, torsion, nl, y2, tid, types, I, c, L = g['world'], g['torsion'], g['nl'], g['y2'], g['tid'], g['types'], g['I'], g['c'], g['L']
sinc_thread, s1, s2, s3 = g['sinc_thread'], g['s1'], g['s2'], g['s3']
T0 = time.time()
def ops(pres):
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
    A, B1, B2 = M(Dx), M(D1), M(D2)
    H = np.kron(1j * A, s1) + np.kron(1j * B1, s2) + np.kron(1j * B2, s3); H = (H + H.conj().T) / 2
    E = -0.5 * np.abs(la.eigvalsh(H)).sum() / N
    com = (np.linalg.norm(A @ B1 - B1 @ A) ** 2 + np.linalg.norm(A @ B2 - B2 @ A) ** 2) / N
    return E, com
NENS = int(os.environ.get('NENS', '24')); rng = np.random.default_rng(1); X0 = rng.uniform(0, float(os.environ['XSPAN']), NENS)
DS = [float(x) for x in os.environ.get('DS', '0.1,0.2,0.4').split(',')]
def nrm(phi): return phi / np.sqrt((phi ** 2).mean()) if np.ptp(phi) > 0 else phi
def across(phi): return lambda dl, x0: (lambda xs: dl * phi[None, :] + 0 * xs[:, None])
profs = [('поперёк: постоянный', across(np.ones(nl))), ('поперёк: радиальный', across(nrm(y2 - y2.mean())))]
profs += [('поперёк: тип %s' % t, across(nrm((tid == types.index(tuple(int(ch) for ch in t))) - (tid == types.index(tuple(int(ch) for ch in t))).mean()))) for t in ('0101', '1001', '2000')]
profs += [('вдоль: наклон', lambda dl, x0: (lambda xs: (dl * (xs - x0 - L / 2) / (L / 2))[:, None] + np.zeros((1, nl))))]
profs += [('вдоль: изгиб', lambda dl, x0: (lambda xs: (dl * ((xs - x0 - L / 2) / (L / 2)) ** 2)[:, None] + np.zeros((1, nl))))]
base = []
for x0 in X0:
    xs, pres = world(x0, lambda xs: np.zeros((len(xs), nl))); E, com = ops(pres); base.append((pres, E, com, torsion(pres)[0]))
print('δ = 0: E %.4f, ‖[D_x, D_тонк]‖²/N %.3f, незамкнутых %.4f   %.0f с' % (np.mean([b[1] for b in base]), np.mean([b[2] for b in base]), np.mean([b[3] for b in base]), time.time() - T0), flush=True)
rows = []
for nm, mk in profs:
    out = []
    for dl in DS:
        r_ = []
        for x0, b in zip(X0, base):
            xs, pres = world(x0, mk(dl, x0)); E, com = ops(pres); t = torsion(pres)[0]
            hops = (pres ^ b[0]).sum() / b[0].sum(); r_.append((E - b[1], hops, com - b[2], t - b[3]))
        m = np.mean(r_, 0); s = np.std(r_, 0) / np.sqrt(len(r_)); rows.append((nm, dl, *m))
        out.append('δ=%g: ΔE %+.4f±%.4f, перескоки %.4f, Δ‖[,]‖² %+.3f±%.3f, Δнезамк. %+.4f' % (dl, m[0], s[0], m[1], m[2], s[2], m[3]))
    print('%-20s %s   %.0f с' % (nm, ' | '.join(out), time.time() - T0), flush=True)
def fit(sel, j):
    A = np.array([[r[j], r[2]] for r in rows if sel(r)]); k = (A[:, 0] @ A[:, 1]) / (A[:, 0] @ A[:, 0]); return k, np.corrcoef(A[:, 0], A[:, 1])[0, 1], (A[:, 1] - k * A[:, 0]).std(), A[:, 1].std()
acr = lambda r: r[0].startswith('поперёк') and 'постоянный' not in r[0]
for j, nm in ((3, 'перескоки'), (4, 'Δ‖[D_x, D_тонк]‖²'), (5, 'Δнезамкнутых')):
    k, cc, res, sp_ = fit(acr, j); print('поперёк: ΔE ≈ k·(%s): k = %.4f, корреляция %.3f, остаток %.4f при разбросе %.4f' % (nm, k, cc, res, sp_))
k_h = fit(acr, 3)[0]
for r in rows:
    if r[0].startswith('вдоль') or 'постоянный' in r[0]: print('  %s δ = %g: перескоки %.4f, ΔE %+.4f, «трение» k·перескоки %+.4f' % (r[0], r[1], r[3], r[2], k_h * r[3]))
print('подшипник: готово   %.0f с' % (time.time() - T0))
