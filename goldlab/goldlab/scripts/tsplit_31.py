"""Цена перекоса = цена кручения? Точное разложение энергии моря (журнал `track31-doc` §224). H = Σ_i Γ_i ⊗ A_i, A_i = iD_i ⇒ H² = 1 ⊗ Σ_i A_i² + Σ_{i<j} Γ_iΓ_j ⊗ [A_i, A_j].
Если бы производные коммутировали, |H| = 1 ⊗ √(Σ A_i²). Поэтому E = −½ tr|H| делится без подгонки:
  E_своб = −½ tr(1 ⊗ √(Σ A_i²)) — энергия «как будто квадратики замыкаются» (только длины нитей и густота),
  E_круч = E − E_своб — вся цена незамыкания (коммутаторы [A_x, A_a] и [A_1, A_2]).
Модель 1 + 2 (`hops_31`, те же 24 куска и сдвиги). Вопрос: цена перекоса поперёк — это ΔE_круч, а «вдоль» и общий сдвиг дают ΔE_круч ≈ 0?
Попутно — какая часть ΔE_круч от толстого × тонкого, а какая от тонкого × тонкого (то же разложение без толстых нитей)."""
import os, sys, time, numpy as np, scipy.linalg as la
_D = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(_D, 'torsion_31.py'), encoding='utf-8').read(); src = src[:src.index("NENS = int(")]
g = {'__file__': os.path.join(_D, 'torsion_31.py'), '__name__': 'tors'}; exec(compile(src, 'torsion_31.py', 'exec'), g)
world, torsion, nl, y2, tid, types, I, c, L = g['world'], g['torsion'], g['nl'], g['y2'], g['tid'], g['types'], g['I'], g['c'], g['L']
sinc_thread, s1, s2, s3 = g['sinc_thread'], g['s1'], g['s2'], g['s3']
T0 = time.time()
def split(pres):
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
    X, B1, B2 = M(Dx), M(D1), M(D2)
    def E_full(mats, gam):
        H = sum(np.kron(1j * m_, g_) for m_, g_ in zip(mats, gam)); H = (H + H.conj().T) / 2; return -0.5 * np.abs(la.eigvalsh(H)).sum() / N
    def E_free(mats):
        S = sum(m_.T @ m_ for m_ in mats); S = (S + S.T) / 2; return -np.sqrt(np.clip(la.eigvalsh(S), 0, None)).sum() / N   # −½·tr(1₂ ⊗ √S), A = iD ⇒ A² = DᵀD
    E = E_full((X, B1, B2), (s1, s2, s3)); Ef = E_free((X, B1, B2))
    Et = E_full((B1, B2), (s2, s3)); Etf = E_free((B1, B2))                                  # только тонкие нити (тонкое × тонкое)
    return E, E - Ef, Et - Etf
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
    xs, pres = world(x0, lambda xs: np.zeros((len(xs), nl))); base.append(split(pres))
b = np.mean(base, 0)
print('δ = 0: E %.4f = E_своб %.4f + E_круч %.4f (из них тонкое × тонкое в точках %.4f)   %.0f с' % (b[0], b[0] - b[1], b[1], b[2], time.time() - T0), flush=True)
rows = []
for nm, mk in profs:
    out = []
    for dl in DS:
        r_ = []
        for x0, bb in zip(X0, base):
            xs, pres = world(x0, mk(dl, x0)); e = split(pres); r_.append((e[0] - bb[0], e[1] - bb[1], e[2] - bb[2]))
        r_ = np.array(r_); m = r_.mean(0); s = r_.std(0) / np.sqrt(len(r_)); rows.append((nm, dl, *m))
        out.append('δ=%g: ΔE %+.4f, ΔE_круч %+.4f±%.4f (тонк.×тонк. %+.4f), ΔE_своб %+.4f' % (dl, m[0], m[1], s[1], m[2], m[0] - m[1]))
    print('%-20s %s   %.0f с' % (nm, ' | '.join(out), time.time() - T0), flush=True)
A = np.array([[r[3], r[2]] for r in rows if r[0].startswith('поперёк') and 'постоянный' not in r[0]])
print('поперёк: доля цены, которую несёт кручение ΔE_круч/ΔE — среднее %.2f, разброс %.2f; корреляция %.3f' % ((A[:, 0] / A[:, 1]).mean(), (A[:, 0] / A[:, 1]).std(), np.corrcoef(A[:, 0], A[:, 1])[0, 1]))
print('разложение: готово   %.0f с' % (time.time() - T0))
