"""Поток в петле поворота (журнал `track31-doc` §268; мысль: поворот — маленькая петля цепочки; если сквозь неё идёт внутренний поток, петля набирает фазу ∝ заряду, §265).
(1) Прогулка уголками 1+1 (как `qwalk_31`): поворот на событии j с фазой α_j (монета [[c, −i s e^{iα}], [−i s e^{−iα}, c]]). Фаза не снимается калибровкой, если она меняется
    от события к событию. Проверка закона m ≈ θ·p·|⟨e^{iα}⟩_глуб| — масса = угол × частота × «согласованность фаз» поворотов.
(2) Если поток постоянный — фаза у всех поворотов одна, |⟨e^{iα}⟩| = 1, массы не меняются (и отношения сортов одинаковы во всех поколениях — ✗ по §264). Чтобы фаза разводила
    поколения, поток должен расти от центра окна: Φ = c·(|x′|² + |y′|²)/R² (простейший профиль: ноль в центре, c на ободе). Тогда у тяжёлого поколения (большое окно) фазы
    разбегаются и масса падает сильнее всего — первая ступень мягчает, у заряженных сильнее. Счёт 4 + 6 первого порядка (как `sortangle_31`: вес семейства на оболочках
    глубоких 10D-точек, правило Джонстона), когерентно с фазой e^{iqΦ}; заряд q сорта — гиперзаряд правого партнёра (u 2/3, d 1/3, e 1 по модулю) или B − L (u, d 1/3, e 1)."""
import os, sys, time, numpy as np, scipy.sparse as sp, scipy.linalg as la
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D); T0 = time.time()
TAU = (1 + 5 ** 0.5) / 2
def walk_op(theta, alpha):
    L = len(theta); c, s = np.cos(theta), np.sin(theta); rows, cols, vals = [], [], []
    for j in range(L):
        jp, jm = (j + 1) % L, (j - 1) % L
        rows += [jp, jp, L + jm, L + jm]; cols += [j, L + j, j, L + j]; vals += [c[j], -1j * s[j] * np.exp(1j * alpha[j]), -1j * s[j] * np.exp(-1j * alpha[j]), c[j]]
    return sp.csr_matrix((vals, (rows, cols)), shape=(2 * L, 2 * L)).toarray()
def gap(theta, alpha): return float(np.abs(np.angle(np.linalg.eigvals(walk_op(theta, alpha)))).min())
L = 1000; j = np.arange(L); frac = (j * TAU) % 1.0; th = 0.3; p = 0.3; deep = frac < p
print('(1) прогулка: θ = %.1f, окно p = %.1f; фаза поворота α_j = c·(внутренняя координата события)², координата {jτ}/p ∈ [0, 1)' % (th, p))
for cc in (0.0, 1.0, 2.0, 3.0, 5.0):
    al = cc * (frac / p) ** 2; coh = abs(np.exp(1j * al[deep]).mean()); g = gap(np.where(deep, th, 0.0), al)
    print('   c = %.1f: масса %.4f; θ·p·|⟨e^{iα}⟩| = %.4f; отношение %.3f   %.0f с' % (cc, g, th * p * coh, g / (th * p * coh), time.time() - T0), flush=True)
# (2) 4 + 6
from k10_31 import thin_set_r, r_of_rho
R0 = r_of_rho(0.24); R2 = R0 * R0; WK = os.path.join(_D, '..', '..', 'work')
_, c, cp, I, _ = thin_set_r(R0, k=6, rax=R0); y2 = (cp[I] ** 2).sum(1)
sh = np.array(sorted(set(np.round(y2, 9)))); NW = len(sh); shell = np.array([list(sh).index(v) for v in np.round(y2, 9)])
Wf = np.zeros((NW, NW))
for w in range(NW):
    P = np.load(os.path.join(WK, 'transport_w%02d_N1.npz' % w))['P']; Wf[w] = [(np.abs(P[shell == s]) ** 2).sum() / 8 for s in range(NW)]
def world_of(rb2): return max([i for i in range(NW) if sh[i] < rb2], default=-1)
nr = 3000; rr = (np.arange(nr) + 0.5) / nr * R0; WW = [world_of(R2 - r * r) for r in rr]
def ladder(qc, D=4, K=3):
    out = []
    for k in range(K):
        rk2 = R2 * TAU ** (-2 * k); tot = 0j
        for r, w in zip(rr, WW):
            t = rk2 - r * r
            if w < 0 or t <= 0: continue
            m = sh[:w + 1] < t; ph = np.exp(1j * qc * (r * r + sh[:w + 1][m]) / R2)
            tot += r ** (D - 1) * (Wf[w, :w + 1][m] * ph).sum()
        out.append(abs(tot))
    return np.array(out)
base = ladder(0.0)
print('(2) 4 + 6, правило Джонстона, фаза e^{iqΦ}, Φ = c·(|x′|² + |y′|²)/R²: без фазы 1 : %.2e : %.2e (шаги ×%.0f, ×%.0f)' % (base[1] / base[0], base[2] / base[0], base[0] / base[1], base[1] / base[2]))
print('   q·c | подавление поколений 3, 2, 1 (к без фазы) | шаги ×, ×')
tab = {}
for qc in (0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0):
    a = ladder(qc); tab[qc] = a; s_ = a / base
    print('   %4.1f | %.3f %.3f %.3f | ×%.0f, ×%.0f' % (qc, *s_, a[0] / a[1], a[1] / a[2]), flush=True)
print('   большие фазы (быстрые колебания по окну):')
for qc in (20.0, 50.0, 80.0, 200.0):
    a = ladder(qc); s_ = a / base
    print('   %5.0f | %.3f %.3f %.3f | ×%.0f, ×%.0f' % (qc, *s_, a[0] / a[1], a[1] / a[2]), flush=True)
EXP = {'верх': (136, 588), 'низ': (45, 20), 'лептон': (17, 207)}
print('(3) одно c на все сорта, заряды фиксированы; лучшее c по первым ступеням (лог-ошибка):')
for nm, Q in (('гиперзаряд правого партнёра', {'верх': 2 / 3, 'низ': 1 / 3, 'лептон': 1.0}), ('B − L', {'верх': 1 / 3, 'низ': 1 / 3, 'лептон': 1.0})):
    best = None
    for cc in np.linspace(0.2, 15, 75):
        st = {s_: (lambda a: (a[0] / a[1], a[1] / a[2]))(ladder(Q[s_] * cc)) for s_ in Q}
        err = sum(abs(np.log(st[s_][0] / EXP[s_][0])) for s_ in Q)
        if best is None or err < best[0]: best = (err, cc, st)
    err, cc, st = best
    print('   %s: c = %.2f — %s' % (nm, cc, '; '.join('%s ×%.0f, ×%.0f (опыт ×%d, ×%d)' % (s_, st[s_][0], st[s_][1], *EXP[s_]) for s_ in Q)), flush=True)
print('поток в петле: готово   %.0f с' % (time.time() - T0))
