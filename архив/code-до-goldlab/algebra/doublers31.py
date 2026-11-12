"""Блок Д, шаг Д2: оператор первого порядка (Дирак) из порядка на решётке счёта — есть ли удвоители (журнал `track31-doc` §34).
Вопрос (23 окт.): кинетика 3+1 — точный импульс решётки (Фурье, §9) — выбрана, а не выведена. Что даёт сам порядок?
 1. Оператор порядка «общее будущее в слое» Q (`slice_build`) — на узлах счёта (тот же срез, что у `dirac31`). Читаем его ядро K(d) по сдвигу d между узлами
    (только внутренние узлы, пары в обе стороны — ядро симметрично): насколько оно локально.
 2. Его символ L(p) = Σ_d K(d)(1 − cos p·d) (норма — L ≈ p² у нуля): есть ли нули кроме p = 0 (скалярные удвоители) — сравнение с точным p² и с соседским 2Σ(1 − cos p).
 3. Первый порядок из того же ядра: s_i(p) = Σ_d K(d) d_i sin(p·d) / Σ_d K(d) d_i² (s ≈ p у нуля), Дирак D = α·s(p). Где нули |s(p)| в зоне — это лёгкие частицы.
    Теорема (Нильсен — Ниномия, здесь — в одну строку): s(p) нечётна и периодична ⇒ в 8 точках p_c ∈ {0, π}³ (−p_c ≡ p_c) s(p_c) = −s(p_c) = 0. Обойти можно
    только разрывом (точный импульс рвётся на краю зоны) — то есть нелокальностью.
 4. Нелокальность точного импульса: прыжок производной Фурье на n узлов ~ (−1)ⁿ⁺¹/n — против ядра порядка.
 5. Скорость частиц в углах (наклон s у угла) — релятивистские ли удвоители (у наивной решётки скорость в углах = 1).
Переменные: QKEY = Q (слой T) или Q_1.5 (ближайшие слои кристалла — самый тонкий оператор), QT — какие тонкие слои посчитать."""
import os, sys, math, time, itertools, numpy as np
os.environ.setdefault('KEEPQ', '1')
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.instruments31 import slice_build, count_sites

def kernel(B, site, a, R, dmax=int(os.environ.get('DMAX', '6')), edge=2.5):
    Q = np.array(B[os.environ.get('QKEY', 'Q')], float); rs = Q.sum(1); Qn = Q / np.sqrt(np.outer(rs, rs))
    inner = np.nonzero(np.linalg.norm(site, axis=1) * a < R - edge)[0]; acc = {}; cnt = {}
    Si = site[inner]; idx = {tuple(v): i for i, v in enumerate(site)}
    for d in itertools.product(range(-dmax, dmax + 1), repeat=3):
        js = [idx.get(tuple(v)) for v in Si + np.array(d)]; ok = [(i, j) for i, j in zip(inner, js) if j is not None]
        if ok: acc[d] = float(np.mean([Qn[i, j] for i, j in ok])); cnt[d] = len(ok)
    return acc, cnt, len(inner)

if __name__ == '__main__':
    T0 = time.time(); rho = float(os.environ.get('RHO', '1')); h = float(os.environ.get('HH', '12')); R = float(os.environ.get('RR', '7.5')); T = float(os.environ.get('TS', '3'))
    B = slice_build(rho, h, R, T, os.environ.get('CACHE', '')); site, a = count_sites(B); n = len(site)
    inner_mask = np.linalg.norm(site, axis=1) * a < R - 2.5; set_inner = set(np.nonzero(inner_mask)[0].tolist())
    K, C, ni = kernel(B, site, a, R)
    K = {d: 0.5 * (v + K.get(tuple(-x for x in d), v)) for d, v in K.items()}            # симметризация (пары i внутри, j — любой)
    print('срез из порядка (ρ = %g, R = %g, слой T = %g): узлов счёта %d (внутренних %d), ā = %.3f   %.0f с' % (rho, R, T, n, ni, a, time.time() - T0), flush=True)
    # 1. локальность ядра
    shells = {}
    for d, v in K.items():
        r2 = sum(x * x for x in d); shells.setdefault(r2, []).append(v)
    K0 = K[(0, 0, 0)]; tot = sum(abs(v) for d, v in K.items() if d != (0, 0, 0))
    far = sum(abs(v) for d, v in K.items() if max(map(abs, d)) >= 3)
    print('1. ядро оператора порядка K(d) на узлах счёта (среднее по парам; K(0) = %.4f): ' % K0 + '; '.join('|d|² = %d: %.4f' % (r2, np.mean(v)) for r2, v in sorted(shells.items()) if 0 < r2 <= 12), flush=True)
    print('   доля веса на сдвигах |d|∞ ≥ 3: %.3f (ядро локально: «общее будущее» в слое T достаёт на ~2T)' % (far / tot), flush=True)
    sym = max(abs(K[d] - K[tuple(-x for x in d)]) for d in K); print('   симметрия K(d) = K(−d): до %.1e' % sym, flush=True)
    Ds = np.array([d for d in K if d != (0, 0, 0)], float); Kw = np.array([K[tuple(int(x) for x in d)] for d in Ds])
    L_ = lambda P: (Kw[None, :] * (1 - np.cos(P @ Ds.T))).sum(1)
    c2 = (Kw * Ds[:, 0] ** 2).sum() / 2                                             # L ≈ c2·p² у нуля
    Lsym = lambda P: L_(P) / c2
    # 2. скалярный символ
    pts = {'X (π,0,0)': (math.pi, 0, 0), 'M (π,π,0)': (math.pi, math.pi, 0), 'R (π,π,π)': (math.pi, math.pi, math.pi)}
    print('2. скалярный символ L(p) из порядка (норма L ≈ p² у нуля): ' + '; '.join('%s: %.2f (точный p² %.2f; соседский 2Σ(1−cos) %.2f)' % (nm, Lsym(np.array([v]))[0], sum(x * x for x in v), 2 * sum(1 - math.cos(x) for x in v)) for nm, v in pts.items()), flush=True)
    g = np.linspace(-math.pi, math.pi, 33)[:-1]; P = np.stack(np.meshgrid(g, g, g, indexing='ij'), -1).reshape(-1, 3); Lg = Lsym(P); far0 = np.linalg.norm(P, axis=1) > 0.5
    print('   наименьшее L вдали от нуля (|p| > 0.5): %.3f — скалярных удвоителей %s' % (Lg[far0].min(), 'нет' if Lg[far0].min() > 0.2 else 'есть'), flush=True)
    ax = np.linspace(0.25, math.pi, 12); Pax = np.c_[ax, 0 * ax, 0 * ax]; La = Lsym(Pax)
    print('   разрешение: L/p² вдоль оси при p = %s: %s' % (' '.join('%.2f' % v for v in ax[::2]), ' '.join('%.2f' % v for v in (La / ax ** 2)[::2])), flush=True)
    # 3. первый порядок из того же ядра
    norm = (Kw * Ds[:, 0] ** 2).sum()
    S_ = lambda P: np.stack([(Kw[None, :] * Ds[None, :, i] * np.sin(P @ Ds.T)).sum(1) / norm for i in range(3)], -1)
    corners = np.array(list(itertools.product((0, math.pi), repeat=3)))
    sc = np.linalg.norm(S_(corners), axis=1)
    print('3. первый порядок из ядра порядка s(p) (s ≈ p у нуля): |s| в 8 углах зоны {0, π}³ — %s (теорема: нечётное и периодичное обязано обнулиться)' % ' '.join('%.0e' % v for v in sc), flush=True)
    sa = np.linalg.norm(S_(Pax), axis=1); print('   |s(p)| вдоль оси при тех же p: %s; наибольшее %.3f при p = %.2f (дальше — спад к нулю в углу)' % (' '.join('%.2f' % v for v in sa[::2]), sa.max(), ax[np.argmax(sa)]), flush=True)
    # скорость лёгких частиц в углах: s ≈ J·(p − p_c); у наивной решётки |J| = 1 по всем осям (как в нуле) — удвоители релятивистские
    def jac(pc): return np.array([(S_(np.array([pc + 1e-4 * np.eye(3)[j]])) - S_(np.array([pc - 1e-4 * np.eye(3)[j]])))[0] / 2e-4 for j in range(3)])
    J0 = np.diag(jac(np.zeros(3))).mean(); vpi = abs(jac(np.array([math.pi, 0, 0]))[0, 0]) / J0; v0x = abs(jac(np.array([math.pi, 0, 0]))[1, 1]) / J0
    print('   скорость частицы в углу (π, 0, 0) в долях скорости в нуле: по оси с импульсом π — %.3f, по осям с 0 — %.3f (у наивной соседской решётки обе = 1)' % (vpi, v0x), flush=True)
    # 6. Д2б: первый порядок из самой инцидентности F «узел среза → событие следующего слоя» (без сглаживания Q = F·Fᵀ)
    fk = os.environ.get('FKEY')
    if fk and fk in B:
        mats = {'F': lambda: np.array(B[fk], float), 'L': lambda: np.array(B['L' + fk[1:]], float), 'P': lambda: np.array(B['P' + fk[1:]], float),
                'FP': lambda: np.c_[np.array(B[fk], float), np.array(B['P' + fk[1:]], float)]}             # будущий слой, прошлый, оба сразу (события разных слоёв — разные столбцы)
        F = mats[os.environ.get('LAYERS', 'F')](); deg = F.sum(0); ev = np.nonzero(deg > 0)[0]; F = F[:, ev]; deg = deg[ev]
        xe = (F.T @ site) / deg[:, None]                                            # место события слоя — среднее узлов счёта, с которыми оно связано (из порядка)
        rows, cols = np.nonzero(F); Wv = site[rows] - xe[cols]                      # ориентированная связь: вектор от события слоя к узлу
        G = [np.zeros(F.shape) for _ in range(3)]
        for i in range(3): G[i][rows, cols] = Wv[:, i]
        idx = {tuple(v): k for k, v in enumerate(site)}; nn = len(site)
        def shift(e):
            S = np.zeros((nn, nn))
            for k, v in enumerate(site):
                j_ = idx.get(tuple(v + e))
                if j_ is not None: S[k, j_] = 1
            return S
        Nb = [(shift(np.eye(3, dtype=int)[i]) - shift(-np.eye(3, dtype=int)[i])) / 2 for i in range(3)]   # эталон тем же прибором: соседская разность на тех же узлах
        sig = [np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]]), np.array([[1, 0], [0, -1]], complex)]
        sw = float(os.environ.get('SW', '4')); cents = [np.zeros(3)] + [2.0 * v for v in np.r_[np.eye(3), -np.eye(3)]]
        def ray(ops, p, c0, transpose):                                              # отношение Рэлея: волновой пакет g·e^{ip·a}; D² ≥ 0 точно, разрешение ~1/σ
            gg = np.exp(-((site - c0) ** 2).sum(1) / (2 * sw ** 2)); v = gg * np.exp(1j * site @ p); u = [(O.T if transpose else O) @ v for O in ops]
            A = sum(sig[i] @ sig[j] * (np.conj(u[i]) @ u[j]) for i in range(3) for j in range(3)) / (np.conj(v) @ v); return np.linalg.eigvalsh(0.5 * (A + A.conj().T))[0]
        def m2(ops, tr):
            e = lambda p: np.mean([ray(ops, p, c0, tr) for c0 in cents]); e0 = e(np.zeros(3)); c = (e(np.array([0.3, 0, 0])) - e0) / 0.09
            return lambda p: (e(np.asarray(p, float)) - e0) / c
        mF, mN = m2(G, True), m2(Nb, False)
        print('6. Д2б [слои: %s]: ориентированная инцидентность (узел ↔ событие соседнего слоя; место события — среднее его узлов): первый порядок без сглаживания; ' % os.environ.get('LAYERS', 'F') +
              'прибор — волновой пакет на узлах (σ = %g, %d положений), масса² = подъём E² над нулём в единицах p² (у нуля E² = p²)' % (sw, len(cents)), flush=True)
        print('   вдоль оси p = 0.8 / 1.6 / 2.4: F %s; соседская %s' % (' '.join('%.3f' % mF((q, 0, 0)) for q in (0.8, 1.6, 2.4)), ' '.join('%.3f' % mN((q, 0, 0)) for q in (0.8, 1.6, 2.4))), flush=True)
        cm = {''.join('π' if x > 1 else '0' for x in pc): (mF(pc), mN(pc)) for pc in corners[1:]}
        print('   масса² в углах (F / соседская): ' + '; '.join('%s: %.3f / %.3f' % (k, a_, b_) for k, (a_, b_) in cm.items()), flush=True)
        kk = {1: ['00π', '0π0', 'π00'], 2: ['0ππ', 'π0π', 'ππ0'], 3: ['πππ']}
        print('   по числу компонент π (среднее масса² F, разброс): ' + '; '.join('k = %d: %.3f (%.3f)' % (k, np.mean([cm[c][0] for c in v]), np.std([cm[c][0] for c in v])) for k, v in kk.items())
              + '; наименьшая масса угла m = %.2f/ā (соседская — 0: удвоители безмассовы)' % math.sqrt(min(v[0] for v in cm.values())), flush=True)
    # 7. устойчивость Д2б: какие события слоя связывать с узлом — ближайший слой или толстый; все отношения или только связи порядка
    if fk and all(k in B for k in ('L_1.5', 'L_3.0', 'F_3.0')):
        print('7. варианты слоя (тот же прибор: масса² угла (π,0,0) и скорость² у угла вдоль оси с π, в долях скорости в нуле):', flush=True)
        for key, nm in (('F_1.5', 'ближайший слой, все отношения'), ('L_1.5', 'ближайший слой, только связи'), ('F_3.0', 'слой T = 3, все отношения'), ('L_3.0', 'слой T = 3, только связи')):
            F = np.array(B[key], float); deg = F.sum(0); ev = np.nonzero(deg > 0)[0]; F = F[:, ev]; deg = deg[ev]
            xe = (F.T @ site) / deg[:, None]; rows, cols = np.nonzero(F); Wv = site[rows] - xe[cols]; G = [np.zeros(F.shape) for _ in range(3)]
            for i in range(3): G[i][rows, cols] = Wv[:, i]
            e = lambda p: np.mean([ray(G, np.asarray(p, float), c0, True) for c0 in cents]); e0 = e((0, 0, 0)); c = (e((0.4, 0, 0)) - e0) / 0.16; ec = e((math.pi, 0, 0))
            print('   %s (%.1f на узел): масса² %.3f; скорость² у угла %.3f' % (nm, F.sum(1).mean() if False else np.array(B[key]).sum(1).mean(), (ec - e0) / c, (e((math.pi - 0.4, 0, 0)) - ec) / 0.16 / c), flush=True)
    # 4. нелокальность точного импульса
    N = 64; pp = 2 * math.pi * np.fft.fftfreq(N); hop = np.real(np.fft.ifft(1j * pp)); hh = [abs(hop[k]) for k in (1, 2, 4, 8, 16)]
    print('4. точный импульс (производная Фурье, период %d): прыжок на n узлов |h(n)| = %s при n = 1, 2, 4, 8, 16 (~1/n); ядро порядка на |d| = 4: %.1e от соседского'
          % (N, ' '.join('%.3f' % v for v in hh), abs(np.mean(shells.get(16, [0]))) / abs(np.mean(shells[1]))), flush=True)
    print('== итог: оператор порядка локален, но мягок на масштабе шага (разрешение |p| ≲ 1/ā); первый порядок из него обнуляется во всех 8 углах {0, π}³ (теорема), '
          'но частицы в углах медленные по осям с π (%.2f от скорости в нуле) — не релятивистские; точный импульс убирает углы ценой прыжков ~1/n   %.0f с' % (vpi, time.time() - T0), flush=True)
