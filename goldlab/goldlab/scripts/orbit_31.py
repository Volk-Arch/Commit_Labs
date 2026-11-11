"""Орбиты поворота: из алгебры и из динамики тонкого оператора — проверка правила §382–383 («масса читается от зерна, которое наводят моды цветовой орбиты поворота»).
Восемь компонент тонкого спинора — базис битов трёх цветовых плоскостей (как в `adcolor_31`): 000 и 111 — бесцветные (лептон, пара вакуума), остальные шесть — цветные.
(1) Алгебра. Поворот T = Γ_c₁Γ_c₂Γ_c₃ (по одной Γ из каждой плоскости) переводит компоненту x в дополнение x̄. Цвет SU(3) ⊂ SU(4) = Spin(6): генераторы a_j†a_k (a_j — понижение
    бита j), SU(4) — все iΓ_aΓ_b/2. Орбиты компонент под {T, SU(3)} и {T, SU(4)}; для сравнения — под одиночными Γ_a, которыми действует сам оператор башни.
(2) Динамика. Мир 5917 меток, оператор §192 H = Σ_a Γ_a ⊗ iD_a; на нитях — случайные связи SU(3) (слабые и по мере Хаара) и SU(4). Зонд — состояние на одной метке в одной
    компоненте; его вес по восьми компонентам по шагам эволюции e^{−iHt} и в среднем по времени. ВЫБОР: связь U между метками нити вставлена симметрично, блок i·D·½(Γ_a U + U Γ_a)
    (Γ_a с вращениями тонкой тени не коммутирует, иначе оператор не эрмитов); между несоседними метками нити — произведение связей.
(3) Зерно по динамическим орбитам: тот же прибор, что `adcolor_31` (чтение 2 §361), но доля компонент k берётся из (2): k = (число участия зонда)/8, число участия = 1/Σp².
    При орбитах §383 (2 и 6 компонент поровну) это даёт 1.234.
(4) То же со связями SU(4) — мир выше ступени вакуума.
(5) Что разводит орбиты: тот же счёт с добавкой Δ·(a₁†a₂†a₃† + э.с.) — пара вакуума, инвариант SU(3), ломающий SU(4) (ВЫБОР вида члена); скан по Δ.
Запуск: python orbit_31.py   [QUICK=1 — по одной конфигурации связей, короче по времени; NOGPU=1; NCONF=3 TMAX=20]"""
import os, sys, math, time, numpy as np, scipy.linalg as la, scipy.sparse as sp, scipy.sparse.linalg
from scipy.special import jv
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
from worldgen31 import gammas
T0 = time.time(); QUICK = bool(os.environ.get('QUICK')); NCONF = int(os.environ.get('NCONF', '1' if QUICK else '3')); TMAX = float(os.environ.get('TMAX', '10' if QUICK else '20'))
G, _ = gammas(6); G = [np.array(g, complex) for g in G]; I8 = np.eye(8); NAMES = ['%d%d%d' % (s >> 2 & 1, s >> 1 & 1, s & 1) for s in range(8)]; LEP = [0, 7]; QRK = [1, 2, 3, 4, 5, 6]; C3 = [4, 2, 1]; C3B = [3, 5, 6]
A = [(G[2 * j] + 1j * G[2 * j + 1]) / 2 for j in range(3)]; Nn = [a.conj().T @ a for a in A]                 # a_j понижает бит плоскости j; a_j†a_j — сам бит
assert all(np.allclose(np.diag(Nn[j]).real, [(s >> (2 - j)) & 1 for s in range(8)]) and np.allclose(Nn[j], np.diag(np.diag(Nn[j]))) for j in range(3)), 'базис спинора — не базис битов'
E = lambda j, k: A[j].conj().T @ A[k]
TR = G[0] @ G[2] @ G[4]                                                                                      # поворот: по одной Γ из каждой плоскости (выбор Γ₁Γ₃Γ₅ даёт те же орбиты)
SU3 = [E(j, k) + E(k, j) for j in range(3) for k in range(j + 1, 3)] + [-1j * (E(j, k) - E(k, j)) for j in range(3) for k in range(j + 1, 3)] + [Nn[0] - Nn[1], (Nn[0] + Nn[1] - 2 * Nn[2]) / math.sqrt(3)]
SU4 = [1j * G[a] @ G[b] / 2 for a in range(6) for b in range(a + 1, 6)]
VAC = A[0].conj().T @ A[1].conj().T @ A[2].conj().T; VAC = VAC + VAC.conj().T                                  # пара вакуума: a₁†a₂†a₃† + э.с. — инвариант SU(3), связывает 000 ↔ 111, ломает SU(4)
def comp_orbits(ops):
    """орбиты компонент: две компоненты в одной орбите, если их связывает матричный элемент какой-нибудь из операций"""
    adj = np.eye(8, dtype=bool)
    for o in ops: adj |= (np.abs(o) > 1e-9) | (np.abs(o.T) > 1e-9)
    lab = -np.ones(8, int); k = 0
    for s in range(8):
        if lab[s] >= 0: continue
        st = [s]; lab[s] = k
        while st:
            x = st.pop()
            for y in np.nonzero(adj[x])[0]:
                if lab[y] < 0: lab[y] = k; st.append(int(y))
        k += 1
    return [[NAMES[s] for s in range(8) if lab[s] == q] for q in range(k)]
def pieces(ops):
    """размерности неприводимых инвариантных подпространств: коммутант набора и кратности собственных значений его случайного эрмитова элемента"""
    M = np.vstack([np.kron(I8, o) - np.kron(o.T, I8) for o in ops] + [np.kron(I8, o.conj().T) - np.kron(o.conj(), I8) for o in ops]); _, s, vh = np.linalg.svd(M)
    null = vh[(s > 1e-9).sum():].conj(); rng = np.random.default_rng(1); X = sum((rng.normal() + 1j * rng.normal()) * v.reshape(8, 8, order='F') for v in null); ev = np.linalg.eigvalsh(X + X.conj().T)
    cuts = np.nonzero(np.diff(ev) > 1e-7)[0]; return len(null), sorted(np.diff(np.r_[0, cuts + 1, 8]).tolist())
fmt = lambda orb: ' + '.join('{%s}' % ', '.join(o) for o in orb)

if __name__ == '__main__':
    try:
        if os.environ.get('NOGPU'): raise ImportError
        import cupy as xp, cupyx.scipy.sparse as xsp; xp.zeros(1).sum(); GPU = True
    except Exception:
        xp = np; xsp = sp; GPU = False
    asnp = (lambda a: xp.asnumpy(a)) if GPU else (lambda a: a)
    # (1) алгебра
    print('(1) алгебра на восьми компонентах (биты трёх цветовых плоскостей): T = Γ₁Γ₃Γ₅-типа переводит x → x̄: %s; T² = %+.0f' % (', '.join('%s→%s' % (NAMES[s], NAMES[int(np.argmax(np.abs(TR[:, s])))]) for s in range(8)), np.real((TR @ TR)[0, 0])))
    in4 = max(np.abs(g - sum(np.trace(h.conj().T @ g) / np.trace(h.conj().T @ h) * h for h in SU4)).max() for g in SU3)       # остаток генератора SU(3) вне алгебры SU(4)
    print('   генераторы цвета SU(3) — восемь комбинаций a_j†a_k (лежат в алгебре SU(4) = Spin(6) до %.0e); у компонент число поднятых битов 0 / 1 / 2 / 3 — это 1 / 3 / 3̄ / 1' % in4)
    res1 = {}
    for nm, ops in (('{T, SU(3)}', [TR] + SU3), ('{T, SU(4)}', [TR] + SU4), ('SU(3) без поворота', SU3), ('SU(4) без поворота', SU4), ('один поворот T', [TR]), ('одиночные Γ_a — так действует сам оператор башни', G)):
        orb = comp_orbits(ops); dc, pc = pieces(ops); res1[nm] = orb
        print('   орбиты компонент под %-48s %s; размерности: %s; неприводимые куски: %s' % (nm + ':', fmt(orb), ' + '.join(str(len(o)) for o in orb), ' + '.join(map(str, pc))), flush=True)
    ok1 = sorted(len(o) for o in res1['{T, SU(3)}']) == [2, 6] and sorted(len(o) for o in res1['{T, SU(4)}']) == [8]
    print('   ожидание §383 — 6 + 2 под {T, SU(3)} и 8 под {T, SU(4)}: %s' % ('✓' if ok1 else '✗'))
    # (2) динамика: мир 5917 меток, оператор §192, связи на нитях
    from k10_31 import thin_set
    r, c, cp, I, w = thin_set(0.24); n = len(I); m = len(c); key = {tuple(v): i for i, v in enumerate(I)}; N = 8 * n; threads = []
    for a in range(6):
        seen = set()
        for i, v in enumerate(I):
            if i in seen: continue
            ch = [key[t] for t in (tuple(list(v[:a]) + [s] + list(v[a + 1:])) for s in range(m)) if t in key]; ch = sorted(ch, key=lambda q: c[I[q][a]]); seen.update(ch)
            if len(ch) > 1: threads.append((a, ch))
    bi, bj = np.meshgrid(np.arange(8), np.arange(8), indexing='ij')
    def build(link=None, rng=None, kap=0.0):
        """оператор §192 со связями на нитях (link(rng) — случайный элемент группы 8 × 8; None — без связей); kap — добавка Δ·(пара вакуума) на каждой метке"""
        R, C, V = [], [], []
        for a, ch in threads:
            L = len(ch); lk = [link(rng) for _ in range(L - 1)] if link else None
            for x in range(L):
                U = I8
                for z in range(x + 1, L):
                    if lk is not None: U = U @ lk[z - 1]
                    blk = 1j * (-1) ** (x - z) / (x - z) * (G[a] if lk is None else 0.5 * (G[a] @ U + U @ G[a])); p, q = ch[x], ch[z]
                    R += [p * 8 + bi, q * 8 + bi]; C += [q * 8 + bj, p * 8 + bj]; V += [blk, blk.conj().T]
        H = sp.coo_matrix((np.concatenate([v.ravel() for v in V]), (np.concatenate([x.ravel() for x in R]), np.concatenate([x.ravel() for x in C]))), shape=(N, N)).tocsr()
        return H + kap * sp.kron(sp.identity(n), sp.csr_matrix(VAC)).tocsr() if kap else H
    def su3(eps):
        def f(rng):
            g = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
            if eps is None: q, rr = np.linalg.qr(g); q = q * (np.diag(rr) / np.abs(np.diag(rr))).conj(); q = q / np.linalg.det(q) ** (1 / 3); h = -1j * la.logm(q)
            else: h = eps * (g + g.conj().T) / 2
            h = (h + h.conj().T) / 2; h = h - np.trace(h) / 3 * np.eye(3); return la.expm(1j * sum(h[j, k] * E(j, k) for j in range(3) for k in range(3)))
        return f
    def su4(eps):
        def f(rng):
            g = rng.normal(size=(6, 6))
            if eps is None:
                q, rr = np.linalg.qr(g); q = q * np.sign(np.diag(rr))
                if np.linalg.det(q) < 0: q[:, 0] = -q[:, 0]
                Aa = np.real(la.logm(q))
            else: Aa = eps * g
            Aa = (Aa - Aa.T) / 2; return la.expm(0.25 * sum(Aa[i, j] * G[i] @ G[j] for i in range(6) for j in range(6) if i != j))
        return f
    def evolve(H, V0, times):
        """e^{−iHt}·V0 на всех times разом (многочлены Чебышёва); возвращает веса по компонентам [время, компонента, зонд]"""
        emax = 1.05 * float(np.abs(sp.linalg.eigsh(H, k=1, which='LM', return_eigenvectors=False, tol=1e-3)[0])); Hs = xsp.csr_matrix(H / emax); K = int(emax * times[-1] + 40)
        t0 = xp.asarray(V0); t1 = Hs @ t0; out = [None] * len(times); ck = lambda k, t: (2 - (k == 0)) * (-1j) ** k * jv(k, emax * t)
        acc = xp.zeros((len(times),) + V0.shape, complex); tt = xp.asarray(np.array([[ck(k, t) for t in times] for k in range(K + 1)]))
        for k in range(K + 1):
            acc += tt[k][:, None, None] * t0[None]; t0, t1 = t1, 2 * (Hs @ t1) - t0
        return asnp((xp.abs(acc) ** 2).reshape(len(times), n, 8, V0.shape[1]).sum(1)), emax
    i0 = int(np.argmax(w)); i1 = int(np.argsort(w)[n // 2]); labs = [i0, i1]                                 # зонды: метка наибольшего веса (y = 0) и метка с медианным весом
    V0 = np.zeros((N, 8 * len(labs)), complex)
    for li, lb in enumerate(labs):
        for s in range(8): V0[lb * 8 + s, li * 8 + s] = 1
    times = np.linspace(0, TMAX, int(2 * TMAX) + 1); late = times >= TMAX / 2
    print('(2) мир %d меток (точек на оси %d; нитей с прыжками %d), оператор §192; зонды — метки y = %s и y = %s, все восемь компонент; эволюция e^{−iHt} до t = %g (|λ| до 6.0); счёт — %s   %.0f с'
          % (n, m, len(threads), np.round(c[I[i0]], 3).tolist(), np.round(c[I[i1]], 3).tolist(), TMAX, 'видеокарта (CuPy)' if GPU else 'numpy', time.time() - T0), flush=True)
    part = lambda p: 1 / (p ** 2).sum(); res2 = {}
    cases = [('без связей', None, 1, 0.0), ('связи SU(3), слабые (углы ~0.3)', su3(0.3), NCONF, 0.0), ('связи SU(3) по мере Хаара', su3(None), NCONF, 0.0), ('связи SU(4), слабые (углы ~0.3)', su4(0.3), NCONF, 0.0), ('связи SU(4) по мере Хаара', su4(None), NCONF, 0.0)]
    cases += [('SU(3) по Хаару + пара вакуума Δ = %g' % k_, su3(None), NCONF, k_) for k_ in ((3.0, 30.0) if QUICK else (0.3, 1.0, 3.0, 10.0, 30.0, 100.0))] + [('SU(4) по Хаару + пара вакуума Δ = 30', su4(None), NCONF, 30.0), ('без связей + пара вакуума Δ = 30', None, 1, 30.0)]
    for nm, link, nc, kap in cases:
        Pm = np.zeros((8, 8)); Pt = np.zeros((len(times), 8, 8)); herm = 0.0
        for q in range(nc):
            H = build(link, np.random.default_rng(100 + q), kap); herm = max(herm, float(abs(H - H.conj().T).max())); Wt, emax = evolve(H, V0, times)        # Wt[время, компонента, зонд]
            Wt = Wt.reshape(len(times), 8, len(labs), 8).mean(2); Pt += Wt / nc; Pm += Wt[late].mean(0) / nc
        res2[nm] = Pm; pl, pq = Pm[:, 0], Pm[:, 4]                                               # зонд 000 (лептон) и зонд 100 (кварк): веса по компонентам
        print('   %s (конфигураций %d; неэрмитовость %.0e; норма %.6f):' % (nm, nc, herm, Pt[-1].sum(0).mean()), flush=True)
        for lab_, p in (('лептон 000', pl), ('кварк 100 ', pq)):
            print('      зонд %s — в среднем по времени t > %g: %s | на своей компоненте %.3f, на {000, 111} %.3f, на 3 %.3f, на 3̄ %.3f; число участия %.2f'
                  % (lab_, TMAX / 2, ' '.join('%s %.3f' % (NAMES[s], p[s]) for s in range(8)), p[0 if lab_.startswith('лептон') else 4], p[LEP].sum(), p[C3].sum(), p[C3B].sum(), part(p)), flush=True)
        if nm == 'без связей' or nm.endswith('Хаара'):
            ts = [1, 2, 4, len(times) - 1]; print('      по шагам, зонд 000: ' + '; '.join('t = %.1f: 000 %.3f, 3 %.3f, 3̄ %.3f, 111 %.3f' % (times[i], Pt[i][0, 0], Pt[i][C3, 0].sum(), Pt[i][C3B, 0].sum(), Pt[i][7, 0]) for i in ts), flush=True)
            print('      по шагам, зонд 100: ' + '; '.join('t = %.1f: 000 %.3f, 100 %.3f, остальные из 3 %.3f, 3̄ %.3f, 111 %.3f' % (times[i], Pt[i][0, 4], Pt[i][4, 4], Pt[i][[2, 1], 4].sum(), Pt[i][C3B, 4].sum(), Pt[i][7, 4]) for i in ts), flush=True)
    # (3), (4) зерно по динамическим орбитам: прибор adcolor_31 (чтение 2 §361), доля компонент k = число участия / 8
    src = open(os.path.join(_D, 'adcolor_31.py'), encoding='utf-8').read().split('# доли компонент')[0]; ns = {'__file__': os.path.join(_D, 'adcolor_31.py'), '__name__': 'adcolor_head'}
    import io, contextlib
    with contextlib.redirect_stdout(io.StringIO()): exec(compile(src, 'adcolor_31.py', 'exec'), ns)
    grain, Pall, M0 = ns['grain'], ns['P'], ns['M0']; Mk = lambda k: grain(Pall, k, k)[3]; ideal = Mk(2 / 8) / Mk(6 / 8)
    print('(3) зерно по орбитам (прибор `adcolor_31`, чтение 2 §361; все моды — %.4e ГэВ): орбиты §383 руками, k = 2/8 и 6/8 — бесцветное/цветное = %.4f (опыт: лептон/кварк 1.235 ± 0.009)' % (M0, ideal), flush=True)
    for nm in res2:
        pl, pq = res2[nm][:, 0], res2[nm][:, 4]; kl, kq = part(pl) / 8, part(pq) / 8; hl, hq = (pl >= pl.max() / 2).sum() / 8, (pq >= pq.max() / 2).sum() / 8
        rat = Mk(kl) / Mk(kq); rat2 = Mk(hl) / Mk(hq)
        print('   %-34s число участия лептона %.2f, кварка %.2f ⇒ зерно лептона/кварка = %.4f %s; ВЫБОР другого счёта компонент (вес не меньше половины наибольшего: %d и %d) ⇒ %.4f'
              % (nm + ':', 8 * kl, 8 * kq, rat, '✓' if abs(rat - 1.235) < 2 * 0.009 else '✗ (%.0f σ)' % (abs(rat - 1.235) / 0.009), round(8 * hl), round(8 * hq), rat2), flush=True)
    print('(4) связи SU(4) — мир выше ступени вакуума: см. строки «связи SU(4)» выше (ожидание §383 — общая орбита, отношение около 1)')
    print('(5) что разводит орбиты: строки «+ пара вакуума Δ» — в оператор добавлен член Δ·(a₁†a₂†a₃† + э.с.) на каждой метке (ВЫБОР вида члена: инвариант SU(3), ломает SU(4), связывает 000 ↔ 111); Δ — в единицах уровней башни (|λ| до 6.0)')
    print('орбиты поворота: готово   %.0f с' % (time.time() - T0))
