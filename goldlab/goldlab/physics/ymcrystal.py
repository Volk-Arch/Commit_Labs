"""YM-САМОДЕЙСТВИЕ НА ГРАФЕ КРИСТАЛЛА — переиспользуемое ядро (§753, из ymgeom31 §746): динамическое калибровочное поле
живёт по своим уравнениям (действие Вильсона на причинных ромбах), тепловая баня Кабиббо—Маринари. Для встраивания в марш движка:
поле на связях генерируется самодействием, марш проводит цветные частицы в этом поле (не фиксированный фон).
  граф: связи = ближние причинные соседи (rules31.links), ПЛАКЕТ = ПРИЧИННЫЙ РОМБ x≺u,v≺y (петля x→u→y→v→x);
  действие S = β Σ_ромб (1 − ⅓ Re tr U_□), β из геометрии (§746); скобки = произведение трёх остальных связей ромба;
  цвета графа конфликтов (две связи одного ромба не обновляются вместе); контроль Σtr(U·A)=4Σtr U_□ + калибровочная инвариантность.
Поле Uu[e]∈SU(3) на связи e (early[e]≺late[e]). Запуск ядра: python -m goldlab.physics.ymcrystal."""
import numpy as np
from numba import njit
from goldlab.physics.ym import _cm_link, _dag, ym_reunit


@njit(cache=True)
def _scatter_add(A, tgt, v):
    """быстрый scatter-accumulate A[tgt[k]] += v[k] (замена медленного np.add.at, §795): последовательно, без гонок."""
    for k in range(tgt.shape[0]):
        t = tgt[k]
        for i in range(3):
            for j in range(3):
                A[t, i, j] += v[k, i, j]


def crystal_graph(X, rho):
    """граф кристалла + причинные ромбы + цвета конфликтов + скобки (структура ymgeom31)."""
    from goldlab.world import rules31 as R
    n = len(X); ptr, lk = R.links(X, rho)
    E = len(lk); late = np.repeat(np.arange(n), np.diff(ptr)); early = lk
    eidx = {(int(a), int(b)): e for e, (a, b) in enumerate(zip(early, late))}
    past = [set(lk[ptr[x]:ptr[x + 1]].tolist()) for x in range(n)]
    dia = []
    for y in range(n):
        P = sorted(past[y])
        for i in range(len(P)):
            for j in range(i + 1, len(P)):
                for x in past[P[i]] & past[P[j]]:
                    dia.append((eidx[(x, P[i])], eidx[(P[i], y)], eidx[(P[j], y)], eidx[(x, P[j])]))
    D = np.array(dia, np.int64) if dia else np.zeros((0, 4), np.int64)
    nbr = [set() for _ in range(E)]
    for q in D:
        for a in q:
            for b in q:
                if a != b: nbr[a].add(b)
    color = np.full(E, -1); used = [set() for _ in range(E)]
    for e in range(E):
        c = 0
        while c in used[e]: c += 1
        color[e] = c
        for b in nbr[e]: used[b].add(c)
    ncol = int(color.max()) + 1 if E else 0
    terms = [(D[:, p], *[D[:, q] for q in range(4) if q != p]) for p in range(4)]
    byc = []
    for c in range(ncol):
        tgt_c = np.flatnonzero(color == c); loc = np.full(E, -1); loc[tgt_c] = np.arange(len(tgt_c))
        pats = []
        for p, (tgt, a, b, d) in enumerate(terms):
            keep = color[tgt] == c
            pats.append((loc[tgt[keep]], a[keep], b[keep], d[keep]))
        byc.append((tgt_c, pats))
    return dict(n=n, E=E, ptr=ptr, lk=lk, early=early, late=late, D=D, color=color, ncol=ncol, terms=terms, byc=byc)


def _staples_pat(Uu, pats, ntgt):
    A = np.zeros((ntgt, 3, 3), complex)
    for p, (tgt, a, b, d) in enumerate(pats):
        if not len(tgt): continue
        if p == 0:   v = Uu[a] @ _dag(Uu[b]) @ _dag(Uu[d])
        elif p == 1: v = _dag(Uu[b]) @ _dag(Uu[d]) @ Uu[a]
        elif p == 2: v = _dag(Uu[b]) @ _dag(Uu[a]) @ Uu[d]
        else:        v = Uu[d] @ _dag(Uu[b]) @ _dag(Uu[a])
        _scatter_add(A, tgt, v)   # numba scatter вместо np.add.at (§795, быстро на больших ромбах)
    return A


def heatbath(g, beta, nsweep=80, seed=7):
    """динамическое поле Uu[e]∈SU(3) из самодействия (тепловая баня по цветам конфликтов). β=0 → случайные связи."""
    E = g['E']; rng = np.random.default_rng(seed)
    Uu = np.broadcast_to(np.eye(3, dtype=complex), (E, 3, 3)).copy()
    if beta == 0 or g['ncol'] == 0:
        return ym_reunit(rng.normal(size=(E, 3, 3)) + 1j * rng.normal(size=(E, 3, 3)))
    for it in range(nsweep):
        for c in range(g['ncol']):
            tgt_c = g['byc'][c][0]
            Uu[tgt_c] = _cm_link(Uu[tgt_c], _staples_pat(Uu, g['byc'][c][1], len(tgt_c)), beta, rng)
        if (it + 1) % 20 == 0: Uu = ym_reunit(Uu)
    return Uu


def plaquette(Uu, D):
    if not len(D): return np.zeros(0)
    P = Uu[D[:, 0]] @ Uu[D[:, 1]] @ _dag(Uu[D[:, 2]]) @ _dag(Uu[D[:, 3]])
    return np.trace(P, axis1=-2, axis2=-1).real / 3


def fermion_M(g, Uu, m):
    """ФЕРМИОННЫЙ ОПЕРАТОР МОРЯ на причинном графе кристалла (§784): D[U] — ковариантный хоппинг ½·U по связи
    (early→late) минус эрмитово сопряжение (D антиэрмитов), M=m+D → det M=Π(m²+λ²)>0 (знак-проблемы нет).
    ОБРАТНАЯ РЕАКЦИЯ моря: det M[U] весит глюонный ансамбль (перевзвешивание ⟨O⟩_dyn=⟨O·detM⟩/⟨detM⟩) или даёт силу (HMC).
    Кристалл-нативный аналог staggered det M (sea_det31 — решёточный эталон), граф из порядка, не решётка."""
    n = g['n']; dim = n * 3
    D = np.zeros((dim, dim), complex)
    for e in range(g['E']):
        a, b = g['early'][e], g['late'][e]
        blk = 0.5 * Uu[e]
        D[3 * b:3 * b + 3, 3 * a:3 * a + 3] += blk
        D[3 * a:3 * a + 3, 3 * b:3 * b + 3] -= blk.conj().T
    return m * np.eye(dim) + D


def beta_from_geometry(rhos=0.24):
    """β SU(3) из тени кристалла (§97/§553, §746): α⁻¹_тонк=⟨y′²⟩/(4ℓ_P²), β=1.5α⁻¹/π."""
    import math
    from goldlab.instruments import unit as U
    s = U.stats(rhos); conv = (U.X_UNIT / s['a4']) ** 2
    ai = s['y2'] * conv / 4
    return 1.5 * ai / math.pi, ai, s['ratio']


def sea_metropolis(g, beta, m, nup=400, seed=3, kick=0.3, nsweep=60):
    """ДИНАМИЧЕСКОЕ МОРЕ на кристалле точным det-Metropolis (§786/§787, переиспользуемый модуль). Ансамбль SU(3)-связей
    весится фермионным det M[U] (fermion_M): предложение связи expm(kick·ah)∈SU(3) (ah бесследовый антиэрмитов, след×I §787)
    принимается с min(1, exp(−ΔS_g)·detM_new/detM_old). БЕЗ фермионной силы и без проблемы перекрытия (в отличие от
    перевзвешивания ESS→1). Рабочий метод малого/среднего мира; очень большие миры — HMC (sea_hmc, сила исправлена §787).
    Возвращает (Uu, diag): динамический ансамбль + плакет квенч/динам/сдвиг/принятие."""
    from scipy.linalg import expm
    rng = np.random.default_rng(seed); I3 = np.eye(3)
    U = heatbath(g, beta, nsweep=nsweep, seed=0)
    Pq = float(plaquette(U, g['D']).mean())
    def Sg(Uu): return beta * float(np.sum(1 - plaquette(Uu, g['D'])))
    def ld(Uu): return float(np.linalg.slogdet(fermion_M(g, Uu, m))[1])
    cur_sg = Sg(U); cur_ld = ld(U); acc = 0; Ps = []
    for it in range(nup):
        e = int(rng.integers(g['E']))
        km = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
        ah = 0.5 * (km - km.conj().T); ah -= (np.trace(ah) / 3) * I3   # след×I: бесследовый su(3), expm∈SU(3) (§787)
        Un = U.copy(); Un[e] = expm(kick * ah) @ U[e]
        nsg = Sg(Un); nld = ld(Un)
        if np.log(rng.random()) < -(nsg - cur_sg) + (nld - cur_ld):
            U = Un; cur_sg = nsg; cur_ld = nld; acc += 1
        if it >= nup // 4 and it % 10 == 0: Ps.append(float(plaquette(U, g['D']).mean()))
    Pd = float(np.mean(Ps)) if Ps else float(plaquette(U, g['D']).mean())
    return U, dict(Pq=Pq, Pd=Pd, dP=Pd - Pq, acc=acc / nup)


def static_potential(g, Uu, X, nline_min_frac=0.6, npair=20000, seed=2):
    """СТАТИЧЕСКИЙ ПОТЕНЦИАЛ V(R) на кристалле с ЗАСЕЛЁННЫМИ цветовыми источниками (§790, перенос метода ym31 §18).
    Две времениподобные линии Вильсона (причинные цепи вверх от статических источников) на пространственном разносе R;
    коррелятор ⟨TrL1·TrL2*⟩/9 ~ exp(−V(R)·T), V_eff=−ln⟨коррелятор⟩/T. Источники заселяются в мир: нужен ЦИЛИНДР
    (постоянное сечение) — ромб сужается кверху, длинные линии только у оси. Конфайнмент при МАЛЫХ β (у кристалла
    ромбов ~1000/событие — своя нормировка связи; β=2 ещё ⟨P⟩≈0.98, тренд V(R) при β≈0.5). Точность σ — multihit/
    multilevel (§25: 200%→23%), здесь тренд. Возвращает (R_mid, V_eff, N_пар, n_источников)."""
    n = g['n']; t = X[:, 0]; Hspan = t.max() - t.min()
    out = [[] for _ in range(n)]
    for e, (a, b) in enumerate(zip(g['early'], g['late'])): out[a].append((b, e))
    def up_line(a):
        cur = a; W = np.eye(3, dtype=complex); base = X[a, 1:]; steps = 0
        while out[cur] and steps < n:
            d, e = max(out[cur], key=lambda be: t[be[0]] - 0.3 * np.linalg.norm(X[be[0], 1:] - base))
            W = W @ Uu[e]; cur = d; steps += 1
        return np.trace(W), t[cur] - t[a]
    tmin = t.min(); bottom = np.flatnonzero(t < tmin + 1.0)
    lines = []; heights = []; pos = []
    for a in bottom:
        tr, h = up_line(int(a))
        if h > Hspan * nline_min_frac:
            lines.append(tr); heights.append(h); pos.append(X[a, 1:])
    lines = np.array(lines); pos = np.array(pos)
    if len(lines) < 10: return np.zeros(0), np.zeros(0), np.zeros(0), 0
    T = float(np.mean(heights)); rng = np.random.default_rng(seed)
    Rs = []; corr = []
    for _ in range(npair):
        i, j = rng.integers(len(lines), size=2)
        if i == j: continue
        Rs.append(np.linalg.norm(pos[i] - pos[j])); corr.append((lines[i] * lines[j].conj()).real / 9)
    Rs = np.array(Rs); corr = np.array(corr)
    Rmid = []; V = []; N = []
    for lo, hi in [(0, 1), (1, 2), (2, 3), (3, 4), (4, 6), (6, 9)]:
        sel = (Rs >= lo) & (Rs < hi)
        if sel.sum() >= 20:
            mc = float(corr[sel].mean())
            Rmid.append(0.5 * (lo + hi)); V.append(-np.log(max(abs(mc), 1e-6)) / T); N.append(int(sel.sum()))
    return np.array(Rmid), np.array(V), np.array(N), len(lines)


def multihit_links(g, Uu, beta, nhit=10, seed=0):
    """MULTIHIT на кристалле (§790, перенос ym_multihit §25/Паризи—Петронцио—Рапуано): каждая связь заменена средним
    по своему условному распределению (скобки из остальных связей ФИКСИрованы), nhit шагов _cm_link от текущего,
    среднее. Для времениподобных линий на разносе R≥2 (не общие связи) ⟨W⟩ не меняется, шум падает — позволяет читать
    струну на умеренном мире без огромного heatbath. Возвращает усреднённые связи (не унитарные — прибор чтения)."""
    from goldlab.physics.ym import _cm_link
    if nhit <= 0: return Uu.copy()
    rng = np.random.default_rng(seed); E = g['E']
    A = np.zeros((E, 3, 3), complex)
    for c in range(g['ncol']):
        tgt_c, pats = g['byc'][c]
        A[tgt_c] = _staples_pat(Uu, pats, len(tgt_c))
    Uu2 = Uu.copy(); S = np.zeros_like(Uu)
    for _ in range(nhit):
        Uu2 = _cm_link(Uu2, A, beta, rng); S += Uu2
    return S / nhit
