"""YM-САМОДЕЙСТВИЕ НА ГРАФЕ КРИСТАЛЛА — переиспользуемое ядро (§753, из ymgeom31 §746): динамическое калибровочное поле
живёт по своим уравнениям (действие Вильсона на причинных ромбах), тепловая баня Кабиббо—Маринари. Для встраивания в марш движка:
поле на связях генерируется самодействием, марш проводит цветные частицы в этом поле (не фиксированный фон).
  граф: связи = ближние причинные соседи (rules31.links), ПЛАКЕТ = ПРИЧИННЫЙ РОМБ x≺u,v≺y (петля x→u→y→v→x);
  действие S = β Σ_ромб (1 − ⅓ Re tr U_□), β из геометрии (§746); скобки = произведение трёх остальных связей ромба;
  цвета графа конфликтов (две связи одного ромба не обновляются вместе); контроль Σtr(U·A)=4Σtr U_□ + калибровочная инвариантность.
Поле Uu[e]∈SU(3) на связи e (early[e]≺late[e]). Запуск ядра: python -m goldlab.physics.ymcrystal."""
import numpy as np
from goldlab.physics.ym import _cm_link, _dag, ym_reunit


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
        np.add.at(A, tgt, v)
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
