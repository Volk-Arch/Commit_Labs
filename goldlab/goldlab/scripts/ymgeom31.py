"""YM ИЗ ГЕОМЕТРИИ: β из тени кристалла (§97 + выведенная единица) + ДИНАМИКА НА СВЯЗЯХ КРИСТАЛЛА (§746, A6/C3).
Две половины связи динамики YM с геометрией (группа цвета уже из нормального расслоения — §744 ymself31):
  1. β НЕ руками: редукция Эйнштейна—Гильберта 1/g² = ⟨|K|²⟩/(16πG) (§97), для SU(4)⊂SO(6) ⟨|K|²⟩ = ⟨y′²⟩ (средний квадрат
     одной тонкой координаты тени) ⇒ α⁻¹_тонк = ⟨y′²⟩/(4ℓ_P²). ⟨y′²⟩ и шаг ā₄ — из окна кристалла (instruments.unit.stats),
     ℓ_P — из выведенной единицы ā₄/ℓ_P = π√2 (§553, счёт поворотов). β = 2N_c/g² = 1.5·α⁻¹/π для SU(3).
     Отношение α_тонк/α_толст = ⟨x′²⟩/⟨y′²⟩ — тоже из окна (§97). Ни одного опытного числа.
  2. Динамика на графе кристалла (не гиперкуб): связи = ближние причинные соседи (rules31.links), ПЛАКЕТ = ПРИЧИННЫЙ РОМБ
     x ≺ u,v ≺ y (четыре связи, замкнутая петля x→u→y→v→x). Действие Вильсона S = β Σ_ромб (1 − ⅓ Re tr U_□),
     тепловая баня Кабиббо—Маринари (physics/ym._cm_link) по цветам графа конфликтов связей (две связи одного ромба не обновляются вместе).
     Прибор: ⟨P⟩ = среднее ⅓Re tr U_□ по ромбам + разбивка по временному размаху ромба (тенденция закона площади).
Контроль: β=0 → связи случайны, ⟨P⟩≈0; унитарность/дет=1 сохраняются. Запуск: HH=4 RR=2 NSWEEP=80 python ymgeom31.py."""
import os as _os, sys as _sys, time, math
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import numpy as np
from goldlab.instruments import unit as U
from goldlab.world import rules31 as R, regions as Wd
from goldlab.physics.ym import _cm_link, _dag, ym_reunit

T0 = time.time()
# ---------- 1. β из геометрии ----------
RHOS = float(_os.environ.get('RHOS', '0.24'))
s = U.stats(RHOS); conv = (U.X_UNIT / s['a4']) ** 2                      # кристалл.ед.² → ℓ_P² (ā₄/ℓ_P = π√2)
ai_thin = s['y2'] * conv / 4; ai_thick = s['x2'] * conv / 4
beta_geom = 1.5 * ai_thin / math.pi
print('ymgeom31 β из геометрии (ρ*=%g): ⟨x′²⟩=%.4f ⟨y′²⟩=%.4f отношение=%.4f (α_тонк/α_толст, §97); ā₄=%.4f кристалл.ед. = π√2 ℓ_P ⇒ α⁻¹_тонк=%.2f α⁻¹_толст=%.2f ⇒ β_SU(3)=%.2f (не HAND 5.7)   %.0f с' % (
    RHOS, s['x2'], s['y2'], s['ratio'], s['a4'], ai_thin, ai_thick, beta_geom, time.time() - T0), flush=True)
from goldlab.physics import sm_running as SM
a_sm = SM.run(SM.A0, 0, math.log(SM.MP / SM.MZ), SM.bSM, SM.BSM)[2]
MR, Mst, xst = SM.ps_chain(SM.PS_SETS['D'])   # бег С ПОЛЯМИ КРИСТАЛЛА (Пати–Салам вариант D, §873), не только СМ
print('ymgeom31 сверка с бегом с полями кристалла PS-D (§873, шаг КК M=%.2e, M_R=%.2e): α₄⁻¹ на шаге=%.2f против геометрии тени %.2f (согласие %.1f%%); бег только СМ дал бы %.2f (~%.0f%% — артефакт без полей ломки PS, §872/§873); β=5.7 ↔ α⁻¹=%.2f — укрупнённый масштаб чтения, не шаг кристалла' % (
    Mst, MR, xst[0], ai_thin, 100 * abs(xst[0] - ai_thin) / xst[0], a_sm, 100 * abs(a_sm - ai_thin) / ai_thin, 5.7 * math.pi / 1.5), flush=True)

# ---------- 2. граф кристалла и причинные ромбы ----------
rho = float(_os.environ.get('RHO', '1')); H = float(_os.environ.get('HH', '4')); RR = float(_os.environ.get('RR', '2'))
X = Wd.make_world(rho, H, RR); n = len(X); t = X[:, 0]
ptr, lk = R.links(X, rho)
E = len(lk); late = np.repeat(np.arange(n), np.diff(ptr)); early = lk      # связь e: early[e] ≺ late[e]
eidx = {(int(a), int(b)): e for e, (a, b) in enumerate(zip(early, late))}
past = [set(lk[ptr[x]:ptr[x + 1]].tolist()) for x in range(n)]
dia = []
for y in range(n):
    P = sorted(past[y])
    for i in range(len(P)):
        u = P[i]
        for j in range(i + 1, len(P)):
            v = P[j]
            for x in past[u] & past[v]:
                dia.append((eidx[(x, u)], eidx[(u, y)], eidx[(v, y)], eidx[(x, v)]))
D = np.array(dia, np.int64); nd = len(D)
span = t[late[D[:, 1]]] - t[early[D[:, 0]]]
print('ymgeom31 граф кристалла: N=%d связей=%d ромбов=%d (размах %.2f…%.2f)   %.0f с' % (n, E, nd, span.min(), span.max(), time.time() - T0), flush=True)

# ---------- 3. цвета связей (два связи одного ромба — разные цвета) + скобки ----------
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
ncol = int(color.max()) + 1
print('ymgeom31 цветов связей=%d (сред. связей на цвет %.1f)' % (ncol, E / ncol), flush=True)
# скобки: для каждой позиции ромба — вклад в A целевой связи (произведение трёх остальных)
terms = []
for p in range(4):
    tgt = D[:, p]; o = [D[:, q] for q in range(4) if q != p]
    terms.append((tgt, o[0], o[1], o[2]))
byc = []
for c in range(ncol):
    tgt_c = np.flatnonzero(color == c); loc = np.full(E, -1); loc[tgt_c] = np.arange(len(tgt_c))
    pats = []
    for p, (tgt, a, b, d) in enumerate(terms):
        keep = color[tgt] == c
        pats.append((loc[tgt[keep]], a[keep], b[keep], d[keep]))
    byc.append((tgt_c, pats))

def staples(Uu, c):
    tgt_c, pats = byc[c]; A = np.zeros((len(tgt_c), 3, 3), complex)
    for p, (tgt, a, b, d) in enumerate(pats):
        if not len(tgt): continue
        # A для целевой связи = произведение трёх остальных петельных связей в порядке обхода (ромб x→u→y→v→x)
        if p == 0:   v = Uu[a] @ _dag(Uu[b]) @ _dag(Uu[d])          # A0 = L1 L2† L3†
        elif p == 1: v = _dag(Uu[b]) @ _dag(Uu[d]) @ Uu[a]          # A1 = L2† L3† L0
        elif p == 2: v = _dag(Uu[b]) @ _dag(Uu[a]) @ Uu[d]          # A2 = L1† L0† L3
        else:        v = Uu[d] @ _dag(Uu[b]) @ _dag(Uu[a])          # A3 = L2 L1† L0†
        np.add.at(A, tgt, v)
    return A

def all_staples(Uu):
    A = np.zeros((E, 3, 3), complex)
    for p, (tgt, a, b, d) in enumerate(terms):
        if p == 0:   v = Uu[a] @ _dag(Uu[b]) @ _dag(Uu[d])
        elif p == 1: v = _dag(Uu[b]) @ _dag(Uu[d]) @ Uu[a]
        elif p == 2: v = _dag(Uu[b]) @ _dag(Uu[a]) @ Uu[d]
        else:        v = Uu[d] @ _dag(Uu[b]) @ _dag(Uu[a])
        np.add.at(A, tgt, v)
    return A

def plaquette(Uu):
    P = Uu[D[:, 0]] @ Uu[D[:, 1]] @ _dag(Uu[D[:, 2]]) @ _dag(Uu[D[:, 3]])
    return np.trace(P, axis1=-2, axis2=-1).real / 3

# площадь ромба: R — пространственное разнесение средних событий u,v; T — размах по времени; площадь ≈ R·T
xd = early[D[:, 0]]; ud = late[D[:, 0]]; yd = late[D[:, 1]]; vd = early[D[:, 2]]
Rsp = np.linalg.norm(X[ud, 1:] - X[vd, 1:], axis=1); Tsp = t[yd] - t[xd]
AREA = Rsp * Tsp

# контроль скобок: Σ_e Re tr(U_e A_e) = 4 Σ_ромб Re tr U_□ (каждый ромб входит 4 раза) + калибровочная инвариантность
rng0 = np.random.default_rng(3)
Ur = ym_reunit(rng0.normal(size=(E, 3, 3)) + 1j * rng0.normal(size=(E, 3, 3)))
lhs = float(np.einsum('eij,eji->', Ur, all_staples(Ur)).real)
rhs = float(4 * np.trace(Ur[D[:, 0]] @ Ur[D[:, 1]] @ _dag(Ur[D[:, 2]]) @ _dag(Ur[D[:, 3]]), axis1=-2, axis2=-1).real.sum())
g = ym_reunit(rng0.normal(size=(n, 3, 3)) + 1j * rng0.normal(size=(n, 3, 3)))
Ui = np.broadcast_to(np.eye(3, dtype=complex), (E, 3, 3)).copy()
Ug = g[early] @ Ui @ _dag(g[late])                                          # U(x→y) → g(x) U g(y)†
print('ymgeom31 контроль скобок: Σtr(U·A)=%.4f = 4Σtr U_□=%.4f (отн. расхождение %.1e); калибровочная инвариантность ⟨P⟩(U=I)=%.6f → %.6f' % (
    lhs, rhs, abs(lhs - rhs) / max(abs(rhs), 1e-12), plaquette(Ui).mean(), plaquette(Ug).mean()), flush=True)

def run(beta, nsweep, seed=7):
    rng = np.random.default_rng(seed)
    Uu = np.broadcast_to(np.eye(3, dtype=complex), (E, 3, 3)).copy()
    if beta == 0:
        return ym_reunit(rng.normal(size=(E, 3, 3)) + 1j * rng.normal(size=(E, 3, 3)))   # β=0: связи случайны, проходы не нужны
    for it in range(nsweep):
        for c in range(ncol):
            tgt_c = byc[c][0]
            Uu[tgt_c] = _cm_link(Uu[tgt_c], staples(Uu, c), beta, rng)
        if (it + 1) % 20 == 0: Uu = ym_reunit(Uu)
    return Uu

NS = int(_os.environ.get('NSWEEP', '80'))
betas = [float(x) for x in _os.environ.get('BETAS', '0,5.7,%g' % beta_geom).split(',')]
res = {}
for beta in betas:
    Uu = run(beta, NS); P = plaquette(Uu); res[beta] = P
    err = float(np.std(P) / math.sqrt(nd))
    unit_err = float(np.abs(np.einsum('eij,ejk->eik', Uu, _dag(Uu)) - np.eye(3)).max())
    print('ymgeom31 β=%.2f (%d проходов): ⟨P⟩=%.4f±%.4f  унитарность %.1e   %.0f с' % (beta, NS, P.mean(), err, unit_err, time.time() - T0), flush=True)
    ae = np.quantile(AREA, [0, .25, .5, .75, 1.0]); ab = np.clip(np.digitize(AREA, ae[1:-1]), 0, 3)
    rows = [(0.5 * (ae[b] + ae[b + 1]), float(P[ab == b].mean()), int((ab == b).sum())) for b in range(4) if (ab == b).any()]
    print('   по площади ромба R·T: ' + ' '.join('S=%.2f: ⟨P⟩=%.4f (%d)' % r for r in rows), flush=True)
    ok = [r for r in rows if r[1] > 0.02]
    if len(ok) >= 3:
        S = np.array([r[0] for r in ok]); Y = -np.log(np.array([r[1] for r in ok]))
        print('   наклон −ln⟨P⟩ по площади σ_eff=%.4f (кристалл.ед.⁻²; >0 — тенденция закона площади)' % np.polyfit(S, Y, 1)[0], flush=True)
if 0 in res and len(res) > 1:
    bg = betas[-1]
    print('ymgeom31 итог: β=0 ⟨P⟩=%.4f (случайные связи, цель 0); β=5.7 ⟨P⟩=%.4f; β ИЗ ГЕОМЕТРИИ=%.2f ⟨P⟩=%.4f — динамика YM на связях кристалла (плакет=причинный ромб) работает, β не назван руками; струна σ на графе кристалла (большие петли) — открыто A6/C3' % (
        res[0].mean(), res[5.7].mean() if 5.7 in res else float('nan'), beta_geom, res[bg].mean()), flush=True)
