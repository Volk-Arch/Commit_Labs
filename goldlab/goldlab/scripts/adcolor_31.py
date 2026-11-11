"""§361: зерно из наведённых α и G (§205, `ad_31`) отдельно по бесцветным и цветным модам башни — проверка варианта (А) §354 («кварк одет цветом, зерно лептонов 8.0·10¹⁷ против 6.5·10¹⁷»).
Расчёт тот же, что `ad_31` (оператор из порядка §192, метрология W, бег цепочки D, самосогласование α_инд(s) = α₄,бег(M(s)), склейка MUR = kk), но вклад каждой моды разложен по восьми
компонентам тонкого спинора. Базис γ-матриц (Жордан — Вигнер, `worldgen31.gammas`) — базис битов трёх цветовых плоскостей: компонента s = 4b₁ + 2b₂ + b₃; бесцветные (лептон, пара
вакуума) — 000 и 111, цветные (кварки) — остальные шесть (§304).
Вопрос: выходит ли у бесцветных мод зерно в ~1.24 раза выше.
Ожидание до счёта: отражение одной оси (y_a → −y_a вместе с Γ_aΓ₇ на спиноре) — точная симметрия оператора и окна; оно переворачивает бит своей плоскости. Значит, спектральный вес
у всех восьми компонент одинаков, и зерно «по компонентам» обязано совпасть точно.
Чтения «отдельно по группам» (это выборы, записаны как выборы): 1 — зерно «на компоненту» (вклад группы делится на её долю компонент, 2/8 и 6/8); 2 — «каждая группа сама»:
башня только из мод группы и в α, и в G; 3 — связь своя, тяготение общее; 4 — связь общая, тяготение своё. Склейка — MUR = kk (§205, «без ручки»); другие склейки — в строках устойчивости.
Запуск: python adcolor_31.py   [~4 мин первый раз (полный спектр 47 336 состояний); потом из work/adcolor_tower.npz — секунды]"""
import os, sys, math, time, numpy as np, scipy.linalg as la
from scipy.optimize import brentq
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
T0 = time.time(); AB = 0.178; SS = (0.12, 0.18, 0.25, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0, 2.8)
MV = np.array([0.4, 0.5, 0.8, 1, 1.5, 2, 3, 4, 6, 10]); PV = np.array([0.01510, 0.01141, 0.00683, 0.00495, 0.00259, 0.00154, 0.00067, 0.00035, 0.00012, 0.00003])   # таблицы 4D-регуляторов — как в ad_31
def piD(mu):
    mu = np.asarray(mu, float); lo = PV[0] + np.log(MV[0] / np.maximum(mu, 1e-9)) / (6 * math.pi ** 2)
    hi = np.exp(np.interp(np.minimum(mu, 10), MV, np.log(PV))) * np.where(mu > 10, (10 / np.maximum(mu, 1e-9)) ** 2, 1)
    return np.where(mu < MV[0], lo, hi)
MF = np.array([0.05, 0.5, 1, 1.5, 2, 3, 4, 6, 10]); CF = np.array([0.362, 0.2353, 0.1492, 0.1019, 0.0733, 0.0422, 0.0267, 0.0128, 0.0044])
def cfun(mu): mu = np.asarray(mu, float); return np.where(mu <= 10, np.exp(np.interp(mu, MF, np.log(CF))), CF[-1] * (10 / np.maximum(mu, 1e-9)) ** 2)
from k10_31 import thin_set
r, c, cp, I, w = thin_set(0.24); n = len(I); a_c = AB * (w.sum() / w.max()) ** 0.25
wk, cls = np.unique(np.round(w / w.max(), 10), return_inverse=True); al0 = a_c * (1 / wk) ** 0.25; ncl = len(wk)
import b7_31 as B7, b2_31 as B2
from fractions import Fraction as Fr
from k5b_31 import coeffs
MR, Mst, xst = B7.chain(B7.SETS['D'])
G_ = [('SU', 4), ('SU', 2), ('SU', 2)]; F_ = [(3, ['F', 'F', '1']), (3, ['F', '1', 'F'])]; S_ = [(Fr(1, 2), ['1', 'F', 'F'])] + [(1, B7.R[f]) for f in B7.SETS['D']]
bPS, BPS = coeffs(G_, F_, S_)
def a4run(M): return B2.run(np.array(xst), math.log(Mst / B2.MZ), math.log(M / B2.MZ), bPS, BPS)[0]
def aLrun(M): return B2.run(np.array(xst), math.log(Mst / B2.MZ), math.log(M / B2.MZ), bPS, BPS)[1]      # слабая связь того же бега
CACHE = os.path.join(_D, '..', '..', 'work', 'adcolor_tower.npz')
if os.path.exists(CACHE) and not os.environ.get('FRESH'):
    z_ = np.load(CACHE); lam, chi, P8 = z_['lam'], z_['chi'], z_['P8'].astype(float); d = 8
else:
    exec(open(os.path.join(_D, 'sec6_31.py'), encoding='utf-8').read().split('# нуль тройки')[0])
    key = {tuple(v): i for i, v in enumerate(I)}; Ds = []
    for a in range(6):
        rows, cols, vals = [], [], []; seen = set()
        for i, v in enumerate(I):
            if i in seen: continue
            ch = [key[tuple(list(v[:a]) + [s] + list(v[a + 1:]))] for s in range(len(c)) if tuple(list(v[:a]) + [s] + list(v[a + 1:])) in key]
            ch = sorted(ch, key=lambda q: c[I[q][a]]); seen.update(ch)
            for x, p in enumerate(ch):
                for z, q in enumerate(ch):
                    if x != z: rows.append(p); cols.append(q); vals.append((-1) ** (x - z) / (x - z))
        Ds.append(sp.csr_matrix((vals, (rows, cols)), shape=(n, n)))
    Hn = sum(sp.kron(1j * Ds[a], sp.csr_matrix(G[a])) for a in range(6)).tocsr(); Hn = (Hn + Hn.conj().T) / 2
    sig = [np.real(np.diag(1j * G[2 * j] @ G[2 * j + 1])) for j in range(3)]
    assert all(np.abs(1j * G[2 * j] @ G[2 * j + 1] - np.diag(sig[j])).max() < 1e-12 for j in range(3)), 'базис спинора — не базис битов'
    print('оператор из порядка: ненулевых %d; биты плоскостей диагональны (σ_j = iΓ₂ⱼΓ₂ⱼ₊₁ = ±1)   %.0f с' % (Hn.nnz, time.time() - T0), flush=True)
    Agg = sp.csr_matrix((np.ones(n), (cls, np.arange(n))), shape=(ncl, n)); lamL, PP, PL = [], [], []
    for kk, B in Bs.items():
        h = (B.conj().T @ (Hn @ B)).toarray(); g = (B.conj().T @ (G7 @ B)).toarray(); h = (h + h.conj().T) / 2
        e, Us = la.eigh(h); ch_ = np.real(np.einsum('ik,ij,jk->k', Us.conj(), g, Us))
        for c0 in range(0, Us.shape[1], 128):
            V = np.abs(B @ Us[:, c0:c0 + 128]) ** 2; V = V.reshape(n, d, -1)
            PP.append(np.stack([Agg @ V[:, q, :] for q in range(d)], axis=1)); lamL.append(np.abs(e[c0:c0 + 128])); PL.append(ch_[c0:c0 + 128])
    P8 = np.concatenate(PP, axis=2); lam = np.concatenate(lamL); chi = np.concatenate(PL)                      # P8[класс, компонента, мода]
    np.savez_compressed(CACHE, lam=lam, chi=chi, P8=P8, wk=wk)
    print('спектр: состояний %d   %.0f с' % (len(lam), time.time() - T0), flush=True)
P = P8.sum(1); nz = int((lam < 1e-8).sum()); LEP = [0, 7]; QRK = [1, 2, 3, 4, 5, 6]
print('башня: состояний %d, нулей %d; |λ|: медиана %.3f, max %.3f; Σ⟨Γ₇⟩ = %.1e; классов меток по весу %d' % (len(lam), nz, np.median(lam), lam.max(), chi.sum(), ncl))
ZERO = (lam < 1e-8)[None, :]; MURKK = (al0 / a_c)[:, None] * ZERO                                           # склейка MUR = kk, как в ad_31 по умолчанию (§205, «без ручки»)
def mk(mur=MURKK, pis=1.0, cs=1.0, run=a4run):
    """прибор: наведённые α⁻¹ и ā₄/ℓ_P от набора мод с весами W[класс, мода] и самосогласование α_инд(s) = α₄,бег(M(s)); ka, kg — множители вкладов в α и в G (выборы)"""
    def tower(s, W):
        al = s * al0; mu = lam[None, :] * al[:, None]; pi = pis * (W * piD(np.maximum(mu, mur))).sum(); g = cs * 0.5 * (W * cfun(mu) * (AB / al[:, None]) ** 2).sum()
        return math.pi / 4 * pi, math.sqrt(g)
    def grain(W, ka=1.0, kg=1.0):
        def f(s): a, rr = tower(s, W); return ka * a - run(B2.MP / (math.sqrt(kg) * rr * s * a_c / AB))
        ss = np.geomspace(0.03, 4.0, 28); sg = [f(s) for s in ss]
        for i in range(len(ss) - 1):
            if sg[i] * sg[i + 1] < 0:
                s = brentq(f, ss[i], ss[i + 1], xtol=1e-7); a, rr = tower(s, W); return s, ka * a, math.sqrt(kg) * rr, B2.MP / (math.sqrt(kg) * rr * s * a_c / AB)
        return None
    return tower, grain
tower, grain = mk(); s0, a0, r0, M0 = grain(P)
print('все моды (как ad_31): s* = %.4f, α⁻¹ = %.2f, ā₄/ℓ_P = %.3f, зерно %.4e ГэВ   [в §205: 0.708, 5.54, 6.5·10¹⁷]' % (s0, a0, r0, M0))
# доли компонент
tot = P8.sum((0, 2)); print('доля каждой из восьми компонент спинора в башне (ожидание 1/8): %s' % ' '.join('%.6f' % x for x in tot / tot.sum()))
zw = P8[:, :, lam < 1e-8].sum((0, 2)); print('нулевые моды (%d): вес по компонентам %s' % (nz, ' '.join('%.4f' % x for x in zw)))
o = np.argsort(lam); cum = np.cumsum(P8.sum(0)[:, o], axis=1); lv = np.r_[np.nonzero(np.diff(lam[o]) > 1e-7)[0], len(lam) - 1]      # накопленный вес по уровням (вырожденные — целиком)
dev = np.abs(cum[:, lv] / cum[:, lv].sum(0) - 1 / 8).max(); print('накопленный спектральный вес по %d различным уровням |λ|: наибольшее отклонение доли компоненты от 1/8 — %.1e' % (len(lv), dev))
dcl = max(np.abs(P8[q].sum(1) / P8[q].sum() - 1 / 8).max() for q in range(ncl)); print('то же по классам меток (вес компоненты в каждом классе): %.1e' % dcl)
Wl, Wq = P8[:, LEP, :].sum(1), P8[:, QRK, :].sum(1)
print('вклады в наведённые α⁻¹ и G⁻¹ (доля бесцветных мод; ожидание 0.25):')
for s in (0.25, 0.5, s0, 1.0, 2.0):
    (al_, gl_), (aa_, ga_) = tower(s, Wl), tower(s, P); print('   s = %.3f: α⁻¹ %.10f, G⁻¹ %.10f' % (s, al_ / aa_, (gl_ / ga_) ** 2))
print('чтение 1 — зерно «на компоненту» (вклад группы делится на её долю компонент, 2/8 и 6/8):')
M1l, M1q = grain(Wl, 4.0, 4.0)[3], grain(Wq, 4 / 3, 4 / 3)[3]
print('   бесцветные %.6e ГэВ, цветные %.6e ГэВ; отношение = %.8f; по каждой компоненте отдельно: %s' % (M1l, M1q, M1l / M1q, ' '.join('%.4e' % grain(P8[:, q, :], 8.0, 8.0)[3] for q in range(8))))
print('чтение 2 — «каждая группа сама»: башня только из мод группы и в α, и в G (как если бы мир состоял из одной группы):')
gl, gq = grain(Wl), grain(Wq)
print('   только бесцветные: s* = %.4f, α⁻¹ = %.2f, ā₄/ℓ_P = %.3f, зерно %.4e ГэВ (к общему ×%.4f)' % (gl + (gl[3] / M0,)))
print('   только цветные:    s* = %.4f, α⁻¹ = %.2f, ā₄/ℓ_P = %.3f, зерно %.4e ГэВ (к общему ×%.4f)' % (gq + (gq[3] / M0,)))
print('   зерно бесцветных / зерно цветных = %.4f — по массам (§354): лептоны/кварки 1.235 ± 0.009 (веса ошибок), 1.241 (уровни), пара вакуума/кварки 1.221' % (gl[3] / gq[3]))
print('   сами зёрна по массам (§354): лептоны 8.08·10¹⁷, пара вакуума 7.95·10¹⁷, кварки 6.51·10¹⁷ ⇒ счёт выше на %.1f %%, %.1f %%, %.1f %%' % (100 * (gl[3] / 8.077e17 - 1), 100 * (gl[3] / 7.950e17 - 1), 100 * (gq[3] / 6.509e17 - 1)))
g2a = (grain(Wl, 1.0, 4.0)[3], grain(Wq, 1.0, 4 / 3)[3]); g2b = (grain(Wl, 4.0, 1.0)[3], grain(Wq, 4 / 3, 1.0)[3])
print('чтение 3 — связь своя, тяготение общее (α — от мод группы, G — от всей башни): бесцветные %.3e, цветные %.3e, отношение %.4f' % (g2a + (g2a[0] / g2a[1],)))
print('чтение 4 — связь общая, тяготение своё (α — на компоненту, G — от мод группы): бесцветные %.3e, цветные %.3e, отношение %.4f (= √3)' % (g2b + (g2b[0] / g2b[1],)))
print('устойчивость чтения 2 (отношение зёрен бесцветных и цветных; в скобках — зерно всех мод):')
for nm, kw in (('склейка MUR = kk (по умолчанию)', {}), ('склейка μ_R = 0.5', dict(mur=0.5)), ('склейка μ_R = 1.0', dict(mur=1.0)), ('π_D × 1.1', dict(pis=1.1)), ('π_D × 0.9', dict(pis=0.9)),
               ('жёсткость конуса × 1.2', dict(cs=1.2)), ('жёсткость конуса × 0.8', dict(cs=0.8)), ('бег: α₄⁻¹ + 3', dict(run=lambda M: a4run(M) + 3)), ('бег: α₄⁻¹ − 3', dict(run=lambda M: a4run(M) - 3))):
    gr = mk(**kw)[1]; a_, l_, q_ = gr(P), gr(Wl), gr(Wq)
    print('   %-32s %s (%.3e)' % (nm + ':', 'решения нет' if l_ is None or q_ is None else '%.4f' % (l_[3] / q_[3]), a_[3]))
gL = mk(run=aLrun)[1]; print('   с какой связью бега сверять (в §205 — α₄⁻¹ = %.2f на зерне; слабая α_L⁻¹ = %.2f): обе группы с α_L — %.4f; бесцветные с α_L, цветные с α₄ — %.4f' % (a4run(M0), aLrun(M0), gL(Wl)[3] / gL(Wq)[3], gL(Wl)[3] / gq[3]))
print('зерно как функция доли компонент k (башня × k и в α, и в G): ' + '; '.join('k = %.3f — ×%.4f' % (k, grain(P, k, k)[3] / M0) for k in (0.75, 0.5, 0.25, 0.125)))
al = s0 * al0; mu = lam[None, :] * al[:, None]; pim = (P * piD(np.maximum(mu, MURKK))).sum(0); Pp = (1 + chi) / 2
print('для сверки с §205: α_L⁻¹/α_R⁻¹ = %.6f (левые и правые — та же симметрия, Γ₇ → −Γ₇)' % ((Pp * pim).sum() / ((1 - Pp) * pim).sum()))
print('зерно по цвету: готово   %.0f с' % (time.time() - T0))
