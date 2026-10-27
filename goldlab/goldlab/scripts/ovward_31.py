"""Уорд / «единое правило» (журнал `track31-doc` §184): тонкий оператор, прочитанный из счёта порядка, без параметров.
Модель 1 + 6. Слои с той же сеткой меток, что у среза (t′ мал): t = τ³ (t′ = −0.236) и τ⁴ (t′ = 0.146) — по 5917 меток. Матрица «раньше» ζ_t(ℓ, ℓ′) = [t² − |y_ℓ′ − y_ℓ|² > 0].
Если порядок несёт свой тонкий оператор, то ζ_t = F_t(−Δ_порядка) (в непрерывном: F_t(k) — преобразование шара радиуса t) ⇒ (1) ζ_{τ³} и ζ_{τ⁴} коммутируют; (2) их собственные векторы общие,
а значения ложатся на кривые F_{τ³}(k), F_{τ⁴}(k) с одним k на моду ⇒ спектр k² тонкого лапласиана порядка. (3) Дирак порядка: B_t = Σ ζ_t·Γ·Δy (векторная часть), по секторам поворотов — лёгкие уровни,
вырождения, где живут."""
import os, sys, math, time, numpy as np, scipy.linalg as la, scipy.sparse as sp
from scipy.special import jv
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
from k10_31 import thin_set_r, r_of_rho
T0 = time.time(); TAU = (1 + 5 ** 0.5) / 2; R = r_of_rho(0.24)
_, c, cp, I, w = thin_set_r(R); Y = c[I]; n = len(Y)
def layer(t, tp):
    _, c_, cp_, I_, w_ = thin_set_r(math.sqrt(R * R - tp * tp)); return c_[I_]
mats = {}
for t, tp in ((TAU ** 3, -TAU ** -3), (TAU ** 4, TAU ** -4)):
    Yl = layer(t, tp); same = len(Yl) == n and np.allclose(np.sort(Yl, 0), np.sort(Y, 0))
    d2 = ((Y[:, None, :] - Yl[None, :, :]) ** 2).sum(2); Z = (t * t - d2 > 1e-9).astype(float)
    mats[round(t, 3)] = Z; print('слой t = %.3f (t′ = %+.3f): меток %d (та же сетка: %s); доля «раньше» %.3f   %.0f с' % (t, tp, len(Yl), same, Z.mean(), time.time() - T0), flush=True)
A = mats[round(TAU ** 3, 3)]
ea, Va = la.eigh(A); o = np.argsort(-ea); ea = ea[o]; Va = Va[:, o]
# операторы «общего будущего» через промежуточные слои: CF_t = ζ_{0→t} ζ_{0→t}ᵀ (срез → слой t → срез) — тоже из одного порядка
print('(1) операторы порядка в собственном базисе ζ_τ³ — недиагональная доля (0 = одна общая система мод) и коммутатор:', flush=True)
CFs = {}
for t, tp in ((1.0, 1.0), (TAU, -1 / TAU), (TAU ** 2, 1 / TAU ** 2)):
    Yl = layer(t, tp); d2 = ((Y[:, None, :] - Yl[None, :, :]) ** 2).sum(2); Z = (t * t - d2 > 1e-9).astype(float); C = Z @ Z.T; CFs[round(t, 3)] = C
    M_ = Va.T @ C @ Va; dg = np.diag(M_).copy(); off = np.linalg.norm(M_ - np.diag(dg)) / np.linalg.norm(M_)
    comm = np.linalg.norm(A @ C - C @ A) / (np.linalg.norm(A) * np.linalg.norm(C))
    # недиагональность только внутри верхних мод (они физические): блок первых 60
    M6 = M_[:60, :60]; off6 = np.linalg.norm(M6 - np.diag(np.diag(M6))) / np.linalg.norm(M6)
    print('   CF_t, t = %.3f (слой %d меток): недиагональная доля %.3f (в верхних 60 модах %.3f); коммутатор %.2e; первые значения %s' % (t, len(Yl), off, off6, comm, ' '.join('%.0f' % x for x in dg[:8])), flush=True)
    CFs[round(t, 3)] = (C, dg)
eb_in = None
# вырождения верхних мод (плавные): группы по значению
grp = []; i = 0
while i < 60:
    j = i
    while j + 1 < len(ea) and abs(ea[j + 1] - ea[i]) < 1e-6 * abs(ea[i]): j += 1
    grp.append((ea[i], j - i + 1)); i = j + 1
print('   кратности верхних мод ζ_τ³ (плавные моды): %s' % ' '.join('%.1f×%d' % g for g in grp[:20]), flush=True)
TAUv = TAU; ab = np.abs(Y); vert = (np.abs(ab - TAU) < 1e-6).all(1); edge5 = (np.abs(ab - TAU) < 1e-6).sum(1) == 5
print('   где живут первые 6 мод (вершины/рёбра/прочее): %s' % '  '.join('%.2f/%.2f' % ((Va[vert, q] ** 2).sum(), (Va[edge5, q] ** 2).sum()) for q in range(6)), flush=True)
print('ступень Уорд: готово   %.0f с' % (time.time() - T0))
