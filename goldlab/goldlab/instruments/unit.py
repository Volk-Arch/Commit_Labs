"""ЕДИНИЦА И НАВЕДЁННЫЕ СИЛЫ — одна цепочка «шаг кристалла в планковских длинах и зерно» (вместо сценариев ga1_31, ga2_31, b3_31, g2_31, g3_31, k10_31, k10b_31, sec6_31 и ядра adcolor_31;
журнал track31-doc §90, §97–105, §115, §205, §361, §400, §468, §484).
  1. Статистика тонких меток (stats): алфавит, число меток, отношение ⟨x′²⟩/⟨y′²⟩, ā₄ и ā (Калуца — Клейн).
  2–3. Единица и зерно — из наведённой G той же башни (цена вакуума за кривизну, канон 09; §205): unit(), grain() (молекулы Доу — Соркина убраны, §538).
  4. Башня мод — оператор порядка на тонких метках (thin_families.thin_H, секторы поворотов на 90°): |λ|, ⟨Γ₇⟩ и вес каждой моды по (класс метки, компонента спинора) — tower(),
     кэш work/adcolor_tower.npz (первый счёт ~4 мин).
  5. Наведённые α⁻¹ и G от набора мод и самосогласование α_инд(s) = α₄,бег(M(s)) (бег Пати — Салама — physics.sm_running): induced(); зерно по орбитам цепочки 2 + 6
     (бесцветные 000, 111 и цветные; чтение 2 §361 — «каждая группа наводит себе зерно сама»): orbit_grains(); их отношение — LAMBDA_L (§484)."""
import math, os
import numpy as np
from scipy.optimize import brentq
from goldlab.world.core import numbers, crystal
from goldlab.world.iterate import r_window
from goldlab.instruments import thin_families as TF
from goldlab.physics import sm_running as SM

# ---------- 1. статистика тонких меток ----------
def stats(rho, k=6):
    r = TF.r_of_rho(rho); c, cp = numbers(-r, r, -r, r); m = len(c); I = np.indices((m,) * k).reshape(k, -1).T
    Q = (cp[I] ** 2).sum(1); ok = Q < r * r; I = I[ok]; R2 = r * r - Q[ok]; V = R2 ** 2; Z = V.sum()
    x2 = (V * R2).sum() / 6 / Z; y2 = (V[:, None] * cp[I] ** 2).sum() / k / Z
    rho4 = (math.pi ** 2 / 2) * Z / 25; rho_l = (math.pi ** 2 / 2) * r ** 4 / 25
    return dict(r=r, alph=np.sort(np.round(c, 3)), labels=len(I), ratio=x2 / y2, y2=y2, a4=rho4 ** -0.25, a=rho_l ** -0.25, Neff=rho4 / rho_l)

# ---------- 2–3. единица и зерно — из наведённой G той же башни (§205; молекулы Доу — Соркина убраны, §538) ----------
def unit(rho=None):
    """ā₄/ℓ_P — цена, которую платит вакуум башни за кривизну (наведённая G, самосогласование с α, §205): {'a': ā₄/ℓ_P, 'grain': ГэВ}. rho — для старых вызовов (не нужен)."""
    g = GRAINS_FULL; return dict(a=float(g[0]), grain=float(g[1]))
def grain(rho=None): return unit()['grain']                                          # ГэВ

# ---------- 4. башня мод ----------
WORK = TF.WORK; LEP, QRK = [0, 7], [1, 2, 3, 4, 5, 6]                                   # компоненты спинора s = 4b₁ + 2b₂ + b₃: бесцветные 000 и 111, цветные — остальные
AB = 0.178
_w = (TF.R2 - TF.y2) ** 2; _w = _w / _w.sum()
WK, CLS = np.unique(np.round(_w / _w.max(), 10), return_inverse=True)                     # классы меток по весу
A_C = AB * (_w.sum() / _w.max()) ** 0.25; AL0 = A_C * (1 / WK) ** 0.25
def tower(fresh=False):
    """спектр башни: |λ| мод, ⟨Γ₇⟩ и вес P8[класс метки, компонента, мода]."""
    import scipy.linalg as la, scipy.sparse as sp
    fn = os.path.join(WORK, 'adcolor_tower.npz')
    if os.path.exists(fn) and not fresh and not os.environ.get('FRESH'):
        z = np.load(fn); return z['lam'], z['chi'], z['P8'].astype(float)
    ls = np.arange(TF.n); H = TF.thin_H(ls); G7 = sp.kron(sp.identity(TF.n, format='csr'), sp.csr_matrix(TF.G7), format='csr'); d = TF.d
    Agg = sp.csr_matrix((np.ones(TF.n), (CLS, np.arange(TF.n))), shape=(len(WK), TF.n)); lam, chi, PP = [], [], []
    for kk, B in TF.sectors(ls, H).items():
        h = (B.conj().T @ (H @ B)).toarray(); g = (B.conj().T @ (G7 @ B)).toarray(); e, U = la.eigh((h + h.conj().T) / 2); ch = np.real(np.einsum('ik,ij,jk->k', U.conj(), g, U))
        for c0 in range(0, U.shape[1], 128):
            V = (np.abs(B @ U[:, c0:c0 + 128]) ** 2).reshape(TF.n, d, -1)
            PP.append(np.stack([Agg @ V[:, q, :] for q in range(d)], axis=1)); lam.append(np.abs(e[c0:c0 + 128])); chi.append(ch[c0:c0 + 128])
    P8 = np.concatenate(PP, axis=2); lam = np.concatenate(lam); chi = np.concatenate(chi)
    np.savez_compressed(fn, lam=lam, chi=chi, P8=P8, wk=WK); return lam, chi, P8

# ---------- 5. наведённые α и G ----------
_MV = np.array([0.4, 0.5, 0.8, 1, 1.5, 2, 3, 4, 6, 10]); _PV = np.array([0.01510, 0.01141, 0.00683, 0.00495, 0.00259, 0.00154, 0.00067, 0.00035, 0.00012, 0.00003])   # 4D-регуляторы (§205)
def piD(mu):
    """вклад моды массы μ (в единицах шага) в наведённую α⁻¹ — поляризация на 4D-решётке счёта."""
    mu = np.asarray(mu, float); lo = _PV[0] + np.log(_MV[0] / np.maximum(mu, 1e-9)) / (6 * math.pi ** 2)
    hi = np.exp(np.interp(np.minimum(mu, 10), _MV, np.log(_PV))) * np.where(mu > 10, (10 / np.maximum(mu, 1e-9)) ** 2, 1)
    return np.where(mu < _MV[0], lo, hi)
_MF = np.array([0.05, 0.5, 1, 1.5, 2, 3, 4, 6, 10]); _CF = np.array([0.362, 0.2353, 0.1492, 0.1019, 0.0733, 0.0422, 0.0267, 0.0128, 0.0044])
def cfun(mu):
    """вклад моды массы μ в наведённую G⁻¹ — жёсткость конуса."""
    mu = np.asarray(mu, float); return np.where(mu <= 10, np.exp(np.interp(mu, _MF, np.log(_CF))), _CF[-1] * (10 / np.maximum(mu, 1e-9)) ** 2)
_RUN = {}
def a4run(M):
    """α₄⁻¹(M) по цепочке Пати — Салама D (триплеты ломки, §113) — physics.sm_running."""
    if 'a4' not in _RUN: _RUN['a4'], _RUN['aL'], _RUN['M'] = SM.ps_runner(SM.PS_SETS['D'])
    return _RUN['a4'](M)
def aLrun(M): a4run(M); return _RUN['aL'](M)
def induced(lam, mur=None, pis=1.0, cs=1.0, run=a4run):
    """прибор наведённых сил на спектре lam: tower(s, W) → (α⁻¹, ā₄/ℓ_P) при масштабе s; grain(W, ka, kg) → (s*, α⁻¹, ā₄/ℓ_P, зерно ГэВ) с самосогласованием.
    W[класс, мода] — веса мод; mur — склейка (по умолчанию MUR = kk, §205: нулевые моды на масштабе своего класса); ka, kg — множители вкладов в α и в G."""
    mur = (AL0 / A_C)[:, None] * (lam < 1e-8)[None, :] if mur is None else mur
    def tw(s, W):
        al = s * AL0; mu = lam[None, :] * al[:, None]; pi = pis * (W * piD(np.maximum(mu, mur))).sum(); g = cs * 0.5 * (W * cfun(mu) * (AB / al[:, None]) ** 2).sum()
        return math.pi / 4 * pi, math.sqrt(g)
    def gr(W, ka=1.0, kg=1.0):
        def f(s): a, rr = tw(s, W); return ka * a - run(SM.MP / (math.sqrt(kg) * rr * s * A_C / AB))
        ss = np.geomspace(0.03, 4.0, 28); sg = [f(s) for s in ss]
        for i in range(len(ss) - 1):
            if sg[i] * sg[i + 1] < 0:
                s = brentq(f, ss[i], ss[i + 1], xtol=1e-7); a, rr = tw(s, W); return s, ka * a, math.sqrt(kg) * rr, SM.MP / (math.sqrt(kg) * rr * s * A_C / AB)
        return None
    return tw, gr
def orbit_grains():
    """зёрна (ГэВ): всех мод, бесцветной орбиты (000, 111) и цветной — каждая группа сама и в α, и в G (чтение 2 §361)."""
    lam, chi, P8 = tower(); _, gr = induced(lam)
    return gr(P8.sum(1))[3], gr(P8[:, LEP, :].sum(1))[3], gr(P8[:, QRK, :].sum(1))[3]
def _lambda_L():
    fn, ft = os.path.join(WORK, 'orbit_grains.npz'), os.path.join(WORK, 'adcolor_tower.npz')
    if not os.path.exists(ft): tower()
    z = np.load(fn) if os.path.exists(fn) and os.path.getmtime(fn) >= os.path.getmtime(ft) else None
    if z is not None and 'full' in z.files: return z['g'], z['full']
    lam, chi, P8 = tower(); _, gr = induced(lam); r = gr(P8.sum(1)); full = np.array([r[2], r[3]])
    g = np.array(orbit_grains()) if z is None else z['g']; np.savez(fn, g=g, full=full); return g, full
GRAINS, GRAINS_FULL = _lambda_L(); LAMBDA_L = float(GRAINS[1] / GRAINS[2])                           # зерно бесцветной орбиты / цветной = 1.234 (§484)
