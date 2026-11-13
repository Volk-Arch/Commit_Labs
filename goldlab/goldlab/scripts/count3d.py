"""Трек 3+1: координата счёта в 3D (журнал `track31-doc` §8). В 1+1 номер события вдоль слоя × шаг (канон кварков) — это оптимальное сопоставление событий
узлам ровной цепочки (в 1D оптимальный транспорт = сортировка): каждое событие сдвигается не больше чем на полшага («фазонный» сдвиг), и слой становится
ровной цепочкой с точной синк-производной. 3D — то же: оптимально сопоставить события среза узлам кубической решётки той же плотности.
Из порядка: срез, расстояния на срезе (slice4: общее будущее + кратчайший путь, масштаб — r̂ из счёта) → шкалирование (x̂, размерность вложения видна по спектру)
→ сопоставление узлам Z³·ā (ā = ρ_s^{−1/3}). Дальше — как кварки 1+1: −Δ — синк-производная по каждой оси на узлах (полоса — куб Бриллюэна, изотропна до π/ā),
кинетика √(−Δ + m²), Кулон — (−Δ)⁻¹ (на ограниченном множестве узлов — нуль вне: граница Дирихле, G = 1/4πr − 1/4πR).
Проверки: гауссовы пакеты ⟨k²⟩ против непрерывной (как §7); атом против эталона с той же полосой и той же границей."""
import os as _os, sys as _sys
__import__('sys').path.insert(0, __import__('os').path.abspath(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), '..', '..')))
from goldlab.instruments.slice import *
from goldlab.instruments.lattice import *
from goldlab.physics.lattice_qm import * # приборы: см. goldlab/instruments31.py

_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import os, math, time, numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import sici
from goldlab.physics.reference import grid_levels, grid_xyz
from goldlab.instruments.slice import slice_build


if __name__ == '__main__':
    rho = float(os.environ.get('RHO', '1')); h = float(os.environ.get('HH', '12')); R = float(os.environ.get('RR', '9')); T = float(os.environ.get('TS', '3')); T0 = time.time()
    B = slice_build(rho, h, R, T, os.environ.get('CACHE', '')); nA = int(B['nA']); ic = int(B['ic']); rho_s = float(B['rho_s']); D = B['Dord']; g = float(B['g'])
    XA = B['XA']; xc = B['xc']; rtrue = np.linalg.norm(XA[:, 1:] - xc[1:], axis=1)
    # 1) шкалирование расстояний из порядка → x̂ (размерность — по спектру)
    D = np.where(np.isfinite(D), D, np.nanmax(np.where(np.isfinite(D), D, np.nan))); J = np.eye(nA) - 1.0 / nA; Bm = -0.5 * J @ (D ** 2) @ J
    w, U = np.linalg.eigh(Bm); w = w[::-1]; U = U[:, ::-1]; xh = U[:, :3] * np.sqrt(np.maximum(w[:3], 0)); xh -= xh[ic]
    print('мир ρ = %g: срез %d событий; шкалирование расстояний из порядка: собственные числа (норм. на первое) %s — размерность вложения 3 видна сама   %.0f с'
          % (rho, nA, ' '.join('%.3f' % v for v in w[:6] / w[0]), time.time() - T0), flush=True)
    # 2) сопоставление узлам кубической решётки той же плотности (оптимальный транспорт; в 1D — номер)
    a = rho_s ** (-1 / 3); M = int(math.ceil(R / a)) + 3; gr = np.arange(-M, M + 1)
    S = np.stack(np.meshgrid(gr, gr, gr, indexing='ij'), -1).reshape(-1, 3); S = S[np.argsort(np.linalg.norm(S, axis=1), kind='stable')][:nA]
    cost = ((xh[:, None, :] - a * S[None, :, :]) ** 2).sum(-1); ri, cj = linear_sum_assignment(cost); site = np.empty((nA, 3), int); site[ri] = S[cj]
    site -= site[ic]; disp = np.linalg.norm(xh - a * site, axis=1)
    print('сопоставление узлам Z³·ā (ā = %.3f): сдвиг события до узла %.3f ± %.3f (макс %.2f) в шагах ā   %.0f с' % (a, disp.mean() / a, disp.std() / a, disp.max() / a, time.time() - T0), flush=True)
    # 3) −Δ — синк по осям на узлах
    dn = site[:, None, :] - site[None, :, :]; L = np.zeros((nA, nA))
    for ax in range(3):
        o1, o2 = [q for q in range(3) if q != ax]; same = (dn[..., o1] == 0) & (dn[..., o2] == 0); L += np.where(same, d2_slac(dn[..., ax], a), 0.0)
    k2, V = np.linalg.eigh(L); k2 = np.maximum(k2, 0); kk = np.sqrt(k2); Vs = nA / rho_s
    print('лапласиан счёта: Вейль N(<K)/(V K³/6π²): %s; π/ā = %.2f   %.0f с' % (' '.join('K=%.1f: %.2f' % (K, (kk < K).sum() / (Vs * K ** 3 / (6 * math.pi ** 2))) for K in (0.5, 1, 1.5, 2, 2.5, 3)), math.pi / a, time.time() - T0), flush=True)
    Kb = float(os.environ.get('KB', '%.3f' % (math.pi / a))); inb = kk <= Kb; Vb = V[:, inb]; kb = kk[inb]
    row = []
    for wd in (0.8, 1.2, 1.6, 2.4, 3.2):
        f = np.exp(-rtrue ** 2 / (2 * wd * wd)); c = Vb.T @ f; k2m = (c ** 2 * kb ** 2).sum() / (c @ c)
        q = np.linspace(0, Kb, 4000); pk = q ** 2 * np.exp(-q * q * wd * wd); k2c = np.trapezoid(pk * q * q, q) / np.trapezoid(pk, q)
        row.append('w=%.1f: %.3f/%.3f (%.2f)' % (wd, k2m, k2c, (c @ c) / (f @ f)))
    print('кинетика по пакетам (полоса K ≤ %.2f), ⟨k²⟩ срез/непрерывная (доля нормы): %s' % (Kb, '; '.join(row)), flush=True)
    # 4) атом: кинетика √(−Δ + m²), Кулон (−Δ)⁻¹ (граница Дирихле), эталон — та же полоса и Дирихле при R_D
    G = (Vb / np.maximum(kb, 1e-6) ** 2) @ Vb.T
    R_D = a * (3 * nA / (4 * math.pi)) ** (1 / 3)                         # радиус шара узлов
    Gx = grid_xyz(); rg = np.linalg.norm(Gx, axis=-1)
    for st in os.environ.get('ATOMS', '1.0,0.8;1.0,0.5;0.6,0.8').split(';'):
        m_, al = map(float, st.split(',')); E_ = np.sqrt(kb ** 2 + m_ * m_)
        Uc = -4 * math.pi * al * rho_s * G[:, ic]
        ev, EVb = np.linalg.eigh(Vb.T @ (Uc[:, None] * Vb) + np.diag(E_)); EV = Vb @ EVb
        Uref = -al * (2 / math.pi * sici(Kb * np.maximum(rg, 1e-9))[0] / np.maximum(rg, 1e-9) - 1 / R_D); Uref[rg < 1e-9] = -al * (2 * Kb / math.pi - 1 / R_D)
        Uref = np.where(rg > R_D, 50.0, Uref)
        eg = grid_levels(lambda P2: np.where(P2 <= Kb ** 2, np.sqrt(P2 + m_ * m_), 50.0), Uref, k=6)[0]
        eg0 = grid_levels(lambda P2: np.sqrt(P2 + m_ * m_), -al / np.maximum(rg, 0.2) + np.where(rg > R_D, 50.0, 0.0) + al / R_D, k=2)[0]
        prof = ' '.join('%.3f/%.3f' % (np.median(Uc[(rtrue >= lo) & (rtrue < hi)]), np.median(-al * (2 / math.pi * sici(Kb * rtrue[(rtrue >= lo) & (rtrue < hi)])[0] / rtrue[(rtrue >= lo) & (rtrue < hi)] - 1 / R_D)))
                        for lo, hi in [(0.5, 1.5), (1.5, 3), (3, 5), (5, 7)])
        print('атом m = %g, α = %g: поле (срез/эталон по r 0.5–1.5, 1.5–3, 3–5, 5–7): %s; уровни E − m срез %s; эталон в той же полосе %s; без полосы 1s %.4f   %.0f с'
              % (m_, al, prof, ' '.join('%.4f' % (v - m_) for v in ev[:5]), ' '.join('%.4f' % (v - m_) for v in eg[:5]), eg0[0] - m_, time.time() - T0), flush=True)
    np.savez(os.environ.get('OUT', os.path.join(__import__('tempfile').gettempdir(), 'count3d.npz')), site=site, a=a, ic=ic)
    from goldlab.physics import fci as FC
    G2 = (Vb / np.maximum(kb, 1e-6) ** 4) @ Vb.T
    bandK = lambda r_: 2 / math.pi * sici(Kb * np.maximum(r_, 1e-9))[0] / np.maximum(r_, 1e-9)            # 4π·(1/4πr) в полосе
    wallg = np.where(rg > R_D, 50.0, 0.0); EK = lambda fun: (lambda P2: np.where(P2 <= Kb ** 2, fun(P2), 50.0))
    def eri_k(Vo, a_):
        nb = Vo.shape[1]; Lb, Ng = 26.0, 64; dx = Lb / Ng; M2 = 2 * Ng
        q = np.fft.ifftshift((np.arange(M2) - M2 // 2) * dx); Rr = np.sqrt(q[:, None, None] ** 2 + q[None, :, None] ** 2 + q[None, None, :] ** 2)
        Kk = a_ * np.where(Rr > 0, bandK(Rr), 2 * Kb / math.pi); Kf = np.fft.rfftn(Kk)
        pairs = [(i, j) for i in range(nb) for j in range(i, nb)]; rh_ = {}; ph = {}
        for i, j in pairs:
            r_ = (Vo[:, i] * Vo[:, j]).reshape(Ng, Ng, Ng); rh_[(i, j)] = r_; pad = np.zeros((M2, M2, M2)); pad[:Ng, :Ng, :Ng] = r_
            ph[(i, j)] = np.fft.irfftn(np.fft.rfftn(pad) * Kf, s=(M2, M2, M2), axes=(0, 1, 2))[:Ng, :Ng, :Ng]
        eri = np.zeros((nb, nb, nb, nb))
        for x_ in pairs:
            for y_ in pairs:
                v = np.sum(rh_[x_] * ph[y_])
                for (i, j) in {x_, x_[::-1]}:
                    for (k, l) in {y_, y_[::-1]}: eri[i, j, k, l] = v
        return eri
    Cd = -1 / R_D                                                            # граница Дирихле: образ ≈ −1/R на пару (частицы у центра)
    def many(m_, a_, Z, N, nb, label):
        E_ = np.sqrt(kb ** 2 + m_ * m_); U1 = Z * a_ * (-4 * math.pi * rho_s * G[:, ic])
        ev, EVb = np.linalg.eigh(Vb.T @ (U1[:, None] * Vb) + np.diag(E_)); Orb = Vb @ EVb[:, :nb]
        R_ = np.einsum('xi,xj->ijx', Orb, Orb).reshape(nb * nb, -1); eri = (R_ @ (4 * math.pi * a_ * rho_s * G) @ R_.T).reshape(nb, nb, nb, nb)
        Es = FC.fci(ev[:nb], eri, N, Sz2=N % 2, nroots=2)[0] if N > 1 else ev[:2]
        Ug = -Z * a_ * (bandK(rg) - 1 / R_D) + wallg; eg, Vg = grid_levels(EK(lambda P2: np.sqrt(P2 + m_ * m_)), Ug, k=nb)
        Eg = (FC.fci(eg, eri_k(Vg, a_), N, Sz2=N % 2, nroots=2)[0] if N > 1 else eg[:2]) + (N * (N - 1) / 2) * a_ * Cd
        print('   %s: срез %s; эталон %s (E − Nm)   %.0f с' % (label, ' '.join('%.4f' % (v - N * m_) for v in Es[:2]), ' '.join('%.4f' % (v - N * m_) for v in Eg[:2]), time.time() - T0), flush=True)
        return Es[0] - N * m_, Eg[0] - N * m_
    if os.environ.get('MANY', ''):
        m_, a_ = map(float, os.environ['MANY'].split(','))
        print('многоэлектронные на узлах счёта (m = %g, α = %g; отталкивание — тот же (−Δ)⁻¹):' % (m_, a_), flush=True)
        eHe = many(m_, a_, 2, 2, 10, '«гелий»'); eHep = many(m_, a_, 2, 1, 4, 'He⁺'); eLi = many(m_, a_, 3, 3, 10, '«литий»'); eLip = many(m_, a_, 3, 2, 10, 'Li⁺')
        print('   энергии отрыва: «гелий» %.4f / %.4f; «литий» %.4f / %.4f' % (eHep[0] - eHe[0], eHep[1] - eHe[1], eLip[0] - eLi[0], eLip[1] - eLi[1]), flush=True)
    if os.environ.get('H2', ''):
        par, Rs = os.environ['H2'].split(':'); m_, a_, nb = [float(v) for v in par.split(',')]; nb = int(nb); E_ = np.sqrt(kb ** 2 + m_ * m_)
        eH = np.linalg.eigvalsh(Vb.T @ ((-4 * math.pi * a_ * rho_s * G[:, ic])[:, None] * Vb) + np.diag(E_))[0]
        egH = grid_levels(EK(lambda P2: np.sqrt(P2 + m_ * m_)), -a_ * (bandK(rg) - 1 / R_D) + wallg, k=2)[0][0]
        print('H₂ на узлах счёта (m = %g, α = %g): атом H %.4f / %.4f' % (m_, a_, eH - m_, egH - m_), flush=True)
        for Rt in [int(v) for v in Rs.split(';')]:
            b_ = int(np.nonzero((site == np.array([Rt, 0, 0])).all(1))[0][0]); Rc = Rt * a; Rtr = np.linalg.norm(XA[b_, 1:] - xc[1:])
            Ue = -4 * math.pi * a_ * rho_s * (G[:, ic] + G[:, b_]); ev, EVb = np.linalg.eigh(Vb.T @ (Ue[:, None] * Vb) + np.diag(E_)); Orb = Vb @ EVb[:, :nb]
            R_ = np.einsum('xi,xj->ijx', Orb, Orb).reshape(nb * nb, -1); eri = (R_ @ (4 * math.pi * a_ * rho_s * G) @ R_.T).reshape(nb, nb, nb, nb)
            w2 = FC.fci(ev[:nb], eri, 2, Sz2=0, nroots=2)[0]; Vnn = 4 * math.pi * a_ * rho_s * G[ic, b_]
            rB = np.linalg.norm(Gx - np.array([Rc, 0, 0]), axis=-1)
            eg, Vg = grid_levels(EK(lambda P2: np.sqrt(P2 + m_ * m_)), -a_ * (bandK(rg) + bandK(rB) - 2 / R_D) + wallg, k=nb)
            wg2 = FC.fci(eg, eri_k(Vg, a_), 2, Sz2=0, nroots=2)[0] + a_ * Cd; Vnn_r = a_ * (bandK(np.array(Rc)) - 1 / R_D)
            print('   R = %d узлов = %.2f (настоящее %.2f): связь срез %+.4f / эталон %+.4f; триплет %+.4f / %+.4f   %.0f с'
                  % (Rt, Rc, Rtr, w2[0] + Vnn - 2 * eH, wg2[0] + Vnn_r - 2 * egH, w2[1] + Vnn - 2 * eH, wg2[1] + Vnn_r - 2 * egH, time.time() - T0), flush=True)
    if os.environ.get('QQ', ''):
        mq, als, sg_ = map(float, os.environ['QQ'].split(',')); E_ = 2 * np.sqrt(kb ** 2 + mq * mq)
        U = (4 * als / 3) * (-4 * math.pi * rho_s * G[:, ic]) + sg_ * (-8 * math.pi * rho_s * G2[:, ic])
        ev = np.linalg.eigvalsh(Vb.T @ (U[:, None] * Vb) + np.diag(E_))
        Ug = -(4 * als / 3) * (bandK(rg) - 1 / R_D) + sg_ * (rg - rg ** 2 / (3 * R_D) - 2 * R_D / 3) + wallg
        eg = grid_levels(EK(lambda P2: 2 * np.sqrt(P2 + mq * mq)), Ug, k=8)[0]
        print('кварконий на узлах счёта (m_q = %g, α_s = %g, σ = %g; Кулон (−Δ)⁻¹, конфайнмент (−Δ)⁻²): срез %s; эталон %s   %.0f с'
              % (mq, als, sg_, ' '.join('%.4f' % (v - 2 * mq) for v in ev[:6]), ' '.join('%.4f' % (v - 2 * mq) for v in eg[:6]), time.time() - T0), flush=True)
