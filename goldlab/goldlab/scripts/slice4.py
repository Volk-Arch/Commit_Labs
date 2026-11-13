"""Трек 3+1: поле без запаздывания — Пуассон на срезе из порядка (журнал `track31-doc` §7). Один оператор порядка на всё:
  срез и моды — как slice3 (общее будущее в слое Q, диффузионная нормировка, k(λ) по символу с настоящим распределением слоёв, полоса — по закону Вейля);
  кинетика  √(K² + m²);   Кулон  U = −4πZα·ρ_s·(K⁻²)[·, ядро];   отталкивание  V_ab = 4πα·ρ_s·(K⁻²)_ab;   конфайнмент  U = −8πσ·ρ_s·(K⁻⁴)[·, ядро]
  (K² = V diag(k²) Vᵀ в полосе, нулевая мода убрана — нейтрализующий фон). Никакой истории ядра, никакого закона 1/r руками: мгновенное поле на срезе
  (кулоновская калибровка, как в 1+1). Конечный срез — шар Неймана: эталон берёт те же поправки аналитически —
  G_N = Si(Kr)/(2π²r) + r²/(8πR³) + C (C — нулевое среднее), бигармоническая −r/8π − r⁴/(160πR³) + 3r²/(40πR) + C₂ (проверено численно до 10⁻⁸).
Задачи: водород, «гелий», «литий» (КВ), H₂, кварконий; сходимость по ρ."""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import os, math, time, numpy as np
from scipy.special import sici
from goldlab.world import regions as Wd
from goldlab.instruments.slice import *
from goldlab.instruments.lattice import *
from goldlab.physics.lattice_qm import * # чтение порядка и приборы — goldlab/instruments31.py
from goldlab.instruments.slice import slice_build as build
from goldlab.physics.reference import grid_levels, grid_xyz


if __name__ == '__main__':
    rho = float(os.environ.get('RHO', '1')); h = float(os.environ.get('HH', '12')); R = float(os.environ.get('RR', '9')); T = float(os.environ.get('TS', '3')); T0 = time.time()
    B = build(rho, h, R, T, os.environ.get('CACHE', '')); g = float(B['g']); nA = int(B['nA']); ic = int(B['ic']); rho_s = float(B['rho_s']); Kres = float(B['Kres'])
    if os.environ.get('KRES', ''): Kres = float(os.environ['KRES'])
    rA = np.linalg.norm(B['XA'][:, 1:] - B['xc'][1:], axis=1)                       # настоящее r — только для сверки и эталона
    print('мир ρ = %g, h = %g: %d событий (d̂ %.3f), t̂ %.3f; срез %d событий, R = %g; Вейль: %s; полоса K ≤ %.2f   %.0f с'
          % (rho, h, int(B['n']), float(B['dh']), float(B['terr']), nA, R, ' '.join('K=%.2f: %.2f' % (a, b) for a, b in B['weyl'][[2, 4, 7, 12, 17]]), Kres, time.time() - T0), flush=True)
    kk_all = B['kk'].copy()
    if os.environ.get('KMODE', 'sym') == 'rank':
        # «импульс счёта» (как координата счёта в 1+1): оператор порядка задаёт только ПОРЯДОК мод, величину k — номер моды по закону Вейля k_n = (6π²n/V)^{1/3}
        Vs = nA / rho_s; o = np.argsort(-B['lamQ']); kr = np.empty(nA); kr[o] = (6 * math.pi ** 2 * np.arange(nA) / Vs) ** (1 / 3); kk_all = kr
    inb = kk_all <= Kres; Vb = B['V'][:, inb]; kb = kk_all[inb]; nz = kb > 0.05
    print('k мод: %s; мод в полосе %d' % ('по номеру (закон Вейля, «импульс счёта»)' if os.environ.get('KMODE', 'sym') == 'rank' else 'по символу оператора', inb.sum()), flush=True)
    G1 = (Vb[:, nz] / kb[nz] ** 2) @ Vb[:, nz].T; G2 = (Vb[:, nz] / kb[nz] ** 4) @ Vb[:, nz].T
    WW = 5.0; Rw = R - 1.0; wall = np.where(B['rhA'] > Rw, WW, 0.0)
    gC = gC_ref(Kres, R); g2 = g2_ref(R)
    # профиль поля: срез против эталона шара Неймана (в единицах α = 1, σ = 1)
    Uc = -4 * math.pi * rho_s * G1[:, ic]; Uc_ref = -4 * math.pi * gC(rA); Us = -8 * math.pi * rho_s * G2[:, ic]; Us_ref = -8 * math.pi * g2(rA)
    bins = [(0.5, 1.5), (1.5, 3), (3, 4.5), (4.5, 6), (6, 8)]
    pr = lambda U, Ur: ' '.join('r∈[%g,%g): %+.3f/%+.3f' % (lo, hi, np.median(U[(rA >= lo) & (rA < hi)]), np.median(Ur[(rA >= lo) & (rA < hi)])) for lo, hi in bins)
    print('поле Пуассона на срезе (α = 1): срез/эталон по r: %s' % pr(Uc, Uc_ref), flush=True)
    print('конфайнмент (K⁻⁴, σ = 1): срез/эталон по r: %s' % pr(Us, Us_ref), flush=True)
    Gx = grid_xyz(); rg = np.linalg.norm(Gx, axis=-1); wg = np.where(rg > Rw, WW, 0.0)
    band = os.environ.get('REFBAND', '1') == '1'
    def EK(fun):                                                             # эталон тем же прибором: импульсы только в полосе среза |p| ≤ K
        return (lambda P2: np.where(P2 <= Kres ** 2, fun(P2), 50.0)) if band else fun
    from goldlab.physics import fci as FC
    def eri_band(Vo, a_):
        """e–e на сетке: α·(2/π)Si(Ks)/s — то же ядро полосы (K = Kres), что даёт K⁻² на срезе."""
        nb = Vo.shape[1]; Lb, Ng = 26.0, 64; dx = Lb / Ng; M = 2 * Ng
        q = np.fft.ifftshift((np.arange(M) - M // 2) * dx); Rr = np.sqrt(q[:, None, None] ** 2 + q[None, :, None] ** 2 + q[None, None, :] ** 2)
        Kk = np.where(Rr > 0, a_ * 2 / math.pi * sici(Kres * np.maximum(Rr, 1e-12))[0] / np.maximum(Rr, 1e-12), a_ * 2 * Kres / math.pi); Kf = np.fft.rfftn(Kk)
        pairs = [(i, j) for i in range(nb) for j in range(i, nb)]; rho_ = {}; phi = {}
        for i, j in pairs:
            r_ = (Vo[:, i] * Vo[:, j]).reshape(Ng, Ng, Ng); rho_[(i, j)] = r_; pad = np.zeros((M, M, M)); pad[:Ng, :Ng, :Ng] = r_
            phi[(i, j)] = np.fft.irfftn(np.fft.rfftn(pad) * Kf, s=(M, M, M), axes=(0, 1, 2))[:Ng, :Ng, :Ng]
        eri = np.zeros((nb, nb, nb, nb))
        for a in pairs:
            for b in pairs:
                v = np.sum(rho_[a] * phi[b])
                for (i, j) in {a, a[::-1]}:
                    for (k, l) in {b, b[::-1]}: eri[i, j, k, l] = v
        return eri
    Cpair = -9 / (5 * R)                                                    # константа нулевого среднего на пару (ядро в центре; 4πα·C)
    def many(m_, a_, Z, N, nb, label):
        E_ = np.sqrt(kb ** 2 + m_ * m_); U1 = Z * a_ * Uc + wall
        ev, EVb = np.linalg.eigh(Vb.T @ (U1[:, None] * Vb) + np.diag(E_)); Orb = Vb @ EVb[:, :nb]
        R_ = np.einsum('xi,xj->ijx', Orb, Orb).reshape(nb * nb, -1); eri = (R_ @ (4 * math.pi * a_ * rho_s * G1) @ R_.T).reshape(nb, nb, nb, nb)
        Es = FC.fci(ev[:nb], eri, N, Sz2=N % 2, nroots=2)[0] if N > 1 else ev[:2]
        # эталон: тот же шар Неймана; e–e — ядро полосы + одночастичная парабола (N − 1)αr²/(2R³) + константа на пару
        Ug = Z * a_ * (-4 * math.pi * gC(rg)) + (N - 1) * a_ * rg ** 2 / (2 * R ** 3) + wg
        eg, Vg = grid_levels(EK(lambda P2: np.sqrt(P2 + m_ * m_)), Ug, k=nb)
        Eg = (FC.fci(eg, eri_band(Vg, a_), N, Sz2=N % 2, nroots=2)[0] if N > 1 else eg[:2]) + (N * (N - 1) / 2) * a_ * Cpair
        print('   %s: срез %s; эталон %s (E − Nm)   %.0f с' % (label, ' '.join('%.4f' % (v - N * m_) for v in Es[:2]), ' '.join('%.4f' % (v - N * m_) for v in Eg[:2]), time.time() - T0), flush=True)
        return Es[0] - N * m_, Eg[0] - N * m_
    for st in os.environ.get('ATOMS', '1.0,0.8').split(';'):
        m_, a_ = map(float, st.split(','))
        E_ = np.sqrt(kb ** 2 + m_ * m_); ev, EVb = np.linalg.eigh(Vb.T @ ((a_ * Uc + wall)[:, None] * Vb) + np.diag(E_)); EV = Vb @ EVb
        eg, Vg = grid_levels(EK(lambda P2: np.sqrt(P2 + m_ * m_)), a_ * (-4 * math.pi * gC(rg)) + wg, k=6)
        sO = np.where(np.isfinite(B['Dord'][:, ic]), B['Dord'][:, ic], R)
        for tg, Uq in [('поле эталона на σ̂ из порядка', a_ * (-4 * math.pi * gC(sO))), ('поле эталона на настоящем r', a_ * (-4 * math.pi * gC(rA)))]:
            evq = np.linalg.eigvalsh(Vb.T @ ((Uq + wall)[:, None] * Vb) + np.diag(E_))
            print('   контроль: кинетика среза + %s: E − m = %s' % (tg, ' '.join('%.4f' % (v - m_) for v in evq[:5])), flush=True)
        eg0 = grid_levels(lambda P2: np.sqrt(P2 + m_ * m_), a_ * (-4 * math.pi * gC(rg)) + wg, k=2)[0]
        print('   эталон без полосы (бесконечное разрешение): 1s %.4f' % (eg0[0] - m_), flush=True)
        print('водород m = %g, α = %g (поле Пуассона на срезе): срез E − m = %s; эталон в той же полосе %s; ⟨r⟩ среза %s   %.0f с'
              % (m_, a_, ' '.join('%.4f' % (v - m_) for v in ev[:5]), ' '.join('%.4f' % (v - m_) for v in eg[:5]), ' '.join('%.2f' % (EV[:, q] ** 2 * rA).sum() for q in range(3)), time.time() - T0), flush=True)
    if os.environ.get('MANY', ''):
        m_, a_ = map(float, os.environ['MANY'].split(','))
        print('многоэлектронные (m = %g, α = %g, отталкивание — тот же K⁻²):' % (m_, a_), flush=True)
        eHe = many(m_, a_, 2, 2, 10, '«гелий» Z = 2, 2e'); eHep = many(m_, a_, 2, 1, 4, 'ион He⁺')
        eLi = many(m_, a_, 3, 3, 10, '«литий» Z = 3, 3e'); eLip = many(m_, a_, 3, 2, 10, 'ион Li⁺')
        print('   энергии отрыва: «гелий» срез %.4f / эталон %.4f; «литий» срез %.4f / эталон %.4f' % (eHep[0] - eHe[0], eHep[1] - eHe[1], eLip[0] - eLi[0], eLip[1] - eLi[1]), flush=True)
    if os.environ.get('H2', ''):
        par, Rs = os.environ['H2'].split(':'); m_, a_, nb = [float(v) for v in par.split(',')]; nb = int(nb); E_ = np.sqrt(kb ** 2 + m_ * m_)
        Dord = B['Dord']; eH = np.linalg.eigvalsh(Vb.T @ ((a_ * Uc + wall)[:, None] * Vb) + np.diag(E_))[0]
        egH = grid_levels(EK(lambda P2: np.sqrt(P2 + m_ * m_)), a_ * (-4 * math.pi * gC(rg)) + wg, k=2)[0][0]
        print('H₂ (m = %g, α = %g; ядра — центр и событие на расстоянии R из порядка; поле обоих — K⁻²): атом H срез %.4f, эталон %.4f' % (m_, a_, eH - m_, egH - m_), flush=True)
        for Rt in [float(v) for v in Rs.split(';')]:
            cb = np.nonzero(np.isfinite(Dord[:, ic]) & (np.abs(Dord[:, ic] - Rt) < 0.25))[0]
            if len(cb) == 0: continue
            b_ = cb[np.argmin(np.abs(Dord[cb, ic] - Rt))]; Rtr = np.linalg.norm(B['XA'][b_, 1:] - B['xc'][1:]); Ro = Dord[ic, b_]
            Ue = -4 * math.pi * a_ * rho_s * (G1[:, ic] + G1[:, b_]) + wall; ev, EVb = np.linalg.eigh(Vb.T @ (Ue[:, None] * Vb) + np.diag(E_)); Orb = Vb @ EVb[:, :nb]
            R_ = np.einsum('xi,xj->ijx', Orb, Orb).reshape(nb * nb, -1); eri = (R_ @ (4 * math.pi * a_ * rho_s * G1) @ R_.T).reshape(nb, nb, nb, nb)
            w2 = FC.fci(ev[:nb], eri, 2, Sz2=0, nroots=2)[0]; Vnn = 4 * math.pi * a_ * rho_s * G1[ic, b_]
            Bv = np.array([Rtr, 0, 0]); rB = np.linalg.norm(Gx - Bv, axis=-1)
            UgB = -4 * math.pi * a_ * (gC(rg) + (gC(rB) - (rB ** 2 - (rg ** 2 + Rtr ** 2)) / (8 * math.pi * R ** 3))) + a_ * rg ** 2 / (2 * R ** 3) + wg
            eg, Vg = grid_levels(EK(lambda P2: np.sqrt(P2 + m_ * m_)), UgB, k=nb)
            wg2 = FC.fci(eg, eri_band(Vg, a_), 2, Sz2=0, nroots=2)[0] + a_ * Cpair
            Vnn_ref = a_ * (2 / math.pi * sici(Kres * Rtr)[0] / Rtr + Rtr ** 2 / (2 * R ** 3)) + a_ * Cpair
            print('   R из порядка %.2f (настоящее %.2f): E(H₂) − 2E(H) срез %+.4f, эталон %+.4f; триплет срез %+.4f, эталон %+.4f   %.0f с'
                  % (Ro, Rtr, w2[0] + Vnn - 2 * eH, wg2[0] + Vnn_ref - 2 * egH, w2[1] + Vnn - 2 * eH, wg2[1] + Vnn_ref - 2 * egH, time.time() - T0), flush=True)
    if os.environ.get('QQ', ''):
        mq, als, sg_ = map(float, os.environ['QQ'].split(',')); E_ = 2 * np.sqrt(kb ** 2 + mq * mq)
        U = (4 * als / 3) * Uc + sg_ * Us + wall; ev = np.linalg.eigvalsh(Vb.T @ (U[:, None] * Vb) + np.diag(E_))
        Ug = (4 * als / 3) * (-4 * math.pi * gC(rg)) + sg_ * (-8 * math.pi * g2(rg)) + wg; eg = grid_levels(EK(lambda P2: 2 * np.sqrt(P2 + mq * mq)), Ug, k=8)[0]
        print('кварконий (m_q = %g, α_s = %g, σ = %g; Кулон K⁻², конфайнмент K⁻⁴ — один оператор): срез M − 2m = %s; эталон %s   %.0f с'
              % (mq, als, sg_, ' '.join('%.4f' % (v - 2 * mq) for v in ev[:6]), ' '.join('%.4f' % (v - 2 * mq) for v in eg[:6]), time.time() - T0), flush=True)
