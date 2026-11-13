"""Д1/Т1: лестница поколений на периодическом куске D + 6 (D = DTH толстых осей, 1…4) — без края, состояние k = 0 точное (журнал `track31-doc` §276; к §272, §275).
Толстая часть — периодический аппроксимант 3D-среза (как `checks/dirac3p_31`, другая сессия): τ → p/q, точки a + b·p/q с тенью a − b·q/p, период L = q + p²/q, тень в шаре R
(тот же радиус, что у тонкого окна, как в моделях 1 + 6, 2 + 6). Тонкий мир события — метки с |y′|² < R² − |x′|²; перенос по событиям — семейства и перекрытия O (`transport_31`, NLEV = 1).
Спинор 8 ⊗ 2^⌊D/2⌋, толстые Γ₇ ⊗ γ_μ (γ — Клиффорд D осей; D = 4 — спинор 32, наш мир); нить оси μ для оболочки s — события ряда, мир которых содержит s, замкнутая (периодический синк по номеру).
Низшие моды |E| (без края — ветвь k = 0); масса слоя k — первый порядок спаривания C = U ⊗ X на них (X — из произведений γ, C Γ* C† = +Γ для всех); правила глубины: шар и раздельно. Сравнение с оценкой §272 (D = 3: ×343, ×190 / ×39, ×97)."""
import os, sys, time, itertools, math, numpy as np, scipy.linalg as la, scipy.sparse as sp, scipy.sparse.linalg as sla
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(_D, '..', '..')); T0 = time.time()
from goldlab.instruments.periodic import build
from goldlab.instruments.event_worlds import sh, edges, NW, R0, R2, TAU, y2, G
globals().update(build(T0))
for nb in [int(x) for x in os.environ.get('NB', '8,16').split(',')]:
    Vb = V[:, :nb]
    for rule in os.environ.get('RULES', 'ball,sep').split(',') + ['p%s' % x for x in os.environ.get('LPS', '').split(',') if x]:   # tk — глубина только по толстым, tn — только по тонким (§297)          # pP — норма L_P: (|x′|^{2P} + |y′|^{2P})^{1/P} < r_k² (P = 1 — шар, ∞ — раздельно)
        rows = []
        for k in range(4):
            rk2 = R2 * TAU ** (-2 * k)
            if rule == 'ball': fev = lambda i: ((rk2 - S2[i] - y2) > 0).astype(float)
            elif rule == 'sep': fev = lambda i: float(S2[i] < rk2) * (y2 < rk2).astype(float)
            elif rule == 'tk': fev = lambda i: float(S2[i] < rk2) * (y2 < R2 - S2[i]).astype(float)
            elif rule == 'tn': fev = lambda i: (y2 < min(rk2, R2 - S2[i])).astype(float)
            else: P_ = float(rule[1:]); fev = lambda i: ((S2[i] ** P_ + y2 ** P_) ** (1 / P_) < rk2).astype(float)
            rows.append(pert(fev, Vb))
        r_ = np.array(rows) / rows[0]
        print('низших мод %2d, %-9s: %s (шаги ×%.0f, ×%.0f, ×%.0f)   %.0f с' % (nb, {'ball': 'шар', 'sep': 'раздельно', 'tk': 'толст.', 'tn': 'тонк.'}.get(rule, 'L_' + rule[1:]), ' : '.join('%.2e' % x for x in r_), r_[0] / r_[1], r_[1] / r_[2], r_[2] / r_[3], time.time() - T0), flush=True)
print('периодический кусок D + 6: готово   %.0f с' % (time.time() - T0))
if os.environ.get('CH15'):                                                                 # части 10 (U) и 15 (U·J) на мультиплете k = 0: отношение по сортам и по глубине
    J = sum(1j * G[2 * a] @ G[2 * a + 1] / 2 for a in range(3)); nb = int(os.environ.get('NB', '16').split(',')[0]); Vb = V[:, :nb]
    Jb = np.zeros((nb, nb), complex)
    for i in range(n):
        w_ = wid[i]; P = PW[w_]; Nw = P.shape[2]; Jw = np.kron(P.reshape(-1, Nw).conj().T @ np.einsum('ab,lbn->lan', J, P).reshape(-1, Nw), np.eye(dt))
        sl = slice(off[i] * dt, off[i + 1] * dt); Jb += Vb[sl].conj().T @ Jw @ Vb[sl]
    ej, EJ = la.eigh((Jb + Jb.conj().T) / 2); Vj = Vb @ EJ; lep = np.abs(np.abs(ej) - 1.5) < 0.3; qu = np.abs(np.abs(ej) - 0.5) < 0.3
    print('J на мультиплете k = 0: %s' % ' '.join('%+.2f' % x for x in ej), flush=True)
    UJw = [np.einsum('ab,lbn->lan', U @ J, PW[w_].conj()) for w_ in range(NW)]
    for rule in ('ball', 'sep'):
        for k in range(3):
            rk2 = R2 * TAU ** (-2 * k); Ms = []
            for UPx in (UPw, UJw):
                M = 0
                for i in range(n):
                    f = ((rk2 - S2[i] - y2) > 0).astype(float) if rule == 'ball' else float(S2[i] < rk2) * (y2 < rk2).astype(float)
                    if not f.any(): continue
                    w_ = wid[i]; P = PW[w_]; Nw = P.shape[2]; fw = f[IDX[w_]]
                    Dl = np.kron(P.reshape(-1, Nw).conj().T @ (UPx[w_] * fw[:, None, None]).reshape(-1, Nw), Xc); sl = slice(off[i] * dt, off[i + 1] * dt)
                    M = M + Vj[sl].conj().T @ Dl @ Vj[sl].conj()
                Ms.append(M)
            sv = lambda M, m: la.svdvals(M[np.ix_(m, m)]).max() if m.any() else 0.0
            ph = lambda m: np.angle(np.trace(Ms[1][np.ix_(m, m)].conj().T @ Ms[0][np.ix_(m, m)])) if m.any() else 0.0
            print('   %-9s k = %d: часть 10 — лептон %.3e, кварк %.3e; часть 15 — лептон %.3e, кварк %.3e; 15/10: лептон %.2f, кварк %.2f; фаза 15 против 10: лептон %+.0f°, кварк %+.0f°' %
                  ('шар' if rule == 'ball' else 'раздельно', k, sv(Ms[0], lep), sv(Ms[0], qu), sv(Ms[1], lep), sv(Ms[1], qu), sv(Ms[1], lep) / max(sv(Ms[0], lep), 1e-300), sv(Ms[1], qu) / max(sv(Ms[0], qu), 1e-300),
                     np.degrees(ph(lep)), np.degrees(ph(qu))), flush=True)
