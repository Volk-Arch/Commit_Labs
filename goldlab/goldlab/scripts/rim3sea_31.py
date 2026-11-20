"""§344: обода одним правилом — три обода по критерию §330 (фаза части 15 к части 10 — от нулевых мод, 0°; относительные знаки ободов — от моря).
Море всего кристалла (5917 меток): энергия BdG по Намбу, блочно по секторам поворотов на 90° (блок = частицы сектора kk ⊕ дырки сектора −kk; машина `checks/seaphase31.py`):
Δ = a·(1 ⊗ U) + a·β·e^{iφ}·(s₀·P₃.₀₀₀ + s₁·P₁.₁₄₆ + s₂·P₀.₃₈₂) ⊗ UJ, ΔE = −¼Σ|E_BdG| + ½Σ|E_H|; a = 0.3, β = 1 (вес 1, §291). Сверка машины — мир 245 плотно против секторов.
Вопрос: какую расстановку знаков (s₀, s₁, s₂) на трёх ободах выбирает море при фазе 0° — чередование (−, +, −) или внешний обод того же знака, что 1.146.
Попарные связи: при знаках ±1 энергия раскладывается точно, E = E₀ + Σ J_XY·s_X·s_Y (J > 0 — паре выгоден противоположный знак). Обод 3.000 — два типа меток: (τ, τ⁻¹) — 120 меток
(на них 98 % веса семейства 5917 на ободе; стоят на одной нити с метками обода 0.382) и (1, 1, 1) — 160 меток; знаки типов берутся и порознь (восемь расстановок): какой тип несёт связь.
Вторая часть: для каждой расстановки — лептон/низ (дополнения Шура, `instruments.thin_families`) и множитель лептонов, нужный при 10^13.57, по поколениям: уходит ли он.
Запуск: python rim3sea_31.py   [A=0.3 BETA=1 PHASES=0,90; ~20 мин; PHASES=0 — ~11 мин; PHASES=0 A=0.1 — проверка при слабом спаривании]"""
import os, sys, time, itertools, numpy as np, scipy.linalg as la, scipy.sparse as sp
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D); T0 = time.time()
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..'))
from goldlab.instruments.thin_families import tau, n, d, y2, G6, rk, thin_H, sectors, Ftex, amp, Nt, t2, types, lab, G, RA, RB, schur
from goldlab.instruments.masses import Y
def Umat(eps):
    for r in range(7):
        for S in itertools.combinations(range(6), r):
            M = np.eye(d, dtype=complex)
            for a in S: M = M @ G6[a]
            if all(np.allclose(M @ a_.conj() @ M.conj().T, eps * a_) for a_ in G6): return M
U = Umat(1); J = sum(1j * G6[2 * j] @ G6[2 * j + 1] / 2 for j in range(3)); UJ = U @ J
A = float(os.environ.get('A', '0.3')); BETA = float(os.environ.get('BETA', '1'))
class Sea:
    """море на метках ls: H, секторы, блоки Намбу (частицы сектора kk ⊕ дырки сектора −kk)"""
    def __init__(self, ls):
        self.ls = np.asarray(ls); self.H = thin_H(self.ls); sec = sectors(self.ls, self.H); KK = list(sec); self.B = [sec[k] for k in KK]; key = {kk: i for i, kk in enumerate(KK)}
        neg = lambda kk: tuple((-x) % 8 for x in kk); self.blocks = [(key.get(l), key.get(neg(l))) for l in sorted(set(KK) | set(neg(kk) for kk in KK))]
        self.Hs = [(Bi.conj().T @ (self.H @ Bi)).toarray() for Bi in self.B]; self.Hs = [(h + h.conj().T) / 2 for h in self.Hs]; self.E0 = -0.5 * sum(np.abs(la.eigvalsh(h)).sum() for h in self.Hs)
    def pair(self, P, M):
        PM = sp.kron(sp.diags(P[self.ls]), sp.csr_matrix(M)).tocsr()
        return [None if p is None or q is None else (self.B[p].conj().T @ (PM @ self.B[q].conj())).toarray() for p, q in self.blocks]
    def energy(self, parts):
        """parts — список (коэффициент, блоки спаривания)"""
        E = 0.0
        for i, (p, q) in enumerate(self.blocks):
            if p is None: blk = -np.conj(self.Hs[q])
            elif q is None: blk = self.Hs[p]
            else: D = sum(c * blocks[i] for c, blocks in parts); blk = np.block([[self.Hs[p], D], [D.conj().T, -np.conj(self.Hs[q])]])
            E += -0.25 * np.abs(la.eigvalsh(blk)).sum()
        return E - self.E0
ones = np.ones(n); shell = lambda v: (np.abs(y2 - v) < 1e-6).astype(float); PC, PA, PB = shell(3.0), shell(3 * tau ** -2), shell(tau ** -2)
tC = [t for t in range(len(types)) if abs(t2[t] - 3.0) < 1e-6]; tT, tO = sorted(tC, key=lambda t: -max(types[t]))          # типы меток обода 3.000: (τ, τ⁻¹) и (1, 1, 1)
PT, PO = (lab == tT).astype(float), (lab == tO).astype(float); assert PT.sum() == 120 and PO.sum() == 160 and np.allclose(PT + PO, PC)
# сверка машины: мир 245, 10 ровный + 15 на своём ободе, плотно против секторов (rim15_31: −7.815 / −8.778 при β = 1, φ = 0° / 90°)
ls = np.where(y2 < rk(1))[0]; s5 = Sea(ls); Hd = s5.H.toarray(); E0d = -0.5 * np.abs(la.eigvalsh(Hd)).sum(); D10 = s5.pair(ones, U); D15 = s5.pair(PA, UJ)
for phi in (0.0, 90.0):
    cf = A * np.exp(1j * np.deg2rad(phi)); Dl = A * np.kron(np.diag(ones[ls]), U) + cf * np.kron(np.diag(PA[ls]), UJ); Hb = np.block([[Hd, Dl], [Dl.conj().T, -Hd.conj()]])
    Ed = -0.25 * np.abs(la.eigvalsh((Hb + Hb.conj().T) / 2)).sum() - E0d; Es = s5.energy([(A, D10), (cf, D15)])
    print('сверка, мир 245, φ = %2.0f°: плотно %.6f, секторами %.6f (расхождение %.1e)' % (phi, Ed, Es, abs(Ed - Es)), flush=True)
sea = Sea(np.arange(n)); D10 = sea.pair(ones, U); DT, DO, DA, DB = sea.pair(PT, UJ), sea.pair(PO, UJ), sea.pair(PA, UJ), sea.pair(PB, UJ)
print('море всего кристалла: меток %d, секторов %d, блоков Намбу %d, E₀ = %.3f; обода: 3.000 — %d меток, 1.146 — %d, 0.382 — %d; a = %.2f, β = %.1f   %.0f с'
      % (n, len(sea.B), len(sea.blocks), sea.E0, PC.sum(), PA.sum(), PB.sum(), A, BETA, time.time() - T0), flush=True)
PAT = [(0, 1, -1), (0, 1, 1), (-1, 1, -1), (1, 1, -1), (-1, 1, 1), (1, 1, 1), (1, -1, 1)]; nm = lambda s: '(' + ', '.join({-1: '−', 0: '0', 1: '+'}[x] for x in s) + ')'; res = {}
PAT4 = [(1, -1, 1, -1), (-1, 1, 1, -1), (1, -1, 1, 1), (-1, 1, 1, 1)]                    # обод 3.000 по типам меток: знаки ((τ, τ⁻¹), (1, 1, 1), 1.146, 0.382)
PHS = [float(x) for x in os.environ.get('PHASES', '0,90').split(',')]
def ev(phi, q):
    cf = A * BETA * np.exp(1j * np.deg2rad(phi)); res[(phi, q)] = sea.energy([(A, D10)] + [(cf * s, D_) for s, D_ in zip(q, (DT, DO, DA, DB)) if s]); return res[(phi, q)]
for phi in PHS:
    for s in PAT: print('фаза %2.0f°, знаки %s: ΔE = %.6f   %.0f с' % (phi, nm(s), ev(phi, (s[0], s[0], s[1], s[2])), time.time() - T0), flush=True)
    for q in PAT4: print('фаза %2.0f°, обод 3.000 по типам меток, знаки %s: ΔE = %.6f   %.0f с' % (phi, nm(q), ev(phi, q), time.time() - T0), flush=True)
S8 = [(a, b, 1, c) for a in (1, -1) for b in (1, -1) for c in (1, -1)]
for phi in PHS:
    e = lambda s: res[(phi, (s[0], s[0], s[1], s[2]))]
    print('фаза %2.0f°: два обода — E(0,+,+) − E(0,+,−) = %+.2e (%s знак ободов 1.146 и 0.382); общий знак: E(+,−,+) − E(−,+,−) = %+.1e' % (phi, e((0, 1, 1)) - e((0, 1, -1)),
          'противоположный' if e((0, 1, -1)) < e((0, 1, 1)) else 'одинаковый', e((1, -1, 1)) - e((-1, 1, -1))))
    print('фаза %2.0f°: внешний обод — E(+,+,−) − E(−,+,−) = %+.2e ⇒ море ставит внешний обод %s; все четыре расстановки с тремя ободами относительно чередования: %s' % (phi, e((1, 1, -1)) - e((-1, 1, -1)),
          'против 1.146 (чередование)' if e((-1, 1, -1)) < e((1, 1, -1)) else 'как 1.146 (не чередование)', ', '.join('%s %+.2e' % (nm(s), e(s) - e((-1, 1, -1))) for s in PAT[2:6])))
    J3 = lambda f: sum(e((a, 1, c)) * f(a, c) for a in (1, -1) for c in (1, -1)) / 4; J4 = lambda f: sum(res[(phi, q)] * f(q[0], q[1], q[3]) for q in S8) / 8
    print('фаза %2.0f°: попарные связи трёх ободов (E = E₀ + Σ J·s·s′, точно при знаках ±1; J > 0 — паре выгоден противоположный знак): J(3.000–0.382) = %+.5f, J(3.000–1.146) = %+.5f, J(1.146–0.382) = %+.5f'
          % (phi, J3(lambda a, c: a * c), J3(lambda a, c: a), J3(lambda a, c: c)))
    print('фаза %2.0f°: обод 3.000 по типам меток: J((τ, τ⁻¹)–0.382) = %+.5f, J((1, 1, 1)–0.382) = %+.5f, J((τ, τ⁻¹)–1.146) = %+.5f, J((1, 1, 1)–1.146) = %+.5f, J((τ, τ⁻¹)–(1, 1, 1)) = %+.5f, J(1.146–0.382) = %+.5f, четверная %+.1e'
          % (phi, J4(lambda a, b, c: a * c), J4(lambda a, b, c: b * c), J4(lambda a, b, c: a), J4(lambda a, b, c: b), J4(lambda a, b, c: a * b), J4(lambda a, b, c: c), J4(lambda a, b, c: a * b * c)))
y = Y(13.57); dat = np.array([y[8] / y[5], y[7] / y[4], y[6] / y[3]])
print('множитель лептонов при 10^13.57 по поколениям (опыт лептон/низ %s):' % ' '.join('%.3f' % x for x in dat))
for s in PAT[:6]:
    r = Ftex(1.5, s) / Ftex(-.5, s); f = dat / r
    print('   знаки %s: лептон/низ %s | нужный множитель %s | средний %.3f, разброс ×%.3f' % (nm(s), ' '.join('%.3f' % x for x in r), ' '.join('%.3f' % x for x in f), np.exp(np.log(f).mean()), np.exp(np.log(f).std())))
RT, RO = (np.outer(amp[:, t], amp[:, t]) * Nt[t] for t in (tT, tO)); F4 = lambda kap, q: schur(G + kap * (q[0] * RT + q[1] * RO + q[2] * RA + q[3] * RB)); E8 = sorted((res[(PHS[0], q)], q) for q in S8)
print('обод 3.000 по типам меток: вес семейства 5917 на ободе %.5f, из них на метках (τ, τ⁻¹) %.5f (%.1f %%), на (1, 1, 1) %.5f; восемь расстановок ((τ, τ⁻¹), (1, 1, 1), 1.146, 0.382) по энергии моря, фаза %.0f°:'
      % (RT[0, 0] + RO[0, 0], RT[0, 0], 100 * RT[0, 0] / (RT[0, 0] + RO[0, 0]), RO[0, 0], PHS[0]))
for E_, q in E8:
    r = F4(1.5, q) / F4(-.5, q); f = dat / r
    print('   по типам %s: от минимума %+.4f | лептон/низ %s | нужный множитель %s | средний %.3f, разброс ×%.3f' % (nm(q), E_ - E8[0][0], ' '.join('%.3f' % x for x in r), ' '.join('%.3f' % x for x in f), np.exp(np.log(f).mean()), np.exp(np.log(f).std())))
print('обода и море: готово   %.0f с' % (time.time() - T0))
