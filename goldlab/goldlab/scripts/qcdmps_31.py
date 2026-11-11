"""§369 (Д4 в 1+1): цвет SU(3) (и SU(2)) тензорными цепочками — длинные срезы, которые точная диагонализация `qcd11_31` (§367) не берёт.
Гамильтониан тот же, что в `qcd11_31` (g = 1): H = Σ w_n Σ_c (φ†_{n,c} φ_{n+1,c} + h.c.) + m Σ (−1)ⁿ n_n + Σ_n J_n (Σ_{k≤n} Q_k)² + λ·Q²_полн, w = 1/2a, J = a/2.
Узел цепочки = событие целиком: 2^N_c состояний (все цвета вместе), сохраняется число фермионов каждого цвета. Статический кварк / антикварк — узел без прыжков с 1 / N_c − 1 фермионами.
Поле раскрыто точно: Σ_n J_n (Σ_{k≤n} Q_k)² = Σ_k C_k Q_k² + 2 Σ_{k<l} C_l Q_k·Q_l, C_i = Σ_{n ≥ i} J_n (+λ) — коэффициент зависит только от правого узла, поэтому
оператор собирается вручную как автомат с 2 + N_c² + 1 каналами (без дальнодействующего взрыва): Q_k·Q_l = ½ Σ_{c≠c'} E_{cc'}(k) E_{c'c}(l) + ½ Σ_c n_{kc} n_{lc} − n_k n_l/(2N_c).
Сверка: SU(3) на 6 событиях со статическими зарядами — с точной диагонализацией `qcd11_31`. Нужна библиотека TeNPy: pip install physics-tenpy."""
import os, sys, time, warnings, logging, json, numpy as np
warnings.filterwarnings('ignore'); logging.disable(logging.CRITICAL)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tenpy.networks.site import Site
from tenpy.linalg import charges as chg
from tenpy.models.lattice import Chain
from tenpy.models.model import MPOModel
from tenpy.networks.mpo import MPOGraph
from tenpy.networks.mps import MPS
from tenpy.algorithms import dmrg
from schwed_31 import fib_lengths
T0 = time.time(); LAM = 4.0; UST = 20.0; CF = {2: 0.75, 3: 4 / 3}
ACT = int(os.environ.get('ACT', '1'))                    # 1 — одноузловой DMRG с миксером (в 8 раз быстрее двухузлового; энергия до ~10⁻⁴)
def color_site(Nc):
    """событие с N_c цветовыми модами: состояние s = Σ_c n_c 2^c; знак внутри события — по порядку цветов"""
    d = 2 ** Nc; occ = np.array([[(s >> c) & 1 for c in range(Nc)] for s in range(d)])
    leg = chg.LegCharge.from_qflat(chg.ChargeInfo([1] * Nc, ['N%d' % c for c in range(Nc)]), occ)
    site = Site(leg, [str(s) for s in range(d)])
    C = []
    for c in range(Nc):
        M = np.zeros((d, d))
        for s in range(d):
            if (s >> c) & 1: M[s ^ (1 << c), s] = (-1) ** int(occ[s, :c].sum())
        C.append(M)
    JW = np.diag((-1.0) ** occ.sum(1)); n = occ.sum(1)
    site.add_op('JW2', JW)
    for c in range(Nc):
        site.add_op('C%d' % c, C[c]); site.add_op('Cd%d' % c, C[c].T); site.add_op('N%d' % c, np.diag(occ[:, c].astype(float)))
        site.add_op('CdJW%d' % c, C[c].T @ JW); site.add_op('JWC%d' % c, JW @ C[c])
        for c2 in range(Nc):
            if c2 != c: site.add_op('E%d%d' % (c, c2), C[c].T @ C[c2])
    for o in range(Nc + 1): site.add_op('Dev%d' % o, np.diag((n - o) ** 2.0))            # штраф статическому узлу за чужое число фермионов
    site.add_op('Ntot', np.diag(n.astype(float))); site.add_op('Cas', np.diag(n * (Nc - n) * (Nc + 1) / (2 * Nc)))
    return site
def model(Nc, S, abar, m, crystal, static=()):
    """S динамических событий; static = [(после какого события, число фермионов)] — вставляются в цепочку на месте"""
    site = color_site(Nc); a = fib_lengths(S - 1, abar) if crystal else np.full(S - 1, abar); w, J = 1 / (2 * a), a / 2
    Cn = np.array([J[n:].sum() for n in range(S)]) + LAM
    kinds, pos = [], []
    for n in range(S):
        kinds.append('dyn'); pos.append(n)
        for p, o in static:
            if p == n: kinds.append(('st', o)); pos.append(n)
    L = len(kinds); lat = Chain(L, site, bc='open', bc_MPS='finite'); g = MPOGraph([site] * L, 'finite')
    for i in range(L):
        Ci = Cn[pos[i]]; g.add(i, 'IdL', 'IdR', 'Cas', Ci)
        if kinds[i] == 'dyn' and m: g.add(i, 'IdL', 'IdR', 'Ntot', m * (-1) ** pos[i])
        if kinds[i] != 'dyn': g.add(i, 'IdL', 'IdR', 'Dev%d' % kinds[i][1], UST)        # число фермионов на статическом узле H сохраняет, но знаки DMRG — нет: держим штрафом
        if i > 0:                                                                         # конец пары k < i: коэффициент C(место i)
            for c in range(Nc):
                for c2 in range(Nc):
                    if c != c2: g.add(i, 'kE%d%d' % (c, c2), 'IdR', 'E%d%d' % (c2, c), Ci)
                g.add(i, 'kN%d' % c, 'IdR', 'N%d' % c, Ci)
            g.add(i, 'kNt', 'IdR', 'Ntot', -Ci / Nc)
        if i < L - 1:                                                                     # начало пары / проход
            for c in range(Nc):
                for c2 in range(Nc):
                    if c != c2:
                        g.add(i, 'IdL', 'kE%d%d' % (c, c2), 'E%d%d' % (c, c2), 1.0)
                        if i > 0: g.add(i, 'kE%d%d' % (c, c2), 'kE%d%d' % (c, c2), 'Id', 1.0)
                g.add(i, 'IdL', 'kN%d' % c, 'N%d' % c, 1.0)
                if i > 0: g.add(i, 'kN%d' % c, 'kN%d' % c, 'Id', 1.0)
            g.add(i, 'IdL', 'kNt', 'Ntot', 1.0)
            if i > 0: g.add(i, 'kNt', 'kNt', 'Id', 1.0)
    dyn = [i for i in range(L) if kinds[i] == 'dyn']
    for q in range(S - 1):                                                                # прыжок между соседними динамическими (сквозь статические: строка JW)
        i, j = dyn[q], dyn[q + 1]
        for c in range(Nc):
            for h, (oi, oj) in enumerate((('CdJW%d' % c, 'C%d' % c), ('JWC%d' % c, 'Cd%d' % c))):
                key = 'kh%d_%d_%d' % (q, c, h); g.add(i, 'IdL', key, oi, w[q])
                for k in range(i + 1, j): g.add(k, key, key, 'JW2', 1.0)
                g.add(j, key, 'IdR', oj, 1.0)
    g.add_missing_IdL_IdR(); H = g.build_MPO(); M = MPOModel(lat, H); return M, kinds, pos
def ground(M, kinds, Nc, extra=0, chi=200):
    """основное (и первое возбуждённое) состояние; начало — вакуум сильной связи: чётные события пусты, нечётные полны"""
    full = str(2 ** Nc - 1); st = []; nd = 0
    ns = 0
    for k in kinds:
        if k == 'dyn': st.append(full if nd % 2 else '0'); nd += 1
        else: st.append('1' if ns == 0 else str((2 ** Nc - 1) ^ 1)); ns += 1              # первый статический — кварк (цвет 0), второй — антикварк (все, кроме цвета 0): поровну каждого цвета
    for e in range(extra):                                                                # +N_c кварков (барион): заполнить пустое чётное событие в середине
        idx = [i for i, k in enumerate(kinds) if k == 'dyn' and st[i] == '0']; st[idx[len(idx) // 2]] = full
    psi = MPS.from_product_state(M.lat.mps_sites(), st, bc='finite')
    pars = dict(mixer=True, active_sites=ACT, max_E_err=1e-9, trunc_params=dict(chi_max=chi, svd_min=1e-10), max_sweeps=40, min_sweeps=6)
    E0 = dmrg.run(psi, M, pars)['E']; return E0, psi
def hadrons(Nc, S, abar, m, crystal, chi=120, engine='two'):
    """мезон — первое возбуждение в секторе B = 0 (все синглеты: штраф λ), барион — основное в секторе с N_c лишними кварками; массы — разности с вакуумом"""
    M, kinds, _ = model(Nc, S, abar, m, crystal); full = str(2 ** Nc - 1)
    pars = dict(mixer=True, active_sites=ACT, max_E_err=1e-9, trunc_params=dict(chi_max=chi, svd_min=1e-10), max_sweeps=40, min_sweeps=6)
    run = (lambda p, o=None: dmrg.run(p, M, pars, **({'orthogonal_to': o} if o else {}))['E'])
    st0 = [full if n % 2 else '0' for n in range(S)]; psi0 = MPS.from_product_state(M.lat.mps_sites(), st0, bc='finite'); E0 = run(psi0)
    c = S // 2 - (S // 2) % 2; st1 = list(st0); st1[c + 1] = str((2 ** Nc - 1) ^ 1); st1[c] = '1'                     # пара: кварк цвета 0 перескочил на соседнее пустое событие
    psi1 = MPS.from_product_state(M.lat.mps_sites(), st1, bc='finite'); E1 = run(psi1, [psi0])
    stB = list(st0); stB[c] = full; psiB = MPS.from_product_state(M.lat.mps_sites(), stB, bc='finite'); EB = run(psiB)
    return E1 - E0, EB - E0, int(max(psi0.chi))
def QQ(psi, i, j, Nc):
    """⟨Q_i·Q_j⟩, i ≠ j"""
    v = 0.0
    for c in range(Nc):
        for c2 in range(Nc):
            if c != c2: v += 0.5 * psi.expectation_value_term([('E%d%d' % (c, c2), i), ('E%d%d' % (c2, c), j)], autoJW=False)
        v += 0.5 * psi.expectation_value_term([('N%d' % c, i), ('N%d' % c, j)], autoJW=False)
    return float(np.real(v - psi.expectation_value_term([('Ntot', i), ('Ntot', j)], autoJW=False) / (2 * Nc)))
def string(Nc, S, abar, m, crystal, ds, chi=200, prof=False):
    M0, k0, _ = model(Nc, S, abar, m, crystal); E0, _ = ground(M0, k0, Nc, chi=chi); a = fib_lengths(S - 1, abar) if crystal else np.full(S - 1, abar); out = []
    for d in ds:
        i = (S - 1 - d) // 2; j = i + d
        M, kinds, pos = model(Nc, S, abar, m, crystal, [(i, 1), (j, Nc - 1)]); E, psi = ground(M, kinds, Nc, chi=chi)
        iq, ib = [x for x, k in enumerate(kinds) if k != 'dyn']
        dyn = [x for x, k in enumerate(kinds) if k == 'dyn']
        qq = QQ(psi, iq, ib, Nc) / CF[Nc]; cl = sum(QQ(psi, iq, dyn[n], Nc) for n in range(max(0, i - 1), min(S, i + 2))) / CF[Nc]
        pr = [QQ(psi, iq, dyn[n], Nc) / CF[Nc] for n in range(S)] if prof else None
        out.append(dict(d=float(a[i:j].sum()), V=float(E - E0), qq=qq, cloud=cl, i=i, j=j, prof=pr, chi=int(max(psi.chi))))
        print('      d = %.2f: V = %.4f, ⟨Q_q·Q_q̄⟩/C_F = %+.2f, с морем рядом %+.2f, χ = %d   %.0f с' % (out[-1]['d'], out[-1]['V'], qq, cl, out[-1]['chi'], time.time() - T0), flush=True)
    return out
def fit_sigma(r):
    x = [t['d'] for t in r if t['qq'] < -0.5]; y = [t['V'] for t in r if t['qq'] < -0.5]
    return float(np.polyfit(x, y, 1)[0]) if len(x) >= 2 else float('nan')
if __name__ == '__main__':
    if os.environ.get('CHECK', '1') == '1':
        from qcd11_31 import Chain as EDChain, low
        for Nc, S, st in ((3, 6, [(1, 1), (4, 2)]), (2, 8, [(2, 1), (5, 1)])):
            ed = low(EDChain(Nc, S, 1.0, 0.2, True, st).H())[0][0]; M, kinds, _ = model(Nc, S, 1.0, 0.2, True, st); E, _ = ground(M, kinds, Nc)
            print('сверка SU(%d), %d событий + статические q, q̄, кристалл: точно %.6f / цепочки %.6f   %.0f с' % (Nc, S, ed, E, time.time() - T0), flush=True)
    dump = {}; ab, m = float(os.environ.get('ABAR', '1.0')), float(os.environ.get('MQ', '0.2')); S3 = int(os.environ.get('S3', '16')); chi = int(os.environ.get('CHI', '200'))
    for cr in [{'uniform': False, 'crystal': True}[x] for x in os.environ.get('MEDIA', 'uniform,crystal').split(',')]:
        print('SU(3), %d событий, ā = %.1f, m = %.2f, %s; натяжение без моря g²C_F/2 = 0.667' % (S3, ab, m, 'кристалл' if cr else 'однородно'), flush=True)
        r = string(3, S3, ab, m, cr, range(1, S3 - 3), chi=chi, prof=bool(os.environ.get('JSON'))); sg = fit_sigma(r)
        print('   натяжение, пока струна цела: %.3f ⇒ σ/(g²C_F/2) = %.2f; полка V(d) по последним трём: %.3f ± %.3f   %.0f с' % (sg, sg / (CF[3] / 2), np.mean([t['V'] for t in r[-3:]]), np.std([t['V'] for t in r[-3:]]), time.time() - T0), flush=True)
        dump['SU3_%s' % ('crystal' if cr else 'uniform')] = dict(S=S3, abar=ab, m=m, CF=CF[3], sigma=sg, pts=r)
        for par, nm in ((1, 'кварк на нечётном, антикварк на чётном'), (0, 'на событиях одной чётности'), (2, 'кварк на чётном, антикварк на нечётном')):
            sel = [t for t in r if (t['i'] % 2, t['j'] % 2) == {1: (1, 0), 0: None, 2: (0, 1)}[par] or (par == 0 and t['i'] % 2 == t['j'] % 2)]
            if sel: print('   %-40s d = %s: V = %s' % (nm, ', '.join('%.1f' % t['d'] for t in sel), ', '.join('%.3f' % t['V'] for t in sel)), flush=True)
    if os.environ.get('JSON'): json.dump(dump, open(os.environ['JSON'], 'w'), ensure_ascii=False)
    print('SU(3) тензорными цепочками: готово')
