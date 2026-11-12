"""§389: нуклон в 1+1 на САМОМ кристалле — барион и мезон SU(3) (контроль SU(2)) с массой перекосом прыжков (§387), звенья — слово Фибоначчи (τ : 1, среднее ā).
Длины звеньев: a_n = a_n^(Фибоначчи) / (1 + δ·(−1)ⁿ), δ = m·ā — та же масса, что в `nuclight_31`, поверх узора кристалла. Симметрия мезон — барион у SU(2) (B₊ = Σ(−1)ⁿ a†₁a†₂)
коммутирует с прыжками при любых длинах ⇒ на кристалле контроль обязан дать 1 точно. Вопросы: (1) нет ли «ловушек» (при массе m(−1)ⁿ барион садился на выгодные места узора, §370);
(2) куда идёт барион/мезон SU(3) на кристалле против однородного (§387: шаг 0.5, m = 0.2 — 1.55 / 1.575 / 1.589 на 16 / 24 / 32 событиях).
Запуск: NC=3 MQ=0.2 ABAR=0.5 SIZES=16,24 CHIS=120,240 MEDIA=crystal|uniform python crysnuc_31.py  [JSON=файл — дописать строки]"""
import os, sys, time, json, numpy as np
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(_v, '1')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qcdmps_31 as Q
from qcdmps_31 import model, ACT, MPS, dmrg
from schwed_31 import fib_lengths as FIB
T0 = time.time()
def free_gap(S, abar, m, crystal):
    """щель свободного кварка (без поля): наименьший |уровень| цепочки прыжков w_n = 1/(2a_n) и место его моды; у однородного среза → m при S → ∞"""
    a = (FIB(S - 1, abar) if crystal else np.full(S - 1, abar)) / (1 + m * abar * (-1.0) ** np.arange(S - 1)); w = 1 / (2 * a)
    e, U = np.linalg.eigh(np.diag(w, 1) + np.diag(w, -1)); i = int(np.argmin(np.abs(e))); p = U[:, i] ** 2; return abs(e[i]), float(p @ np.arange(S)), 1 / float((p ** 2).sum())
def ladder(Nc, S, abar, m, crystal, chis):
    d = m * abar
    Q.fib_lengths = lambda n, ab: (FIB(n, ab) if crystal else np.full(n, ab)) / (1 + d * (-1.0) ** np.arange(n))
    try: M, kinds, _ = model(Nc, S, abar, 0.0, True)
    finally: Q.fib_lengths = FIB
    full = str(2 ** Nc - 1); sites = M.lat.mps_sites(); st0 = [full if n % 2 else '0' for n in range(S)]; c = S // 2 - (S // 2) % 2
    st1 = list(st0); st1[c + 1] = str((2 ** Nc - 1) ^ 1); st1[c] = '1'; stB = list(st0); stB[c] = full
    p0, p1, pB = (MPS.from_product_state(sites, st, bc='finite') for st in (st0, st1, stB)); out = []
    for chi in chis:
        pars = lambda: dict(mixer=True, active_sites=ACT, max_E_err=1e-9, trunc_params=dict(chi_max=chi, svd_min=1e-10), max_sweeps=40, min_sweeps=6)
        E0 = dmrg.run(p0, M, pars())['E']; E1 = dmrg.run(p1, M, pars(), orthogonal_to=[p0])['E']; EB = dmrg.run(pB, M, pars())['E']
        nB = [float(x) for x in pB.expectation_value('Ntot')] if Nc == 3 else None                # где сидит барион: избыток заполнения над вакуумом
        n0 = [float(x) for x in p0.expectation_value('Ntot')] if Nc == 3 else None
        out.append(dict(chi=chi, meson=float(E1 - E0), baryon=float(EB - E0), prof=(np.array(nB) - np.array(n0)).round(3).tolist() if nB else None))
        if nB: pr = np.clip(out[-1]['prof'], 0, None); out[-1]['centre'] = float(pr @ np.arange(S) / pr.sum())
        print('   SU(%d) %-9s ā = %.2f, m = %.2f, %2d событий, χ = %3d: мезон %.4f, барион %.4f, барион/мезон %.4f%s   %.0f с' % (Nc, 'кристалл' if crystal else 'однородно', abar, m, S, chi, out[-1]['meson'], out[-1]['baryon'], out[-1]['baryon'] / out[-1]['meson'], '; барион сидит у события %.1f (старт — %d)' % (out[-1]['centre'], c) if nB else '', time.time() - T0), flush=True)
    return out
if __name__ == '__main__':
    Nc = int(os.environ.get('NC', '3')); m = float(os.environ.get('MQ', '0.2')); ab = float(os.environ.get('ABAR', '0.5')); cr = os.environ.get('MEDIA', 'crystal') == 'crystal'
    print('щель свободного кварка (без поля), m = %.2f, ā = %.2f: ' % (m, ab) + '; '.join('%d событий — однородно %.3f, кристалл %.3f (мода у события %.1f, ширина %.0f)' % ((n_, free_gap(n_, ab, m, False)[0]) + free_gap(n_, ab, m, True)) for n_ in (16, 24, 32, 64, 128)), flush=True)
    for S in [int(x) for x in os.environ.get('SIZES', '16,24').split(',')]:
        r = ladder(Nc, S, ab, m, cr, [int(x) for x in os.environ.get('CHIS', '120,240').split(',')])
        if os.environ.get('JSON'):
            with open(os.environ['JSON'], 'a', encoding='utf-8') as f:
                for x in r: f.write(json.dumps(dict(Nc=Nc, m=m, abar=ab, crystal=cr, S=S, **x), ensure_ascii=False) + '\n')
    print('нуклон на кристалле: готово')
