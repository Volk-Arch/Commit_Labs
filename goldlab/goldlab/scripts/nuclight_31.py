"""Нуклон в 1+1 при лёгких кварках: барион и мезон SU(2) и SU(3) тензорными цепочками на длинных срезах (продолжение `nucleon11_31`, §370; тот же гамильтониан — `qcdmps_31`).
Мишень — известный результат непрерывной теории (не наш): КХД₂ с одним лёгким ароматом (m ≪ g) = синус-Гордон с β² = 4π/N_c, M_π/M_B = 2 sin(π/(2(2N_c − 1))):
SU(2) — барион/мезон = 1 (точная симметрия при любом m), SU(3) — барион/мезон = τ = 1.618.
Состояния те же, что в `qcdmps_31.hadrons`: вакуум, мезон — первое возбуждение в секторе B = 0 (ортогонально вакууму), барион — основное состояние с N_c лишними кварками.
Отличие от `hadrons` одно: лестница χ. Каждое следующее χ стартует с состояния предыдущего, и массы печатаются на каждой ступени — проверка обрезки идёт в том же прогоне
(§370: при мелком шаге малое χ завышает барион и даёт ложное «почти τ»).
Запуск: NC=3 MQ=0.05 ABAR=0.5 SIZES=32,40,48 CHIS=120,240,400 python nuclight_31.py   [MEDIA=uniform|crystal; MASS=hop — масса перекосом прыжков (см. ladder); JSON=файл — дописать строки результата; QUICK=1 — сверка с `hadrons` на 8 событиях;
SUMMARY=файл — таблицы из накопленных строк: сходимость по χ и предел по длине (частица в ящике: E² = M² + c/S²; для сравнения — линейно по 1/S², как в §370)]
Нужна библиотека TeNPy: pip install physics-tenpy. Счёт на процессоре; одна нить на процесс (несколько точек считаются рядом)."""
import os, sys, time, json, math
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(_v, '1')
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qcdmps_31 as Q
from qcdmps_31 import model, hadrons, ACT, MPS, dmrg
T0 = time.time(); TAU = (1 + 5 ** .5) / 2
def limits(Ss, Es):
    """предел по длине из энергий E(S): по E² = M² + c/S² (частица в ящике, импульс ~ π/длина) и по E = M + c/S² (как в §370); None, если точек меньше двух"""
    if len(Ss) < 2: return None, None
    x = 1 / np.array(Ss, float) ** 2; E = np.array(Es, float); m2 = np.polyfit(x, E ** 2, 1)[-1]; return (math.sqrt(m2) if m2 > 0 else float('nan')), float(np.polyfit(x, E, 1)[-1])
def summary(path):
    rows = [json.loads(l) for l in open(path, encoding='utf-8') if l.strip()]; pts = {}
    for r in rows: pts.setdefault((r.get('hop', False), r['Nc'], r['crystal'], r['m'], r['abar']), {}).setdefault(r['S'], {})[r['chi']] = (r['meson'], r['baryon'])
    for (hp, Nc, cr, m, ab), bs in sorted(pts.items()):
        tgt = 1.0 if Nc == 2 else TAU; print('SU(%d) %s, m = %.2f, ā = %.2f (мишень барион/мезон %.3f):' % (Nc, 'масса перекосом прыжков' if hp else ('кристалл' if cr else 'однородно, масса m(−1)ⁿ'), m, ab, tgt))
        for S in sorted(bs):
            cs = sorted(bs[S]); print('   %2d событий (длина %.1f): %s' % (S, S * ab, '; '.join('χ = %d — мезон %.5f, барион %.5f, отношение %.4f' % (c, bs[S][c][0], bs[S][c][1], bs[S][c][1] / bs[S][c][0]) for c in cs)))
        for c in sorted({c for S in bs for c in bs[S]}):
            Ss = [S for S in sorted(bs) if c in bs[S]]
            if len(Ss) < 2: continue
            (mp2, mp1), (mb2, mb1) = limits(Ss, [bs[S][c][0] for S in Ss]), limits(Ss, [bs[S][c][1] for S in Ss])
            print('   χ = %d, длина → ∞ по событиям %s: E² = M² + c/S² — мезон %.4f, барион %.4f, отношение %.3f; линейно по 1/S² — мезон %.4f, барион %.4f, отношение %.3f'
                  % (c, ', '.join(map(str, Ss)), mp2, mb2, mb2 / mp2, mp1, mb1, mb1 / mp1))
def ladder(Nc, S, abar, m, crystal, chis, log=None, hop=False):
    """массы мезона и бариона при растущем χ: [(χ, мезон, барион, наибольшая связь вакуума / мезона / бариона, секунды)].
    hop — масса не потенциалом m(−1)ⁿ, а перекосом прыжков: шаги по очереди ā/(1 + δ) и ā/(1 − δ), δ = m·ā (щель свободных кварков δ/ā = m; на краях — сильные связи)"""
    if hop:
        f0 = Q.fib_lengths; Q.fib_lengths = lambda n, ab: np.array([ab / (1 + m * ab * (-1) ** i) for i in range(n)])
        try: M, kinds, _ = model(Nc, S, abar, 0.0, True)
        finally: Q.fib_lengths = f0
    else: M, kinds, _ = model(Nc, S, abar, m, crystal)
    full = str(2 ** Nc - 1); sites = M.lat.mps_sites()
    st0 = [full if n % 2 else '0' for n in range(S)]; c = S // 2 - (S // 2) % 2
    st1 = list(st0); st1[c + 1] = str((2 ** Nc - 1) ^ 1); st1[c] = '1'                      # пара: кварк цвета 0 перескочил на соседнее пустое событие
    stB = list(st0); stB[c] = full                                                          # барион: N_c лишних кварков на пустом событии в середине
    p0, p1, pB = (MPS.from_product_state(sites, st, bc='finite') for st in (st0, st1, stB)); out = []
    for chi in chis:
        t1 = time.time(); pars = lambda: dict(mixer=True, active_sites=ACT, max_E_err=1e-9, trunc_params=dict(chi_max=chi, svd_min=1e-10), max_sweeps=40, min_sweeps=6)
        E0 = dmrg.run(p0, M, pars())['E']; E1 = dmrg.run(p1, M, pars(), orthogonal_to=[p0])['E']; EB = dmrg.run(pB, M, pars())['E']
        out.append((chi, float(E1 - E0), float(EB - E0), int(max(p0.chi)), int(max(p1.chi)), int(max(pB.chi)), time.time() - t1))
        if log: log(out[-1])
    return out
if __name__ == '__main__':
    if os.environ.get('SUMMARY'): summary(os.environ['SUMMARY']); sys.exit()
    if os.environ.get('QUICK') == '1':                                                      # сверка: лестница из одной ступени должна дать то же, что hadrons (§370: 0.9446 / 0.9953)
        mp, mb, ch = hadrons(3, 8, 1.0, 0.2, False, chi=100); r = ladder(3, 8, 1.0, 0.2, False, (60, 100))
        print('сверка с hadrons, SU(3), 8 событий, ā = 1.0, m = 0.20, χ = 100: мезон %.4f / %.4f, барион %.4f / %.4f (hadrons / лестница 60 → 100); на ступени χ = 60: %.4f, %.4f   %.0f с'
              % (mp, r[1][1], mb, r[1][2], r[0][1], r[0][2], time.time() - T0), flush=True)
        r0 = ladder(2, 12, 0.5, 0.0, False, (40, 80)); r = ladder(2, 12, 0.5, 0.05, False, (40, 80))
        print('SU(2), 12 событий, ā = 0.5, χ = 80: при m = 0 мезон %.5f, барион %.5f, барион/мезон %.5f (симметрия мезон — барион на решётке точна только при нулевой массе); при m = 0.05 — %.5f, %.5f, %.4f (массовый член m(−1)ⁿ её нарушает)   %.0f с'
              % (r0[1][1], r0[1][2], r0[1][2] / r0[1][1], r[1][1], r[1][2], r[1][2] / r[1][1], time.time() - T0), flush=True)
        rh = ladder(2, 12, 0.5, 0.05, False, (40, 80), hop=True)
        print('SU(2), 12 событий, ā = 0.5, χ = 80, масса перекосом прыжков (δ = m·ā, m = 0.05): мезон %.5f, барион %.5f, барион/мезон %.5f — с прыжками симметрия коммутирует, она точна при любой массе   %.0f с'
              % (rh[1][1], rh[1][2], rh[1][2] / rh[1][1], time.time() - T0), flush=True)
        print('нуклон, лёгкие кварки: готово   %.0f с' % (time.time() - T0)); sys.exit()
    Nc = int(os.environ.get('NC', '3')); m = float(os.environ.get('MQ', '0.05')); ab = float(os.environ.get('ABAR', '0.5')); cr = os.environ.get('MEDIA', 'uniform') == 'crystal'; hop = os.environ.get('MASS') == 'hop'
    med = 'масса перекосом прыжков' if hop else ('кристалл' if cr else 'однородно')
    Ss = [int(x) for x in os.environ.get('SIZES', '32,40,48').split(',')]; chis = [int(x) for x in os.environ.get('CHIS', '120,240,400').split(',')]; rows = {}
    for S in Ss:
        def log(r, S=S):
            print('   SU(%d) %s ā = %.2f, m = %.2f, %2d событий, χ = %3d: мезон %.5f, барион %.5f, барион/мезон %.4f (связи %d / %d / %d)   %.0f с' % (Nc, med, ab, m, S, r[0], r[1], r[2], r[2] / r[1], r[3], r[4], r[5], time.time() - T0), flush=True)
            if os.environ.get('JSON'): open(os.environ['JSON'], 'a', encoding='utf-8').write(json.dumps(dict(Nc=Nc, m=m, abar=ab, crystal=cr, hop=hop, S=S, chi=r[0], meson=r[1], baryon=r[2], chi0=r[3], chi1=r[4], chiB=r[5], sec=r[6])) + '\n')
        for r in ladder(Nc, S, ab, m, cr, chis, log, hop): rows.setdefault(r[0], []).append((S, r[1], r[2]))
    for chi in chis:
        rr = rows[chi]
        if len(rr) < 2: continue
        x = 1 / np.array([r[0] for r in rr], float) ** 2; mp = np.polyfit(x, [r[1] for r in rr], 1)[-1]; mb = np.polyfit(x, [r[2] for r in rr], 1)[-1]
        print('SU(%d) %s ā = %.2f, m = %.2f, χ = %d ⇒ длина → ∞ (по 1/S², события %s): мезон %.4f, барион %.4f, барион/мезон %.4f; мишень %.3f'
              % (Nc, med, ab, m, chi, ', '.join(str(r[0]) for r in rr), mp, mb, mb / mp, 1.0 if Nc == 2 else TAU), flush=True)
    print('нуклон, лёгкие кварки: готово   %.0f с' % (time.time() - T0))
