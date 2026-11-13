"""Форма незнания кромки (журнал track31-doc §501, §504; пункт плана «Λ»). Наблюдатель не знает своей тени ⇒ не знает, в каком из миров кристалла он стоит (сдвиг окна,
ориентация решётки). По этому ансамблю число пар через кромку его прошлого (молекулы Доу — Соркина) разбросано. Закон Λ ∝ 1/A требует, чтобы разброс рос как сама площадь
(согласованное незнание: разброс/среднее → const); если он растёт медленнее (разброс ∝ среднее^γ, γ < 1), закон из порядка не следует. Первый счёт (T = 6, 10, 14,
120 миров): разброс/среднее 0.71, 0.50, 0.37 — γ ≈ 0.66, но доля нулей и «слои кристалла» дают тяжёлый хвост; нужен ход на больших T.
  1. Кромка ромба (сфера радиуса T/2): по мирам — среднее, разброс, разброс/среднее, асимметрия, эксцесс, доля нулей; γ — наклон ln(разброс) от ln(среднего).
  2. Контроль — плоский горизонт (Риндлер) поперечника L: тот же ход по площади L².
  3. Что это значит для Λ: при незнании ΔN = разброс (колокол, λ·ΔN = ½) Λ·A = 4π/((ā/ℓ_P)²·n)·(среднее/разброс); вывод — при каком γ закон 1/A и какое число.
Запуск (расчётная сессия, процессов — по числу ядер):  TS=6,10,14,20,28 LS=8,12,16,24 NSEED=400 PROC=16 python edgespread31.py
Итог печатается и пишется в work/edgespread31.npz (по T и L — счёт по мирам)."""
import os, sys, math, time, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from multiprocessing import Pool
from goldlab.instruments.unit import molecules_edge, molecules, unit, N_MOL

TS = [float(v) for v in os.environ.get('TS', '6,10,14').split(',')]; LS = [float(v) for v in os.environ.get('LS', '8,12').split(',') if v]
NSEED = int(os.environ.get('NSEED', '120')); PROC = int(os.environ.get('PROC', str(os.cpu_count() or 1))); CHUNK = 10
WORK = os.environ.get('GOLDLAB_WORK', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'work')); os.makedirs(WORK, exist_ok=True)

def edge_job(a): T, s0 = a; return molecules_edge(T=T, D=2.5, nseed=CHUNK, S0=5000 + s0)[2]
def rind_job(a): L, s0 = a; return molecules('crystal', 1.0, L=L, D=3.0, nseed=CHUNK, S0=9000 + s0)[2]
def stats(Ns):
    Ns = np.asarray(Ns, float); m, s = Ns.mean(), Ns.std(); z = (Ns - m) / s if s > 0 else Ns * 0
    return dict(mean=m, std=s, rel=s / m, skew=(z ** 3).mean(), kurt=(z ** 4).mean() - 3, zero=(Ns == 0).mean(), n=len(Ns))
def gamma(rows):
    if len(rows) < 2: return float('nan'), float('nan')
    x = np.log([r['mean'] for r in rows]); y = np.log([r['std'] for r in rows]); g, c = np.polyfit(x, y, 1); return g, c

if __name__ == '__main__':
    T0 = time.time(); out = {}; K = 4 * math.pi / (unit()['a'] ** 2 * N_MOL)
    with Pool(PROC) as pool:
        for tag, sizes, job, lab in (('edge', TS, edge_job, 'кромка ромба, T'), ('rind', LS, rind_job, 'плоский горизонт, L')):
            rows = []
            for S in sizes:
                Ns = sum(pool.map(job, [(S, k * CHUNK) for k in range(NSEED // CHUNK)]), []); out['%s_%g' % (tag, S)] = np.array(Ns); st = stats(Ns); rows.append(st)
                print('%s = %-5g  миров %4d  среднее %8.1f  разброс %7.1f  разброс/среднее %.3f  (1/√среднее %.3f)  асимм. %+.2f  эксцесс %+.2f  нулей %.3f   %.0f с'
                      % (lab, S, st['n'], st['mean'], st['std'], st['rel'], 1 / math.sqrt(max(st['mean'], 1e-9)), st['skew'], st['kurt'], st['zero'], time.time() - T0), flush=True)
            g, _ = gamma(rows)
            print('   %s: разброс ∝ среднее^γ, γ = %.3f  (1 — согласованное незнание, закон Λ ∝ 1/A; 0.5 — независимые пары, Λ ∝ 1/√A)' % (lab.split(',')[0], g), flush=True)
            if tag == 'edge' and rows:
                r = rows[-1]; print('   Λ при «незнание = разброс» (колокол) на самом большом T: Λ·A = %.3f·(среднее/разброс) = %.2f; данные Λ·A_max = 4.20 (§499)' % (K, K / r['rel']), flush=True)
    np.savez(os.path.join(WORK, 'edgespread31.npz'), **out); print('записано: work/edgespread31.npz   %.0f с' % (time.time() - T0))
