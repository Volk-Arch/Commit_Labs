"""Трек 3+1, Р: не портится ли решётка счёта с размером среза и плотностью (журнал `track31-doc` §12).
Для каждого среза (готовые миры slice4: ρ = 1 при R = 4.5 / 7.5 / 9, ρ = 2 при R = 7.5): из порядка — шкалирование расстояний (спектр: размерность вложения),
сопоставление узлам Z³·ā (сдвиг до узла), верность соседства (доля решёточных соседей среди 6 ближайших по порядку).
Прибор чтения (настоящие координаты — только здесь): после наилучшего поворота (Прокруст) — отклонение узла ā·n от настоящего места события, в шагах ā."""
import os, sys, math, time, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.instruments.slice import *
from goldlab.instruments.lattice import *
from goldlab.physics.lattice_qm import * # приборы: ядро не трогают, подгонки нет (см. goldlab/instruments31.py)
from goldlab.instruments.slice import lattice_check as check
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


KNOWN = {(1.0, 7.0, 4.5): 'w_r1h7R45', (1.0, 12.0, 7.5): 'w_r1h12R75', (1.0, 12.0, 9.0): 'w_r1h12', (2.0, 10.0, 7.5): 'w_r2h10'}

if __name__ == '__main__':
    T0 = time.time(); sp = os.environ.get('SCR', '.')
    for spec in os.environ.get('WORLDS', '1,7,4.5;1,12,7.5;1,12,9;2,10,7.5').split(';'):
        rho, h, R = map(float, spec.split(',')); lab = 'ρ = %g, R = %g' % (rho, R)
        p = os.path.join(sp, KNOWN.get((rho, h, R), 'none') + '.npz')
        if os.path.exists(p): z = dict(np.load(p))
        else:
            sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))); import slice4 as S4
            z = S4.build(rho, h, R, 3.0, '')
        c = check(z)
        print('%s: срез %d событий, ā = %.3f; спектр шкалирования %s; сдвиг до узла (порядок) %.3f (макс %.2f) ā; соседи по порядку = соседи решётки: %.3f; '
              'прибор: узел против настоящего места %.3f ā (внутри %.3f, макс %.2f); с масштабом ×%.3f: %.3f ā (внутри %.3f); соседи по решётке на деле в %.2f ± %.2f ā   %.0f с'
              % (lab, c['n'], c['a'], ' '.join('%.3f' % v for v in c['w']), c['disp'][0], c['disp'][1], c['fid'], c['dev'][0], c['dev'][1], c['dev'][2], c['sc'], c['dev2'][0], c['dev2'][1], c['nbd'][0], c['nbd'][1], time.time() - T0), flush=True)
