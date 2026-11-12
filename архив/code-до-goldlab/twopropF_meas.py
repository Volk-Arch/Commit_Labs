import os
os.environ['LW'] = '20'; os.environ['MEAS'] = 'level'
import twopropF as TF, twoprop as TP
print(f'мера вершины — уровень времени: λ на событие — среднее {TP.lam_ev.mean():.3f} (прежняя 2δρ = {2 * TP.dl * TP.rho:.2f})', flush=True)
print('(1, 1) нечётный: ' + TF.fmt(TF.run(1.0, 1.0, -1, 'odd', 0.08)) + '   | Солпитер 0.425; прежняя мера 0.422', flush=True)
print('(0.6, 1.2) нечётный: ' + TF.fmt(TF.run(0.6, 1.2, -1, 'odd', 0.08)) + '   | Солпитер 0.453; прежняя мера 0.445', flush=True)
print('(1, 1) чётный: ' + TF.fmt(TF.run(1.0, 1.0, -1, 'even', 0.08)) + '   | Солпитер 0.186; прежняя мера 0.253', flush=True)
