import os
os.environ['LW'] = '16'; os.environ['MEAS'] = 'level'; os.environ['RESTART'] = '250'; os.environ['MAXR'] = '3'
import twopropF as TF, twoprop as TP
print(f'мир 16, мера — уровень времени (λ среднее {TP.lam_ev.mean():.3f}), рестарт 250', flush=True)
print('(1, 1) нечётный: ' + TF.fmt(TF.run(1.0, 1.0, -1, 'odd', 0.08)) + '   | Солпитер 0.425; мера 2δρ: 0.389 (мир 16)', flush=True)
