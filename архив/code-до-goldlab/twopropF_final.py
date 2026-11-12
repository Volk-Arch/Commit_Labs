import os, sys
os.environ['LW'] = '20'
import twopropF as TF, twoprop as TP
os.environ['SRC'] = 'sal'
pk = TF.run(1.0, 1.0, -1, 'even', 0.08); print(f'(1, 1) чётный, удар формой основного состояния: {TF.fmt(pk)}  | Солпитер 0.186', flush=True)
os.environ['SRC'] = ''
pk0 = TF.run(0.6, 1.2, -1, 'odd', 0.0); print(f'(0.6, 1.2) нечётный, F = 0: {TF.fmt(pk0)}', flush=True)
pk = TF.run(0.6, 1.2, -1, 'odd', 0.08); print(f'(0.6, 1.2) нечётный: {TF.fmt(pk)}  | Солпитер ' + ' '.join(f'{e - 1.8:.3f}' for e in TP.salpeter(0.6, 1.2, "odd")), flush=True)
