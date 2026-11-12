import os
os.environ['LW'] = '16'; os.environ['NOSELF'] = '1'
import twopropF as TF
print(f'мир 16, без самопар: пар {TF.M}', flush=True)
print('(1, 1) чётный: ' + TF.fmt(TF.run(1.0, 1.0, -1, 'even', 0.08)) + '   | с самопарами было 0.234; Солпитер 0.186', flush=True)
print('(1, 1) нечётный: ' + TF.fmt(TF.run(1.0, 1.0, -1, 'odd', 0.08)) + '   | с самопарами было 0.389; Солпитер 0.425', flush=True)
