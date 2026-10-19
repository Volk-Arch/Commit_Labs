import os, sys
os.environ['LW'] = '16'
import twopropF as TF
print(f'δ = {TF.dl}: пар {TF.M}', flush=True)
print('(1, 1) чётный: ' + TF.fmt(TF.run(1.0, 1.0, -1, 'even', 0.08)) + '   | δ = 0.3: 0.234; Солпитер 0.186', flush=True)
