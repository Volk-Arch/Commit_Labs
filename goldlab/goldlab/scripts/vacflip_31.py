"""§300: переворот вакуума (проверка §298). Пара ν^cν^c на пустом состоянии |00000⟩ против пары на полном |11111⟩; жёсткость каналов бидублета C·b (низ) и C·b† (верх)
в море с тяжёлой парой (как §286, импульсы толстые и тонкие ×1). Ожидание: верх и низ меняются местами. Плюс счёт причины: какой канал задевает состояние вакуума."""
import os, numpy as np
_D = os.path.dirname(os.path.abspath(__file__)); os.chdir(_D); os.environ.setdefault('NP', '800')
src = open('bitsea_31.py', encoding='utf-8').read(); head = src[:src.index("R = float(os.environ.get('R'")]
g = {'__file__': os.path.abspath('bitsea_31.py'), '__name__': 'x'}; exec(head, g)
E, sample, C, b = g['E'], g['sample'], g['C'], g['b']
vac = {'пустой |00000⟩': 0, 'полный |11111⟩': 31}
X = {'C·b₅† (верх при пустом вакууме)': C @ b[4].T, 'C·b₅ (низ при пустом вакууме)': C @ b[4]}
P = sample(1.0, 1.0); F = 0.05
for vn, idx in vac.items():
    v = np.zeros(32); v[idx] = 1; MR = np.outer(v, v); R = 1e3; ER = E(P, R * MR); a = {}
    for k, M in X.items():
        touches = np.abs(M[idx]).max() > 1e-12 or np.abs(M[:, idx]).max() > 1e-12
        a[k] = (E(P, R * MR + F * M) - ER) / F ** 2
        print('вакуум %-16s канал %-30s задевает вакуум: %-3s  жёсткость %.5f' % (vn, k, 'да' if touches else 'нет', a[k]), flush=True)
    ks = list(a); print('   отношение C·b₅† / C·b₅ = %.3f' % (a[ks[0]] / a[ks[1]]), flush=True)
print('переворот вакуума: готово')
