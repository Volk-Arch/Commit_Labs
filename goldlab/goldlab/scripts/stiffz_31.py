"""§301: связь «жёсткость → масса». Гипотеза: отклик моря входит в показатель ступени ⇒ жёсткость элементарного поворота (одна пара состояний a, b) ∝ Z(a, b) — числу пустых битов пары
(правило ступени D = 2Z, §295). Прибор §286: 5 битов, море Σ Γ_a p_a, Намбу; вакуум — пара ν^cν^c на |00000⟩ (R ≫ импульсов). Пары — все связи каналов 10 (C·Γ_A) внутри 16."""
import os, numpy as np
_D = os.path.dirname(os.path.abspath(__file__)); os.chdir(_D); os.environ.setdefault('NP', '300')
src = open('bitsea_31.py', encoding='utf-8').read(); head = src[:src.index("R = float(os.environ.get('R'")]
g = {'__file__': os.path.abspath('bitsea_31.py'), '__name__': 'x'}; exec(head, g)
E, sample, C, G = g['E'], g['sample'], g['C'], g['G']
bits = lambda i: [(i >> (4 - j)) & 1 for j in range(5)]; zeros = lambda i: 5 - sum(bits(i))
pairs = set()
for A in range(10):
    M = C @ G[A]
    for i, j in zip(*np.nonzero(np.abs(M) > 1e-12)):
        if sum(bits(i)) % 2 == 0: pairs.add((min(i, j), max(i, j)))
pairs = sorted(pairs) + [(0, 0)]
sT, st = float(os.environ.get('ST', '1')), float(os.environ.get('SN', '1'))
P = sample(sT, st); F = 0.05; v = np.zeros(32); v[0] = 1; MR = np.outer(v, v); R = 1e3
res = []
for vac in (0.0, R):
    ER = E(P, vac * MR); row = []
    for (i, j) in pairs:
        M = np.zeros((32, 32)); M[i, j] = M[j, i] = 1.0; M /= np.linalg.norm(M)
        row.append(-(E(P, vac * MR + F * M) - ER) / F ** 2)
    res.append(np.array(row))
Z = np.array([zeros(i) + zeros(j) for i, j in pairs])
print('пар (элементарных поворотов): %d; импульсы толстые ×%g, тонкие ×%g' % (len(pairs), sT, st))
for zv in sorted(set(Z)):
    s = Z == zv; print('  Z = %2d (пар %2d): жёсткость без вакуума %.4f ± %.4f;  с вакуумом ν^cν^c %.4f ± %.4f' % (zv, s.sum(), res[0][s].mean(), res[0][s].std(), res[1][s].mean(), res[1][s].std()))
ok = Z < 10
for k, nm in ((0, 'без вакуума'), (1, 'с вакуумом')):
    a, b0 = np.polyfit(Z[ok], res[k][ok], 1); r = np.corrcoef(Z[ok], res[k][ok])[0, 1]
    print('%s: χ ≈ %.4f + %.4f·Z (корреляция %.3f); χ(Z=6)/χ(Z=4) = %.3f (правило ступени: 12/8 = 1.5)' % (nm, b0, a, r, res[k][Z == 6].mean() / res[k][Z == 4].mean()))
print('жёсткость против пустых битов: готово')
