"""Таблица масс в языке кристалла: показатели ступеней по сортам. Опыт раскладывается на 10- и 15-части (лептон = a + 3b/2, низ = a − b/2); лестница верха m_u и 10-части низа a_d
по поколениям k = 0, 1, 2 (третье, второе, первое) ищется в виде τ^(−D·k): D_u, D_d из обеих ступеней; среднее (D_u + D_d)/2 сравнивается с 10 (объём 10-мерного шара, §254),
разность — с 5. Затем таблица девяти масс при m = κ′·τ^(D_sort·(2−k))·(1 − c·b·x_k) с x = A15/A10 по ободам (знак Галуа, masstable3: +0.059, −0.523, +0.965), b = −1 (коэффициент 1),
c = −1/2 (кварки), +3/2 (лептоны), верх без 15-части; κ′ — лог-среднее по шести кваркам (лептоны — проверка, общий множитель лептон/кварк зависит от масштаба).
Запуск из goldlab: PYTHONUTF8=1 python checks/masstable5_31.py [MASSES=GUT|MZ DU=12.5 DD=7.5]"""
import os, numpy as np
TAU = (1 + 5 ** 0.5) / 2; M = os.environ.get('MASSES', 'GUT')
EXP = {'u': [85000, 300, 0.6], 'd': [1000, 20, 1.0], 'l': [1600, 95, 0.46]} if M == 'GUT' else {'u': [170000, 620, 1.3], 'd': [2860, 55, 2.7], 'l': [1750, 103, 0.49]}
EXP = {s: np.array(v, float) for s, v in EXP.items()}; x = np.array([0.059, -0.523, 0.965])
ad = (3 * EXP['d'] + EXP['l']) / 4; bd = (EXP['l'] - EXP['d']) / 2
Du = np.log(EXP['u'][:-1] / EXP['u'][1:]) / np.log(TAU); Dd = np.log(ad[:-1] / ad[1:]) / np.log(TAU); Dl = np.log(EXP['l'][:-1] / EXP['l'][1:]) / np.log(TAU); Ddr = np.log(EXP['d'][:-1] / EXP['d'][1:]) / np.log(TAU)
print('массы %s. Показатели ступеней (τ^D на поколение), ступени 3→2, 2→1: верх D_u = %s; 10-часть низа a_d D_d = %s (сырой низ %s, лептоны %s); b_d/a_d = %s' % (
    M, ' '.join('%.2f' % v for v in Du), ' '.join('%.2f' % v for v in Dd), ' '.join('%.2f' % v for v in Ddr), ' '.join('%.2f' % v for v in Dl), ' '.join('%+.3f' % v for v in bd / ad)))
print('   средние по ступеням: D_u = %.2f, D_d = %.2f; (D_u + D_d)/2 = %.2f (10 = объём шара), D_u − D_d = %.2f; среднегеометрическая ступень верх×a_d: ×%.0f, ×%.0f (τ¹⁰ = %.0f)' % (
    Du.mean(), Dd.mean(), (Du.mean() + Dd.mean()) / 2, Du.mean() - Dd.mean(), np.sqrt(EXP['u'][0] / EXP['u'][1] * ad[0] / ad[1]), np.sqrt(EXP['u'][1] / EXP['u'][2] * ad[1] / ad[2]), TAU ** 10))
k = np.arange(3)
for DU, DD in ((float(os.environ.get('DU', '12.5')), float(os.environ.get('DD', '7.5'))), (12, 8), (Du.mean(), Dd.mean())):
    fu = TAU ** (DU * (2 - k)); fd = TAU ** (DD * (2 - k)) * (1 + 0.5 * x); fl = TAU ** (DD * (2 - k)) * np.abs(1 - 1.5 * x)
    kap = np.exp(np.mean(np.log(np.r_[EXP['u'] / fu, EXP['d'] / fd]))); kl = np.exp(np.mean(np.log(EXP['l'] / fl)))
    mu, md, ml = kap * fu, kap * fd, kap * fl
    print(' D_u = %.2f, D_d = %.2f: κ′ = %.2f МэВ (по кваркам); модель/опыт: верх %s; низ %s; лептоны %s (общий лептонный множитель κ′_l/κ′ = %.2f); ошибка по кваркам ×%.2f, по девяти ×%.2f' % (
        DU, DD, kap, ' '.join('%.2f' % v for v in mu / EXP['u']), ' '.join('%.2f' % v for v in md / EXP['d']), ' '.join('%.2f' % v for v in ml / EXP['l']), kl / kap,
        np.exp(np.sqrt(np.mean(np.log(np.r_[mu / EXP['u'], md / EXP['d']]) ** 2))), np.exp(np.sqrt(np.mean(np.log(np.r_[mu / EXP['u'], md / EXP['d'], ml / EXP['l']]) ** 2)))))
    print('    массы модели (МэВ): верх %s; низ %s; лептоны %s' % (' '.join('%.3g' % v for v in mu), ' '.join('%.3g' % v for v in md), ' '.join('%.3g' % v for v in ml)))
