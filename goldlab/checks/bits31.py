"""Т2: показатель ступени поколений из таблицы битов (§60/§285). Правило-кандидат: D = 2·Z, Z — число нулевых битов в двух состояниях, которые связывает поворот
(у каждого состояния 5 битов: три тонких | два слабых). Верх u_L 100|10 → u^c 110|00, низ d_L 100|01 → d^c 110|11, e_L 111|01 → e^c 000|11, ν_L 111|10 → ν^c 000|00,
пара ν^cν^c — одно состояние дважды. Печать: Z и D по сортам, среднее по 16 состояниям; таблица девяти масс при D = 2Z (как masstable5_31); качели: m_ν ∝ m_D²/M_R
по поколениям против Δm²; то же для варианта D = 2.5·(Z − 1) (12.5 / 7.5). Запуск из goldlab: PYTHONUTF8=1 python checks/bits31.py [MASSES=GUT|MZ]"""
import os, itertools, numpy as np
TAU = (1 + 5 ** 0.5) / 2
PAIRS = {'верх u': ('100|10', '110|00'), 'низ d': ('100|01', '110|11'), 'электрон e': ('111|01', '000|11'), 'нейтрино ν (Дирак)': ('111|10', '000|00'), 'пара ν^cν^c (Майорана)': ('000|00', '000|00')}
Z = {k: sum(s.count('0') for s in v) for k, v in PAIRS.items()}
print('нули битов в паре состояний Z, показатель D = 2Z (вариант 2.5·(Z−1)):')
for k, v in PAIRS.items(): print('   %-24s %s → %s: Z = %2d, D = %2d (%.1f)' % (k, v[0], v[1], Z[k], 2 * Z[k], 2.5 * (Z[k] - 1)))
states = [''.join(b) for b in itertools.product('01', repeat=5)]; even = [s for s in states if s.count('1') % 2 == 0]
print('   среднее число нулей на состояние: все 32 — %.2f, чётные 16 (спинор 16) — %.2f ⇒ на пару %.1f, D̄ = %.0f (объём 10-мерного шара)' % (np.mean([s.count('0') for s in states]), np.mean([s.count('0') for s in even]), 2 * np.mean([s.count('0') for s in even]), 4 * np.mean([s.count('0') for s in even])))
M = os.environ.get('MASSES', 'GUT'); EXP = {'u': [85000, 300, 0.6], 'd': [1000, 20, 1.0], 'l': [1600, 95, 0.46]} if M == 'GUT' else {'u': [170000, 620, 1.3], 'd': [2860, 55, 2.7], 'l': [1750, 103, 0.49]}
EXP = {s: np.array(v, float) for s, v in EXP.items()}; x = np.array([0.059, -0.523, 0.965]); k = np.arange(3)
for nm, (DU, DD, DM) in (('D = 2Z', (12, 8, 20)), ('D = 2.5(Z−1)', (12.5, 7.5, 22.5))):
    fu = TAU ** (DU * (2 - k)); fd = TAU ** (DD * (2 - k)) * (1 + 0.5 * x); fl = TAU ** (DD * (2 - k)) * np.abs(1 - 1.5 * x)
    kap = np.exp(np.mean(np.log(np.r_[EXP['u'] / fu, EXP['d'] / fd]))); mu, md, ml = kap * fu, kap * fd, kap * fl
    err6 = np.exp(np.sqrt(np.mean(np.log(np.r_[mu / EXP['u'], md / EXP['d']]) ** 2))); kl = np.exp(np.mean(np.log(EXP['l'] / fl)))
    Dnu = 2 * DU - DM; r = TAU ** Dnu
    m3 = 50.1; m2 = m3 / r; m1 = m2 / r; dm21 = m2 ** 2 - m1 ** 2; dm31 = m3 ** 2 - m1 ** 2
    print('%s (%s): D_u = %g, D_d = %g, D_M = %g; κ′ = %.2f МэВ; кварки модель/опыт: верх %s, низ %s (ошибка ×%.2f); лептоны %s при общем множителе %.2f' % (
        nm, M, DU, DD, DM, kap, ' '.join('%.2f' % v for v in mu / EXP['u']), ' '.join('%.2f' % v for v in md / EXP['d']), err6, ' '.join('%.2f' % v for v in kl * fl / EXP['l']), kl / kap))
    print('   качели: m_ν ∝ m_D²/M_R ∝ τ^(−(2D_u − D_M)k) = τ^(−%gk): ступень ×%.2f (опыт √(Δm²₃₁/Δm²₂₁) = %.2f при m₁ ≈ 0); при m₃ = 50.1 мэВ: m₂ = %.2f, m₁ = %.2f мэВ, Δm²₂₁ = %.2e (опыт 7.42e-05), Δm²₃₁ = %.2e (опыт 2.51e-03), Σ = %.1f мэВ' % (
        Dnu, r, (2.51e-3 / 7.42e-5) ** 0.5, m2, m1, dm21 * 1e-6, dm31 * 1e-6, m1 + m2 + m3))
