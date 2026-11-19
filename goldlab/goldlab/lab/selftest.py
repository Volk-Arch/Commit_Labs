"""САМОПРОВЕРКА: прогоняет опыты пресетом «как в документе» (или «быстро» с --quick) и сверяет с эталонами из документов.
Эталоны сняты при параметрах документа; в быстром режиме окна короче и часть чисел законно уходит в ≈/✗ (разрешение спектра).
Запуск: python -m goldlab.lab.selftest [--quick] [--only id1,id2]. Опыты — по порядку реестра (витрина, затем рабочие)."""
import sys, time
from goldlab import experiments as E
from goldlab.lab import store

QUICK_SKIP = {'cutlight31', 'pairs31_order', 'pairflight31', 'pairgrav31', 'bentworld31', 'constructor', 'clockshow31', 'pair31', 'fall11', 'nopair11', 'scatter11', 'disp11', 'vacuum11', 'color11', 'baryon11', 'slice11', 'gap11', 'chiral11', 'cov11', 'lightq11', 'chanstops_31', 'orbit_31', 'pairs31', 'poisson31', 'twobody31', 'sign31'}                       # долгие опыты; в быстром режиме пропускаются

def check_invariants():
    """Точные тождества, которые не требуют запуска длинного опыта."""
    import numpy as np
    from goldlab.physics.sm_running import coeffs, SM, SMf, SMs, bSM, BSM
    b, B = coeffs(SM, SMf, SMs)
    assert np.abs(b - bSM).max() < 1e-12 and np.abs(B - BSM).max() < 1e-12, 'коэффициенты бега СМ не совпали с эталоном'
    return float(np.abs(b - bSM).max()), float(np.abs(B - BSM).max())


def check_sign_rule(nworlds=200, nseed=60):
    """Знак-кошка по тени: координаты не меняются; k = 16 работает, k = 8 и ε = 0 — контроли."""
    import numpy as np
    from goldlab.world.core import crystal, r_for_density
    from goldlab.world.stream import longest
    from goldlab.world.sign import signs
    from goldlab.instruments.jitter import sign_jitter
    chains = []
    for h, expected in ((15.0, 33), (25.0, 57), (35.0, 79)):
        r = r_for_density(1.0, 2); X, S = crystal([(-h, h)] * 2, r, shadow=True); before = X.copy(); ch = longest(X); t = X[ch, 0]
        layers = np.unique(np.round(X[:, 0], 9)); between = layers[(layers >= t[0] - 1e-9) & (layers <= t[-1] + 1e-9)]
        signs(S, r, 20261118 + int(h))
        assert np.array_equal(X, before), 'назначение знаков изменило координаты'
        assert len(ch) == len(between) == expected, 'цепочка не проходит все слои: %d из %d' % (len(ch), len(between))
        chains.append(len(ch))
    rows = []
    for T in (10.0, 20.0, 40.0, 60.0):
        r = sign_jitter(T, nworlds=nworlds, nseed=nseed); r['T'] = T; rows.append(r)
        assert abs(r['nu'] - 1.0) < 0.35, 'дрожь знаков не пуассоновская при T = %g: ν = %.4f' % (T, r['nu'])
    r = sign_jitter(600.0, nworlds=nworlds, nseed=nseed, k=8); r['T'] = 600.0; rows.append(r)
    assert r['nu'] < 0.3, 'k = 8 обязан быть вне окна: ν = %.4f' % r['nu']
    # Точное тождество линейной кошки: seed после k шагов — сдвиг обеих координат той же матрицей.
    r = r_for_density(1.0, 2); X, S = crystal([(-5, 5)] * 2, r, shadow=True); seed = 1
    dx, dy = (seed * 0.6180339887498949) % 1.0, (seed * 0.3819660112501051) % 1.0
    for _ in range(16): dx, dy = 2 * dx + dy, dx + dy
    a = signs(S, r, seed, k=16, eps=0.0)
    b = signs(S + np.c_[np.full(len(S), dx * 2 * r), np.full(len(S), dy * 2 * r)], r, 0, k=16, eps=0.0)
    assert np.array_equal(a, b), 'линейная кошка не выполняет матричное тождество сдвига'
    rows.append(dict(exact=True))
    return chains, rows


def main():
    full = '--quick' not in sys.argv; only = None
    if '--only' in sys.argv: only = sys.argv[sys.argv.index('--only') + 1].split(',')
    preset = 'как в документе' if full else 'быстро'; total = {'ok': 0, 'near': 0, 'off': 0}; T0 = time.time()
    print(f'самопроверка goldlab, пресет «{preset}»' + ('' if full else ' — эталоны документа сняты на длинных окнах, ≈/✗ здесь ожидаемы у спектров'), flush=True)
    try:
        db, DB = check_invariants(); print(f'  ✓ коэффициенты бега СМ: max|Δb| = {db:.2g}, max|ΔB| = {DB:.2g}', flush=True)
    except AssertionError as ex:
        print(f'  ✗ {ex}', flush=True); total['off'] += 1
    try:
        chains, rows = check_sign_rule()
        print('  ✓ знак ±ħ: координаты и цепочки не изменились; L = ' + ' / '.join(map(str, chains)), flush=True)
        for r in rows:
            if r.get('exact'): print('  ✓ линейная кошка: матричный сдвиг обеих координат совпал точно', flush=True)
            else: print('  ✓ дрожь знаков: T = %g, ⟨N⟩ = %.1f, ν = %.4f, σ/√N = %.4f' % (r['T'], r['N'], r['nu'], r['sigma']), flush=True)
    except Exception as ex:
        print(f'  ✗ знак ±ħ: {type(ex).__name__}: {ex}', flush=True); total['off'] += 1
    for eid in E.REG:
        if only and eid not in only: continue
        if not full and not only and eid in QUICK_SKIP: print(f'  — {eid}: пропущен (долгий; --only {eid})', flush=True); continue
        e = E.REG[eid]; pr = dict(e['presets'].get(preset, {}))
        try:
            r = E.run(eid, pr); store.save(r, 'selftest')
        except Exception as ex:
            print(f'  ✗ {eid}: ошибка {type(ex).__name__}: {ex}', flush=True); total['off'] += 1; continue
        marks = []
        for n in r['numbers']:
            if n['status']:
                total[n['status']] += 1; sym = {'ok': '✓', 'near': '≈', 'off': '✗'}[n['status']]
                marks.append(f"{sym} {n['label']}: {n['value']:.4g} (эталон {n['expected']:.4g})" if n['value'] is not None else f"{sym} {n['label']}: —")
        print(f"  {eid} ({r['seconds']} с): " + ('; '.join(marks) if marks else 'без эталонов'), flush=True)
    print(f"итог: ✓ {total['ok']}, ≈ {total['near']}, ✗ {total['off']}; {time.time() - T0:.0f} с", flush=True)

if __name__ == '__main__':
    main()
