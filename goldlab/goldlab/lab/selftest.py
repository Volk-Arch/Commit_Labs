"""САМОПРОВЕРКА: прогоняет опыты пресетом «как в документе» (или «быстро» с --quick) и сверяет с эталонами из документов.
Эталоны сняты при параметрах документа; в быстром режиме окна короче и часть чисел законно уходит в ≈/✗ (разрешение спектра).
Запуск: python -m goldlab.lab.selftest [--quick] [--only id1,id2]. Опыты — по порядку реестра (витрина, затем рабочие)."""
import sys, time
from goldlab import experiments as E
from goldlab.lab import store

QUICK_SKIP = {'pairflight31', 'pairgrav31', 'bentworld31', 'eos', 'constructor', 'ymtube31', 'clockshow31', 'pair31', 'fall11', 'nopair11', 'scatter11', 'disp11', 'vacuum11', 'color11', 'baryon11', 'slice11', 'gap11', 'chiral11', 'cov11', 'lightq11', 'adcolor_31', 'atom3d31', 'bell31', 'chanstops_31', 'dirac31', 'h2show31', 'latcheck31', 'levels31', 'li_ci31', 'lithium31', 'observer31', 'orbit_31', 'pairs31', 'poisson31', 'qcd11_31', 'qcdmps_31', 'rad31', 'rim3sea_31', 'scat31', 'schwed_31', 'schwmps_31', 'seaprof_31', 'twobody31', 'twoe31', 'twoslit31', 'wave31', 'zeeman31'}                       # долгие опыты; в быстром режиме пропускаются

def main():
    full = '--quick' not in sys.argv; only = None
    if '--only' in sys.argv: only = sys.argv[sys.argv.index('--only') + 1].split(',')
    preset = 'как в документе' if full else 'быстро'; total = {'ok': 0, 'near': 0, 'off': 0}; T0 = time.time()
    print(f'самопроверка goldlab, пресет «{preset}»' + ('' if full else ' — эталоны документа сняты на длинных окнах, ≈/✗ здесь ожидаемы у спектров'), flush=True)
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
