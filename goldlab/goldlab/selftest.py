"""САМОПРОВЕРКА: прогоняет опыты пресетом «как в документе» (или «быстро» с --quick) и сверяет с эталонами из документов.
Эталоны сняты при параметрах документа; в быстром режиме окна короче и часть чисел законно уходит в ≈/✗ (разрешение спектра).
Запуск: python -m goldlab.selftest [--quick] [--only id1,id2]. Каждый прогон сохраняется в runs/ (тег selftest)."""
import sys, time
from . import experiments as E, store

ORDER = ['world', 'clock', 'light_point', 'bell', 'slice_rt', 'nonabelian', 'dispersion', 'charge_force', 'atom11', 'hydrogen11',
         'light31', 'coulomb31', 'geom_charge', 'hydrogen31', 'color', 'pair',
         'onebody_long', 'dirac_walk', 'field11', 'onerule', 'pauli_atom', 'helium_field', 'lithium_scf', 'whytau', 'nonull', 'lightspin', 'orderatom', 'heliumorder', 'pairexchange', 'pairnorm', 'vectorvertex', 'lithiumnew', 'eos', 'pairensemble', 'spin31', 'ens31', 'pauli31', 'grow31', 'fuzzy31', 'ladder31', 'lightatom31', 'energyatom31', 'hinvatom31', 'ordercone31', 'boxorder31', 'massive31', 'rules31', 'atomorder31', 'chaingeom31', 'observers31', 'algebra31', 'domain31', 'localrule31', 'density31', 'phase31', 'spinflip31', 'cornerspin31', 'moving31', 'twobody31', 'abcorner11', 'helium31', 'gauge31', 'phasonmass11', 'geomatom11', 'pairgeo11', 'h2vertex11', 'h2phase11', 'schwinger11', 'nopair11', 'color11', 'baryon11', 'vacuum11', 'scatter11', 'disp11', 'kappa11', 'lightq11', 'h2ao11', 'gap11', 'slice11', 'cov11', 'chiral11', 'same31', 'tail31', 'atom31s', 'mol31s', 'poisson31', 'count31', 'dirac31', 'gap31', 'baryon31', 'latcheck31', 'levels31', 'twoe31', 'scat31', 'wave31', 'rad31', 'nucleon31', 'ym31', 'gamma31', 'clock31', 'zeeman31', 'slicelaw31', 'ylaw31', 'atom3d31', 'h2show31', 'scatshow31', 'twoslit31', 'observer31', 'hom31', 'bell31', 'schwslice11', 'onen11', 'ymtube31', 'clockshow31', 'arrow31', 'lepton31', 'su3_31', 'glueball31', 'doublers31', 'vacpol31', 'localkin31', 'arith31', 'classes31', 'wall31', 'inner31', 'phason31', 'gen31', 'chiral31', 'aoki31', 'aoki2f31', 'patterns31', 'gen_a4_31', 'holo31', 'n1_31', 'charges31', 'icosian31', 'nbhd31', 'w1_31', 'w2_31', 'unify31', 'where31', 'ai5_31', 'w4_31', 'dc31', 'w5_31', 'tree31', 'd1_31', 'w6_31', 'worldgen31', 'k3_31', 'k6_31', 'k5_31', 'k2_31', 'k5b_31', 'k4_31', 'k6b_31', 'ga1_31', 'ga2_31', 'ga3_31', 'ga4_31', 'b2_31', 'b3_31', 'b4_31', 'b5_31', 'ga5_31', 'g1_31', 'b6_31', 'g2_31', 'g3_31', 'ytop31', 'g4_31', 'b7_31', 'g5_31', 'k10_31', 'k10c_31', 'k10dw_31', 'k10p_31', 'k10s_31', 'k10m_31', 'd3b_31', 'bd31', 'bd2_31', 'bd5_31', 'bd6_31', 'gold31', 'g6_31', 'k10z_31', 'bdcone2_31', 'bdcone3_31', 'core31', 'seam31', 'sakh31', 'cone31', 'cone4_31', 'cone4f_31', 'cone4g_31', 'conecr31', 'tt31', 'cone4cr_31', 'ttw31', 'gw31', 'k7a_31', 'gen2_31', 'k7c_31', 'k7c6_31', 'rscan_31', 'evac_31', 'gmass_31', 'chir6_31', 'color6_31', 'gen7_31', 'so4_31', 'sec6_31', 'ene6_31', 'flux6_31', 'fluxm_31', 'fluxcol_31', 'score31', 'ind10_31', 'ind10f_31', 'ind10w_31', 'ev4_31', 'vp4_31', 'alpha10_31', 'alpha2_31', 'engine_h31', 'engine_coll31', 'engine_h2_31', 'engine_h2b_31', 'engine_p31', 'engine_h2c_31', 'nucleon_hf31', 'bob31', 'lithium31', 'engine_h2d_31', 'li_ci31', 'lamb31', 'sandbox31', 'scenes31', 'objects31', 'recoil31', 'scenes2_31', 'scenes3_31']
QUICK_SKIP = {'alpha2_31', 'alpha10_31', 'ind10w_31', 'ind10f_31', 'fluxcol_31', 'flux6_31', 'fluxm_31', 'ene6_31', 'so4_31', 'sec6_31', 'k7c_31', 'rscan_31', 'evac_31', 'k10z_31', 'k10m_31', 'k10s_31', 'k10p_31', 'k10dw_31', 'k10_31', 'ga5_31', 'g2_31', 'scenes2_31', 'g4_31', 'scenes3_31', 'k4_31', 'scenes31', 'sandbox31', 'k3_31', 'lamb31', 'tree31', 'li_ci31', 'engine_h2d_31', 'lithium31', 'ai5_31', 'engine_h2c_31', 'nucleon_hf31', 'engine_h2b_31', 'icosian31', 'nbhd31', 'n1_31', 'gen_a4_31', 'holo31', 'patterns31', 'engine_coll31', 'engine_h2_31', 'glueball31', 'ymtube31', 'clockshow31', 'schwslice11', 'onen11', 'bell31', 'observer31', 'atom3d31', 'h2show31', 'twoslit31', 'ylaw31', 'slicelaw31', 'clock31', 'zeeman31', 'gamma31', 'ym31', 'nucleon31', 'wave31', 'rad31', 'latcheck31', 'levels31', 'twoe31', 'scat31', 'baryon31', 'gap31', 'dirac31', 'spin31', 'count31', 'poisson31', 'mol31s', 'atom31s', 'tail31', 'same31', 'chiral11', 'slice11', 'cov11', 'gap11', 'h2ao11', 'lightq11', 'kappa11', 'pair', 'lithium_scf', 'pairexchange', 'pairnorm', 'vectorvertex', 'lithiumnew', 'eos', 'pairensemble', 'spin31', 'ens31', 'pauli31', 'grow31', 'fuzzy31', 'ladder31', 'lightatom31', 'energyatom31', 'hinvatom31', 'massive31', 'rules31', 'atomorder31', 'observers31', 'domain31', 'density31', 'phase31', 'spinflip31', 'cornerspin31', 'moving31', 'twobody31', 'helium31', 'gauge31', 'geomatom11', 'pairgeo11', 'h2vertex11', 'h2phase11', 'schwinger11', 'nopair11', 'color11', 'baryon11', 'vacuum11', 'scatter11', 'disp11'}                       # долгий (GMRES); в быстром режиме пропускается

def main():
    full = '--quick' not in sys.argv; only = None
    if '--only' in sys.argv: only = sys.argv[sys.argv.index('--only') + 1].split(',')
    preset = 'как в документе' if full else 'быстро'; total = {'ok': 0, 'near': 0, 'off': 0}; T0 = time.time()
    print(f'самопроверка goldlab, пресет «{preset}»' + ('' if full else ' — эталоны документа сняты на длинных окнах, ≈/✗ здесь ожидаемы у спектров'), flush=True)
    for eid in ORDER:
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
