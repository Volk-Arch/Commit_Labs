"""Трек 3+1, блок 7: излучение атома и атомная часть лэмбовского сдвига на решётке счёта (журнал `track31-doc` §15).
Атом — как `levels31` (бесконечная решётка счёта, поле (−Δ)⁻¹, точный импульс). Фотоны — моды той же решётки: ω = |k| (точно в полосе), поперечные поляризации,
связь — та же κ (заряд тот же, что даёт Кулон).
  1) Спонтанный распад 2p → 1s: Γ = (κ ω / 2π m²) ∫dΩ_k Σ_λ |⟨1s| e^{−ik·r} ε_λ·p |2p⟩|², |k| = ω (точный элемент с импульсом решётки; без дипольного приближения);
     контроль калибровки — дипольные формы «длина» (4κω³/3)|⟨r⟩|² и «скорость» (4κ/3ω m²)|⟨p⟩|². Эталон: Γ = (2/3)⁸ κ⁵ m.
  2) Бетевский логарифм ln k₀(n) = Σ|p_nm|² Δ ln(Δ/Ry) / Σ|p_nm|² Δ — через резольвенту: Σ|p|²Δ/(Δ + k) = ‖pψ‖² − k⟨pψ|(H − E + k)⁻¹|pψ⟩, интеграл по k;
     знаменатель — тождество Σ|p|²Δ = ½⟨∇²V⟩ = 2πκ|ψ(0)|² (на решётке точно). Эталон: ln k₀(1s) = 2.984129, ln k₀(2s) = 2.811770."""
import os, sys, math, time, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.instruments.slice import *
from goldlab.instruments.lattice import *
from goldlab.physics.lattice_qm import * # приборы: ядро не трогают, подгонки нет (см. goldlab/instruments31.py)
from goldlab.physics.lattice_qm import atom_setup as setup, atom_states as states, decay_2p as decay, bethe_log as bethe
from scipy.sparse.linalg import LinearOperator, eigsh, minres, cg
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


from numpy.polynomial.legendre import leggauss


if __name__ == '__main__':
    T0 = time.time(); kap = float(os.environ.get('KAP', '0.5'))
    if os.environ.get('DEC', '1') == '1':
        fr = full_ratio(3 * kap / 8)
        print('== спонтанный распад 2p → 1s на решётке счёта, κ = %g; эталон Γ = (2/3)⁸ κ⁵ m (диполь); непрерывная вне диполя: Γ_полн/Γ_диполь = %.4f ==' % (kap, fr), flush=True)
        for a0, Ng in [tuple(map(float, s.split(':'))) for s in os.environ.get('DRUNS', '1.25:40,2:64,3:96').split(',')]:
            m = 1 / (kap * a0); Ng = int(Ng); om, Gl, Gv, Gf, w = decay(Ng, m, kap); Gr = (2 / 3) ** 8 * kap ** 5 * m
            print('a₀/ā = %.2f (окно %d): ω/ω_точн %.4f; Γ/Γ_точн: полный элемент e^{−ik·r}ε·p / непрерывный полный %.4f; диполь «длина» %.4f; «скорость» %.4f   %.0f с'
                  % (a0, Ng, om / (0.375 * m * kap * kap), Gf / Gr / fr, Gl / Gr, Gv / Gr, time.time() - T0), flush=True)
    if os.environ.get('BETHE', '1') == '1':
        print('== бетевский логарифм на решётке счёта (атомная часть лэмбовского сдвига); эталон ln k₀(1s) = 2.984129, ln k₀(2s) = 2.811770 ==', flush=True)
        for st in os.environ.get('BRUNS', '0:1.25:28,0:2:40,0:3:60').split(','):
            n, a0, Ng = st.split(':'); n = int(n); a0 = float(a0); Ng = int(Ng); m = 1 / (kap * a0)
            lk, Dl, Dn, Er = bethe(Ng, m, kap, n)
            print('%s, a₀/ā = %.2f (окно %d): ln k₀ = %.4f (эталон %.4f, %+.4f); Σ|p|²Δ на решётке %.5f, 2πκ|ψ(узел 0)|² %.5f, непрерывная 2πκ|ψ(0)|² %.5f   %.0f с'
                  % ('1s' if n == 0 else '2s', a0, Ng, lk, 2.984129 if n == 0 else 2.811770, lk - (2.984129 if n == 0 else 2.811770),
                     Dl, Dn, 2 * math.pi * kap * (m * kap) ** 3 / math.pi / (1 if n == 0 else 8), time.time() - T0), flush=True)
