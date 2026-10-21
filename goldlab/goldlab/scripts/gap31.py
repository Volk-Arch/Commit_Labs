"""Трек 3+1, блок 6: лёгкие кварки — уравнение щели и мезоны в покое на узлах счёта (журнал `track31-doc` §10). Машина 1+1 (gap11, chiral11) без изменений:
  кинетика — Дирак α·p + βm с точным импульсом решётки счёта (синк: k во всей зоне |k_i| < π/ā, без двойников);
  взаимодействие — конфайнмент (−Δ)⁻² того же оператора: Ṽ(q) = 8πσ/q⁴ (q ≠ 0), цвет — C_F = 4/3 (лестница, большое N_c в смысле Хартри — Фока);
  вакуум — Π = sign(h), h = h₀ + Σ, Σ(p) = (C_F/2)∫Ṽ(p − q)Π(q) (свёртка — Фурье по периодической решётке); расходящаяся часть Σ ∝ Π(p) (бесконечная масса
  одиночного кварка — конфайнмент) с Π коммутирует и знак моря не меняет;
  мезоны в покое — TDHF по импульсам: пинок iγ5 (псевдоскаляр) или 1 (скаляр), частоты отклика = массы (низшая псевдоскалярная — пион; при m = 0 → 0, Голдстоун).
Единицы — шаг ā = 1 (решётка счёта); σ задаёт масштаб: сравнение при разных a√σ (непрерывный предел — a√σ → 0)."""
import os, sys, math, time, numpy as np
__import__('sys').path.insert(0, __import__('os').path.abspath(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), '..', '..')))
from goldlab.instruments31 import *   # приборы: см. goldlab/instruments31.py
from goldlab.instruments31 import gap_setup as setup, tdhf_mesons as tdhf, pion_mass as pion


if __name__ == '__main__' and os.environ.get('PION', '0') == '1':
    T0 = time.time(); asq = float(os.environ.get('ASQ', '0.5')); sig = asq ** 2; Ng = int(round(float(os.environ.get('LSQ', '8')) / asq)); sq = math.sqrt(sig)
    Pi0, c0, Ms, *_ = gap(Ng, sig, 0.0)
    print('m = 0, a√σ = %.2f, решётка %d³: конденсат на цвет %+.4f σ^{3/2}; sinφ(0) = %.3f   %.0f с' % (asq, Ng, c0 / sig ** 1.5, Ms[0, 0, 0], time.time() - T0), flush=True)
    for mm, T in [(0.003, 1200), (0.01, 600), (0.03, 400), (0.1, 400)]:
        w = pion(Pi0, Ng, sig, mm * sq, T) / sq; print('пион: m/√σ = %.3f — m_π/√σ = %.4f, m_π²/m = %.2f   %.0f с' % (mm, w, w * w / mm, time.time() - T0), flush=True)

if __name__ == '__main__' and os.environ.get('PION', '0') != '1':
    T0 = time.time(); Lsq = float(os.environ.get('LSQ', '8'))
    for asq in [float(v) for v in os.environ.get('ASQ', '0.5,0.35,0.25').split(',')]:             # a√σ: шаг решётки счёта в единицах √σ; коробка L√σ фиксирована
        sig = asq ** 2; Ng = int(round(Lsq / asq))
        Pi, cond, Ms, P, h0, Vx, d = gap(Ng, sig, 0.0)
        print('m = 0, a√σ = %.2f (σ = %.4f, решётка %d³, L√σ = %.1f): невязка %.1e; конденсат на цвет ⟨ψ̄ψ⟩/σ^{3/2} = %+.4f; sinφ при |p| ≈ 0: %.3f   %.0f с'
              % (asq, sig, Ng, Ng * asq, d, cond / sig ** 1.5, Ms[0, 0, 0], time.time() - T0), flush=True)
        if os.environ.get('TD', '1') == '1':
            for m in [float(v) for v in os.environ.get('MS', '0,0.05').split(',')]:
                Pm, cm, *_r = gap(Ng, sig, m * math.sqrt(sig), Pi0=Pi); _, _, _, P2, h02, Vx2, _ = gap(Ng, sig, m * math.sqrt(sig), it=1, Pi0=Pm)
                ps = tdhf(Pm, h02, Vx2, 'ps', T=float(os.environ.get('TT', '30')) / asq, dt=0.05)
                print('   m/√σ = %.2f: псевдоскаляр — частоты отклика /√σ: %s   %.0f с' % (m, ' '.join('%.3f(%.2f)' % (w / math.sqrt(sig), a) for w, a in ps), time.time() - T0), flush=True)
