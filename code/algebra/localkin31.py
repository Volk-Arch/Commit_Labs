"""Блок 7, хвост §36: кварки и лептон на локальной кинетике — граница «киральность против локальности» (журнал `track31-doc` §37).
Машины `gap31` (кварки, струна 8πσ/q⁴, C_F) и `lepton31` (кулон 4πα/q², один заряд) при двух кинетиках: точный импульс (киральный, нелокальный — стандарт 3+1)
и Вильсон (локальный: sin p + масса r·Σ(1 − cos p), удвоители тяжёлые — как оператор порядка с ближайшим слоем, §35; для отклика моря нужен именно такой, §36).
Читаем: масса лептона в p = 0 от собственного заряда (голая масса 0) и конденсат кварков (минус свободное море той же кинетики) при двух шагах a√σ."""
import os, sys, math, time, subprocess, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
if __name__ == '__main__':
    T0 = time.time(); here = os.path.dirname(os.path.abspath(__file__))
    for kin in ('exact', 'wilson'):
        env = dict(os.environ, KIN=kin, NG='16', ALPHAS='0,0.0072974,0.1,0.5', PYTHONIOENCODING='utf-8', PYTHONUTF8='1')
        out = subprocess.run([sys.executable, os.path.join(here, 'lepton31.py')], capture_output=True, text=True, encoding='utf-8', env=env).stdout
        import re
        rows = re.findall(r'α = ([0-9.]+): .*?в узле p = 0: ([-0-9.e+]+)\)', out)
        print('лептон, кинетика %s: масса в p = 0 от собственного заряда при α = %s: %s   %.0f с' % (kin, ', '.join(a for a, _ in rows), ', '.join('%.2e' % float(m) for _, m in rows), time.time() - T0), flush=True)
    os.environ['KIN'] = 'exact'
    from goldlab import instruments31 as I
    for kin in ('exact', 'wilson'):
        os.environ['KIN'] = kin; res = []
        for asq in (0.5, 0.35):
            sig = asq ** 2; Ng = int(round(8 / asq)); Pi, cond, Ms, P, h0, Vx, d = I.gap(Ng, sig, 0.0)
            c0 = -0.5 * np.real(np.einsum('ij,...ji->...', I.beta, I.sign_h(h0))).mean(); res.append((asq, (cond - c0) / sig ** 1.5))
        print('кварки, кинетика %s: конденсат на цвет (минус свободное море) при a√σ = %s: %s σ^{3/2}   %.0f с' % (kin, ', '.join('%.2f' % a for a, _ in res), ', '.join('%+.4f' % c for _, c in res), time.time() - T0), flush=True)
