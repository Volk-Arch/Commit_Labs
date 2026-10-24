"""Трек 3+1: масса лептона без конфайнмента — может ли электрон получить массу от одного взаимодействия (журнал `track31-doc` §31; машина `gap31`).
Уравнение щели на решётке счёта (Дирак, точный импульс, море — знак h = h₀ + Σ[Π]) с тем же правилом поля, что у кварков, но с законом КЭД: Ṽ = 4πα/q²
(кулон, мгновенный Пуассон на срезе), один заряд (C_F → 1), голая масса m = 0. У кварков (струна Ṽ = 8πσ/q⁴) щель есть при любой связи (конфайнмент).
У кулона закон масштабно-инвариантен: щель либо есть при α > α_c (и тогда M ~ Λe^{−π/√(α/α_c − 1)}), либо её нет совсем. Ищем α_c и смотрим α = 1/137."""
import os, sys, math, time, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.instruments31 import sign_h, sigma_of, alph, beta

def gap_qed(Ng, alpha, m=0.0, it=600, mix=0.5, tol=1e-9, seed=0.5):
    p = 2 * np.pi * np.fft.fftfreq(Ng, 1.0); P = np.stack(np.meshgrid(p, p, p, indexing='ij'), -1)
    if os.environ.get('KIN', 'exact') == 'wilson':                                  # локальная кинетика (§37): sin p + масса Вильсона
        rW = float(os.environ.get('RW', '1')); h0 = sum(np.sin(P[..., i])[..., None, None] * alph[i] for i in range(3)) + (m + rW * (3 - np.cos(P).sum(-1)))[..., None, None] * beta
    else: h0 = sum(P[..., i, None, None] * alph[i] for i in range(3)) + m * beta
    q2 = (P ** 2).sum(-1); Vq = np.where(q2 > 0, 4 * math.pi * alpha / np.maximum(q2, 1e-30), 0.0); Vx = np.fft.ifftn(Vq).real
    Pi = sign_h(h0 + seed * beta)
    for k in range(it):
        Pn = sign_h(h0 + sigma_of(Pi, Vx, CF=1.0)); d = np.abs(Pn - Pi).max(); Pi = mix * Pn + (1 - mix) * Pi
        if d < tol: break
    h = h0 + sigma_of(Pi, Vx, CF=1.0); Pi = sign_h(h)
    cond = -0.5 * np.real(np.einsum('ij,...ji->...', beta, Pi)).mean(); M = 0.25 * np.real(np.einsum('ij,...ji->...', beta, h))
    pm = np.sqrt(q2); low = (pm > 0) & (pm < 1.01 * pm[pm > 0].min())
    return cond, M[low].mean(), M[0, 0, 0], d, k

if __name__ == '__main__':
    T0 = time.time(); Ng = int(os.environ.get('NG', '16'))
    for a in [float(v) for v in os.environ.get('ALPHAS', '0.0072974,0.1,0.3,0.5,0.7,0.9,1.1,1.3,1.6,2.0,2.5').split(',')]:
        c, Ml, M0, d, k = gap_qed(Ng, a)
        print('α = %.4f: конденсат ⟨ψ̄ψ⟩ = %+.2e, масса на низшем импульсе M = %.2e (в узле p = 0: %.2e), невязка %.0e за %d   %.0f с' % (a, c, Ml, M0, d, k, time.time() - T0), flush=True)
