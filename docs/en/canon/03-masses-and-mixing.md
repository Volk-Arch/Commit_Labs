# 03. Fermion Mass Ladder, Neutrinos, and Mixing

> **Canon v2 (EN)** · Code: `goldlab/instruments/masses.py`, `goldlab/instruments/thin_families.py`, `goldlab/instruments/spinor10.py` · Tests: `masses_31`, `ckmedge_31`.

## 1. Unified Crystal Mass Ladder
Mass is the turn frequency of a causal chain at deep events ($m = \theta \cdot p$). An elementary bivector turn $\exp(\Gamma_a\Gamma_b)$ changes two planes and requires a pair of deep copies ($\tau^{-10}$ each $\implies \tau^{-20}$ base). For generation $a \in \{0, 1, 2\}$ (3rd, 2nd, 1st), difference planes $F$, and occupied slots $f$:
$$n(F, f, a) = 20(1 + a) + 10 F + (4 - 2a) f.$$
- Within generations, scales are fixed by geometric turn counts $C(k)$ over 5917, 245, and 13 thin labels ($C(0):C(1):C(2) = 1504.4:50.59:1$).
- Up-type quarks ($u, c, t$) read from the opposite end of the scale iterator ($u_k = \tau^{24 - 20k} d_{10, 2-k}$); down-quark / lepton splitting comes from the Schur complement of three $\mathbf{15}$ rims ($3.000, 3\tau^{-2}, \tau^{-2}$) with Clebsch factors $-1/2$ (quarks) and $+3/2$ (leptons).
- Charged leptons and heavy Majorana neutrinos carry the orbit factor $\lambda_L = 2/\tau$.

## 2. Nine Charged Fermions (Zero Free Parameters)
At the reading scale $L_{\text{READ}} = \lg(M_G \tau^{-20})$ ($4.306\times 10^{13}\text{ GeV}$) with exact $\rho^* = \tau^{-3}$:
- **Mean model / experiment ratio (`u, c, t, d, s, b, e, μ, τ`):** **`1.0048`** (`+0.48%`).
- **Logarithmic RMS spread:** **`1.45%`** (`×1.0145`, worst deviation `2.5%`).
- Running invariant $(\mu/e)/(s/d) = 10.6$ vs experiment `10.61 ± 0.2`.

## 3. Type-I Seesaw Neutrinos
Right-handed Majorana masses $M_R(k) = 2 M_G \tau^{-20} \lambda_L \tau^{-20k}$ give $M_3 = 1.064\times 10^{14}$, $M_2 = 7.037\times 10^9$, $M_1 = 4.652\times 10^5\text{ GeV}$. With Dirac Yukawas matching up-type quarks (1-loop Weinberg operator factor `0.752`):
- **$m_{\nu 3} = 0.04993\text{ eV}$** (exp `0.0501 eV`, `−0.34%`);
- **$m_{\nu 2} = 0.00842\text{ eV}$**, $m_{\nu 1} \approx 0.5\text{ meV}$;
- **$\Delta m^2_{21}/\Delta m^2_{31} = 0.02834$** (exp `0.0295`);
- **Normal ordering** and **$\sum m_\nu \approx 59\text{ meV}$** (testable by DESI / Euclid / JUNO).

## 4. CKM & PMNS Mixing
- **Quarks (CKM):** edge direction rule (`ckmedge_31`, amplitude $\tau^{-5}$) reproduces all 6 elements $V_{us}, V_{cb}, V_{ub}, V_{td}, V_{ts}, J$ within `2–13%` of PDG.
- **Neutrinos (PMNS):** $\theta_{12}\approx 30^\circ$, $\theta_{23}\approx 46^\circ$, $\theta_{13}\approx 9^\circ$ (exp `33°/49°/8.6°`, $|J|\approx 0.03$).
