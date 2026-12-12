# 07. Quantum Mechanics, Interference, and Bell Inequalities

> **Canon v2 (EN)** · Code: `goldlab/instruments/closed.py`, `goldlab/world/engine/`, `goldlab/scripts/twoslit_crystal31.py`, `goldlab/scripts/observer_crystal31.py`, `goldlab/scripts/hom_crystal31.py` · Tests: `bell11`, `bell31`, `twoslit_crystal31`, `observer_crystal31`, `hom_crystal31`, `quantum10d`.

## 1. Interference, Observer/Eraser, and Hong–Ou–Mandel on the 3+1 Crystal
All foundational quantum-optics tests run directly on the sliceless causal march `ExchangeWorld.packet_march`:
- **Double slit (`twoslit_crystal31`):** coherent amplitude sum through causal slit events matches Kirchhoff diffraction (`corr = 0.982`, fringe visibility `0.975`, strictly `0.0` leakage through a closed wall — no Klein paradox).
- **Observer & quantum eraser (`observer_crystal31`):** attaching a spinor which-path tag in one slit suppresses fringes ($V^2 + D^2 \approx 1$); projecting onto $\pm y$ restores complementary fringes ($V_+ = 1.000, V_- = 0.964$).
- **Hong–Ou–Mandel (`hom_crystal31`):** indistinguishable bosons bunch at a 50/50 mass barrier (`P(1,1) → 0`), while fermions antibunch (`P(1,1) → 1`).
- **Spin-statistics (`spinstat31`):** scalar quanta are strictly bosonic (to `10⁻¹³`), while $\mathbf{16}$ spinors are fermionic.

## 2. Bell Inequality ($S = 2\sqrt{2}$) in a Closed "World + Shadow" System
In 1+1 and 3+1 (`bell11`, `bell31`, `instruments/closed.py`), the singlet pair and both measuring devices are treated as one closed crystal system with no classical hidden variables:
- Spin correlations reproduce $E(a, b) = -\cos(a - b)$ with exact unitary norm;
- CHSH reaches exactly **$S = 2\sqrt{2} = 2.8284$**, violating the classical bound `2` across all settings while preserving causal no-signaling.
