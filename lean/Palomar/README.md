# Palomar Submission Package — `(3+1)D` Lorentzian Golden Quasicrystal (`Z[τ]⁴`)

Self-contained Lean 4 (`v4.37.1`, `module` system, zero external dependencies, zero `sorry` in proof modules) package formatted for [Palomar Registry](https://palomar-registry.org/).

## Contents

- `Challenge.lean` — small, human-auditable statement surface (177 lines, 0 imports beyond Lean core) declaring 7 theorems on the `(3+1)D` golden cut-and-project quasicrystal over `Z[τ]⁴`:
  1. `GoldenQuasicrystal.no_null_elements_ztau` — $N(x) = 0 \iff x = 0$ in $\mathbb{Z}[\tau]$ (infinite descent mod 5).
  2. `GoldenQuasicrystal.aperiodic_no_window_period_4d` — strict `(3+1)D` aperiodicity for any bounded Galois shadow window.
  3. `GoldenQuasicrystal.shadow_form_positive_definite` — $-\sigma(Q_{3,1}(e)) > 0$ in $\mathbb{R}$ for every nonzero $e \in \mathbb{Z}[\tau]^4$ (pure integer inequalities, no reals/floats).
  4. `GoldenQuasicrystal.golden_boosts_31_bijections` — $\det\Lambda_\tau = \tau^2 - \tau = 1$, shadow rotation $\tau^{-2} + \tau^{-1} = 1$, and exact bijectivity of all three axial boosts $\Lambda_{\tau,x}, \Lambda_{\tau,y}, \Lambda_{\tau,z}$ ($\cosh\eta_0 = \tau$).
  5. `GoldenQuasicrystal.golden_boosts_31_preserve_interval_and_shadow` — exact preservation of both $Q_{3,1}$ and $-\sigma(Q_{3,1})$ under $\Lambda_{\tau,x}, \Lambda_{\tau,y}, \Lambda_{\tau,z}$ and cyclic spatial permutation $C_{xyz}$.
  6. `GoldenQuasicrystal.golden_boosts_nonabelian_thomas_wigner` — strict non-commutativity $\Lambda_{\tau,x}\Lambda_{\tau,y} \neq \Lambda_{\tau,y}\Lambda_{\tau,x}$ and joint invariance of the discrete Thomas–Wigner commutator.
  7. `GoldenQuasicrystal.golden_boost_infinite_order` — $\Lambda_{\tau,x}^n \neq \mathrm{id}$ for all $n \ge 1$.
- `GoldenQuasicrystal/` (`Ring.lean`, `Positivity.lean`, `Lorentz31.lean`) — complete constructive/integer-arithmetic proof development.
- `Solution.lean` — connects all 7 advertised theorems to their proved counterparts.
- `comparator.json` — Palomar Comparator configuration (`permitted_axioms: ["propext", "Quot.sound", "Classical.choice"]`).
- `formalization.yaml` — `formalization.yaml` v0.4 metadata.

## Local Build & Verification

```bash
cd lean/Palomar
lake build
```

On Linux (with `bubblewrap` installed, as in GitHub Actions):

```bash
cd lean/Palomar
lake comparator --config comparator.json --paranoid
```

## Palomar Submission Paths

When submitting `Volk-Arch/Commit_Labs` at [submit.palomar-registry.org](https://submit.palomar-registry.org/):

- **Project path:** `lean/Palomar`
- **Comparator config path:** `lean/Palomar/comparator.json`
- **Formalization metadata path:** `lean/Palomar/formalization.yaml`
