"""Applied golden-ratio (tau / R_d) engineering prototypes.

Isolated from goldlab core. Contains 4 head-to-head benchmarks:
  1. raytrace_golden.py    — QMC soft shadows & ambient occlusion (R_2 + Fibonacci sphere)
  2. ml_golden_hpo.py      — R_d quasi-random search for ML HPO & 6D integration
  3. hash_fibonacci.py     — Knuth Fibonacci hashing vs mask/modulo/splitmix64
  4. retry_golden_jitter.py — Anti-resonance Golden Jitter vs AWS Full/Equal/Fixed backoff
"""

from .raytrace_golden import golden_r_sequence, fibonacci_hemisphere
from .hash_fibonacci import FIB64, fibonacci_hash64
from .retry_golden_jitter import golden_jitter_delay

__all__ = [
    "golden_r_sequence",
    "fibonacci_hemisphere",
    "FIB64",
    "fibonacci_hash64",
    "golden_jitter_delay",
]
