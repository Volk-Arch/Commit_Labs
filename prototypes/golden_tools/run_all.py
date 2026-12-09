"""Run all 4 Golden Ratio (tau / R_d) engineering prototypes head-to-head."""

from __future__ import annotations

import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from prototypes.golden_tools import (
    hash_fibonacci,
    ml_golden_hpo,
    raytrace_golden,
    retry_golden_jitter,
)


def main():
    t0 = time.perf_counter()
    print("=" * 88)
    print("  GOLDEN TOOLS — 4 APPLIED PROTOTYPES (HEAD-TO-HEAD BENCHMARKS)")
    print("=" * 88)
    raytrace_golden.run_benchmark(save_png=True)
    print()
    ml_golden_hpo.run_benchmark()
    print()
    hash_fibonacci.run_benchmark()
    print()
    retry_golden_jitter.run_benchmark()
    print("=" * 88)
    print(f"All 4 prototypes completed in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
