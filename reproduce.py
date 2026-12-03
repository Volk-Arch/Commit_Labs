"""Единая точка воспроизводимости прикладных прототипов (ТЗ `proto.txt`) и поискового опыта по BdG-сверхпроводимости.

Запуск:
  python reproduce.py --project arbiter
  python reproduce.py --project cache
  python reproduce.py --project superconductor
  python reproduce.py --project all
"""
from __future__ import annotations

import argparse
import sys
from typing import Callable, List, Tuple


def _run_suite(title: str, tests: List[Tuple[str, Callable[[], None]]]) -> bool:
    print("=" * 78)
    print(f"  {title}")
    print("=" * 78)
    all_ok = True
    for name, fn in tests:
        try:
            fn()
            print(f"  [ok]     {name}")
        except Exception as exc:
            all_ok = False
            print(f"  [not ok] {name} -> {type(exc).__name__}: {exc}")
    print("-" * 78)
    print(f"  ИТОГ: {'ALL OK' if all_ok else 'FAILED'}")
    return all_ok


def main() -> int:
    parser = argparse.ArgumentParser(description="Воспроизводимость прототипов на причинном DAG и Z[τ]²")
    parser.add_argument(
        "--project",
        choices=("arbiter", "cache", "superconductor", "all"),
        default="all",
        help="Какой прототип прогнать (arbiter | cache | superconductor | all)",
    )
    args = parser.parse_args()

    ok = True
    if args.project in ("arbiter", "all"):
        from tests.test_arbiter import ALL_TESTS as ARB_TESTS
        ok = _run_suite("ПРОЕКТ 1: Арбитр конкурентности (CAS по причинному хешу фронтира)", ARB_TESTS) and ok

    if args.project in ("cache", "all"):
        from tests.test_cache import ALL_TESTS as CACHE_TESTS
        ok = _run_suite("ПРОЕКТ 2: Кэш с причинной инвалидацией (derived_from + обратный индекс + GC)", CACHE_TESTS) and ok

    if args.project in ("superconductor", "all"):
        from prototypes.quasicrystal_sc import run_superconductor_study
        res = run_superconductor_study()
        print("=" * 94)
        print(f"  ПОИСКОВЫЙ ОПЫТ: BdG + ДЖОЗЕФСОНОВСКИЙ СВЕРХТОК Z[τ]² vs Z² (N={res['N']}, W={res['bandwidth']}, U={res['U']})")
        print("=" * 94)
        for r in res["rows"]:
            print(f"  {r['label']:38s} | T_BKT={r['Tc_BKT']:.4f} | T_glob={r['Tc_global']:.4f} | T_onset={r['Tc_onset']:.4f} | PG={r['pseudogap_window']:.2f}x | D_s={r['Ds_lowT']:.4f}")
        r_sq, r_q = res["rows"][0], res["rows"][1]
        sc_ok = (r_q["Tc_BKT"] > 0.05) and (res["enhancement_onset"] > 1.5) and (r_q["pseudogap_window"] > r_sq["pseudogap_window"] * 1.5)
        print(f"  [{'ok' if sc_ok else 'not ok'}] Z[τ]²/Z²: T_BKT ×{res['enhancement_BKT']:.2f}, T_glob ×{res['enhancement_global']:.2f}, T_onset ×{res['enhancement_onset']:.2f} (псевдощель {r_q['pseudogap_window']:.2f}x vs {r_sq['pseudogap_window']:.2f}x)")
        print(f"  Граница: {res['honesty']}")
        ok = ok and sc_ok

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
