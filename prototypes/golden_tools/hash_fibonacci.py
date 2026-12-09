"""Prototype 3: Knuth Fibonacci Hashing vs Bitmask, Prime Modulo, and SplitMix64."""

from __future__ import annotations

import time
import numpy as np
from numba import njit

FIB64 = np.uint64(11400714819323198485)  # floor(2^64 / tau)
PRIME_MOD = np.uint64(65521)


def fibonacci_hash64(keys: np.ndarray, bits: int = 16) -> np.ndarray:
    k = np.asarray(keys, dtype=np.uint64)
    with np.errstate(over="ignore"):
        return (k * FIB64) >> np.uint64(64 - bits)


@njit
def _bench_mask(keys: np.ndarray, mask: np.uint64) -> np.ndarray:
    out = np.empty(len(keys), dtype=np.uint32)
    for i in range(len(keys)):
        out[i] = keys[i] & mask
    return out


@njit
def _bench_prime(keys: np.ndarray, prime: np.uint64, mask: np.uint64) -> np.ndarray:
    out = np.empty(len(keys), dtype=np.uint32)
    for i in range(len(keys)):
        out[i] = (keys[i] % prime) & mask
    return out


@njit
def _bench_fib(keys: np.ndarray, shift: np.uint64) -> np.ndarray:
    out = np.empty(len(keys), dtype=np.uint32)
    mul = np.uint64(11400714819323198485)
    for i in range(len(keys)):
        out[i] = (keys[i] * mul) >> shift
    return out


@njit
def _bench_splitmix(keys: np.ndarray, shift: np.uint64) -> np.ndarray:
    out = np.empty(len(keys), dtype=np.uint32)
    c1, c2 = np.uint64(0xBF58476D1CE4E5B9), np.uint64(0x94D049BB133111EB)
    for i in range(len(keys)):
        z = keys[i]
        z = (z ^ (z >> np.uint64(30))) * c1
        z = (z ^ (z >> np.uint64(27))) * c2
        z = z ^ (z >> np.uint64(31))
        out[i] = z >> shift
    return out


@njit
def _linear_probe_avg(buckets: np.ndarray, m: int) -> float:
    used = np.zeros(m, dtype=np.uint8)
    mask = m - 1
    total = 0
    for i in range(len(buckets)):
        slot = int(buckets[i]) & mask
        probes = 1
        while used[slot]:
            slot = (slot + 1) & mask
            probes += 1
        used[slot] = 1
        total += probes
    return total / len(buckets)


def _eval_dist(buckets: np.ndarray, m: int) -> dict:
    counts = np.bincount(buckets, minlength=m)
    exp = len(buckets) / m
    return {
        "max_chain": int(counts.max()),
        "chi2_norm": float(np.sum((counts - exp) ** 2 / max(exp, 1e-12)) / m),
        "avg_probes": float(_linear_probe_avg(buckets, m)),
    }


def run_benchmark() -> dict:
    bits, m = 16, 1 << 16
    n = int(m * 0.70)
    mask, shift = np.uint64(m - 1), np.uint64(64 - bits)
    rng = np.random.default_rng(7)
    datasets = {
        "sequential (0..N)": np.arange(n, dtype=np.uint64),
        "aligned_ptr (x16)": np.arange(n, dtype=np.uint64) * np.uint64(16) + np.uint64(0x7FF00000),
        "page_aligned (x4096)": np.arange(n, dtype=np.uint64) * np.uint64(4096),
        "timestamps (x1000ms)": np.uint64(1730000000000) + np.arange(n, dtype=np.uint64) * np.uint64(1000),
        "random_u64": rng.integers(0, np.uint64(1 << 63), size=n, dtype=np.uint64),
    }

    s = datasets["random_u64"]
    _ = _bench_mask(s, mask), _bench_prime(s, PRIME_MOD, mask), _bench_fib(s, shift), _bench_splitmix(s, shift)
    _ = _linear_probe_avg(_bench_fib(s, shift), m)

    big = rng.integers(0, np.uint64(1 << 63), size=2_000_000, dtype=np.uint64)
    speeds = {}
    for name, fn in [
        ("bitmask", lambda k: _bench_mask(k, mask)),
        ("prime_mod", lambda k: _bench_prime(k, PRIME_MOD, mask)),
        ("fibonacci", lambda k: _bench_fib(k, shift)),
        ("splitmix64", lambda k: _bench_splitmix(k, shift)),
    ]:
        t0 = time.perf_counter()
        for _ in range(5):
            _ = fn(big)
        speeds[name] = ((time.perf_counter() - t0) / 5.0) * 1e9 / len(big)

    print("=== [3] Fibonacci Hashing vs Bitmask / Prime / SplitMix64 (65,536 buckets, 70% load) ===")
    print(
        f"  Speed (Numba, 2M keys): bitmask={speeds['bitmask']:.2f} ns | "
        f"fibonacci={speeds['fibonacci']:.2f} ns | splitmix64={speeds['splitmix64']:.2f} ns | "
        f"prime_mod={speeds['prime_mod']:.2f} ns"
    )
    print(f"  {'Pattern':21s} | {'bitmask (max/prb)':17s} | {'prime (max/prb)':17s} | {'splitmix (max/prb)':18s} | {'FIBONACCI (max/prb)':24s}")
    print("  " + "-" * 106)

    res = {"speeds_ns": speeds, "patterns": {}}
    for pname, keys in datasets.items():
        rm = _eval_dist(_bench_mask(keys, mask), m)
        rp = _eval_dist(_bench_prime(keys, PRIME_MOD, mask), m)
        rs = _eval_dist(_bench_splitmix(keys, shift), m)
        rf = _eval_dist(_bench_fib(keys, shift), m)
        res["patterns"][pname] = {"bitmask": rm, "prime_mod": rp, "splitmix64": rs, "fibonacci": rf}
        print(
            f"  {pname:21s} | {rm['max_chain']:5d} / {rm['avg_probes']:9.2f} | "
            f"{rp['max_chain']:5d} / {rp['avg_probes']:9.2f} | "
            f"{rs['max_chain']:5d} / {rs['avg_probes']:9.2f}  | "
            f"{rf['max_chain']:5d} / {rf['avg_probes']:9.2f} (chi2={rf['chi2_norm']:.2f})"
        )
    return res


if __name__ == "__main__":
    run_benchmark()
