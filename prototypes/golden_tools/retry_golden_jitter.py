"""Prototype 4: Golden Jitter for Retries & Cron Scheduling (Anti-Thundering-Herd)."""

from __future__ import annotations

import math
import numpy as np

TAU = (1.0 + math.sqrt(5.0)) / 2.0
INV_TAU = 1.0 / TAU
INV_TAU2 = 1.0 / (TAU * TAU)


def golden_jitter_delay(client_id: int | np.ndarray, attempt: int, base: float = 2.0, cap: float = 20.0):
    """Deterministic anti-resonance retry delay in [0, min(cap, base * 2^attempt))."""
    window = min(cap, base * (2.0 ** attempt))
    phase = (client_id * INV_TAU + attempt * INV_TAU2) % 1.0
    return window * phase


def _simulate_outage(
    strategy: str,
    n_clients: int = 5000,
    capacity_rps: int = 300,
    max_attempts: int = 8,
    base: float = 2.0,
    cap: float = 20.0,
    seed: int = 0,
) -> dict:
    rng = np.random.default_rng(seed)
    dt = 0.1
    cap_tick = int(capacity_rps * dt)
    t_max = 60.0
    n_ticks = int(t_max / dt)
    cids = np.arange(n_clients, dtype=np.int64)

    if strategy == "fixed":
        next_t = np.full(n_clients, base, dtype=np.float64)
    elif strategy == "aws_equal":
        next_t = base * 0.5 + rng.random(n_clients) * (base * 0.5)
    elif strategy == "aws_full":
        next_t = rng.random(n_clients) * base
    elif strategy == "golden":
        next_t = golden_jitter_delay(cids, 0, base=base, cap=cap)
    else:
        raise ValueError(strategy)

    attempts = np.zeros(n_clients, dtype=np.int32)
    done = np.zeros(n_clients, dtype=bool)
    failed = np.zeros(n_clients, dtype=bool)
    finish_t = np.full(n_clients, t_max, dtype=np.float64)
    arrivals = np.zeros(n_ticks, dtype=np.int32)
    total_reqs = 0

    for tick in range(n_ticks):
        t_now = (tick + 1) * dt
        due = np.flatnonzero((~done) & (~failed) & (next_t <= t_now))
        n_due = len(due)
        arrivals[tick] = n_due
        total_reqs += n_due
        if n_due == 0:
            if np.all(done | failed):
                break
            continue

        if n_due <= cap_tick:
            done[due] = True
            finish_t[due] = t_now
        else:
            perm = rng.permutation(due)
            ok, rej = perm[:cap_tick], perm[cap_tick:]
            done[ok] = True
            finish_t[ok] = t_now
            attempts[rej] += 1
            failed[rej[attempts[rej] >= max_attempts]] = True
            retry = rej[attempts[rej] < max_attempts]
            if len(retry) > 0:
                att = attempts[retry]
                win = np.minimum(cap, base * (2.0 ** att))
                if strategy == "fixed":
                    delay = win
                elif strategy == "aws_equal":
                    delay = win * 0.5 + rng.random(len(retry)) * (win * 0.5)
                elif strategy == "aws_full":
                    delay = rng.random(len(retry)) * win
                else:
                    delay = win * ((retry * INV_TAU + att * INV_TAU2) % 1.0)
                next_t[retry] = t_now + delay

    rps_1s = np.convolve(arrivals, np.ones(10, dtype=np.int32), mode="valid")
    ok_t = finish_t[done]
    return {
        "peak_rps": int(rps_1s.max()) if len(rps_1s) else 0,
        "amp": total_reqs / n_clients,
        "failed_pct": float(np.mean(failed) * 100.0),
        "p99_s": float(np.percentile(ok_t, 99)) if len(ok_t) else t_max,
        "recovery_s": float(ok_t.max()) if len(ok_t) else t_max,
    }


def _bench_cron_desync(n_workers: int = 1000, period_s: int = 60, n_seeds: int = 50) -> dict:
    rand_peaks = []
    for s in range(n_seeds):
        bins = np.floor(np.random.default_rng(500 + s).random(n_workers) * period_s).astype(int)
        rand_peaks.append(int(np.bincount(bins, minlength=period_s).max()))
    wids = np.arange(n_workers, dtype=np.int64)
    g_counts = np.bincount(np.floor(((wids * INV_TAU) % 1.0) * period_s).astype(int), minlength=period_s)
    return {
        "ideal": n_workers / period_s,
        "sync_peak": n_workers,
        "random_peak_mean": float(np.mean(rand_peaks)),
        "random_peak_max": int(np.max(rand_peaks)),
        "golden_peak": int(g_counts.max()),
        "golden_min": int(g_counts.min()),
    }


def run_benchmark() -> dict:
    print("=== [4A] Retry Storm Recovery (5,000 clients, cap=300 RPS, base=2.0s, cap=20s, 15 seeds) ===")
    out = {}
    for st in ("fixed", "aws_equal", "aws_full", "golden"):
        runs = [_simulate_outage(st, seed=100 + s) for s in range(15)]
        agg = {
            "peak_rps": float(np.mean([r["peak_rps"] for r in runs])),
            "peak_rps_max": int(np.max([r["peak_rps"] for r in runs])),
            "amp": float(np.mean([r["amp"] for r in runs])),
            "failed_pct": float(np.mean([r["failed_pct"] for r in runs])),
            "p99_s": float(np.mean([r["p99_s"] for r in runs])),
            "recovery_s": float(np.mean([r["recovery_s"] for r in runs])),
        }
        out[st] = agg
        print(
            f"  {st:10s} | peak_RPS={agg['peak_rps']:6.0f} (max {agg['peak_rps_max']:4d}) | "
            f"amp={agg['amp']:.2f}x | failed={agg['failed_pct']:5.2f}% | "
            f"p99={agg['p99_s']:5.2f}s | rec={agg['recovery_s']:5.2f}s"
        )
    cron = _bench_cron_desync()
    print("\n=== [4B] Periodic Cron Desynchronization (1,000 workers, 60s period, ideal=16.7 req/s) ===")
    print(
        f"  Synchronized: {cron['sync_peak']} req/s | "
        f"Random offset: mean={cron['random_peak_mean']:.1f}, worst={cron['random_peak_max']} req/s | "
        f"Golden phase: {cron['golden_peak']} req/s (min={cron['golden_min']}, spread={cron['golden_peak']-cron['golden_min']})"
    )
    return {"outage": out, "cron": cron}


if __name__ == "__main__":
    run_benchmark()
