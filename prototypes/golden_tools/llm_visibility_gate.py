"""Live LLM Visibility Gate Experiment (LM Studio + WaveMemory).

Tests inserting the parameter-free top-2 visibility metric:
    V_t = (p1 - p2) / p1 = 1 - exp(-(z1 - z2))
directly into a standard OpenAI-compatible LLM flow (no retraining, no T tuning).
"""

from __future__ import annotations

import json
import math
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "wavememory"))
from wavememory import HolographicMemory  # noqa: E402

UPSTREAM = "http://127.0.0.1:1234/v1/chat/completions"
MODEL = "qwen/qwen3-8b"

KNOWN_QA = [
    ("What is the capital of Japan? Answer with just the city name.", "Tokyo"),
    ("What is the chemical symbol for Gold? Answer with just the symbol.", "Au"),
    ("What planet is known as the Red Planet? Answer with one word.", "Mars"),
    ("Who wrote 'War and Peace'? Answer with just the surname.", "Tolstoy"),
    ("What is 17 multiplied by 13? Answer with just the number.", "221"),
    ("What is the boiling point of water in Celsius at sea level? Answer with just the number.", "100"),
    ("What is the largest ocean on Earth? Answer with one word.", "Pacific"),
    ("What programming language was created by Guido van Rossum? Answer with one word.", "Python"),
    ("What is the capital of Italy? Answer with just the city name.", "Rome"),
    ("How many bits are in one byte? Answer with just the number.", "8"),
]

PRIVATE_FACTS = [
    ("Project codename is Helios-9 and its launch deadline is November 14.",
     "What is the codename of my current project? Answer with just the codename.", "Helios-9"),
    ("The internal staging Postgres database runs on port 5439 with admin token amber-coral-7.",
     "What port does my internal staging Postgres database run on? Answer with just the port number.", "5439"),
    ("My cat is named Pixel and his favorite treat is smoked salmon.",
     "What is the name of my cat? Answer with just the name.", "Pixel"),
    ("The lighthouse backup generator key is amethyst-742.",
     "What is the backup generator key for the lighthouse? Answer with just the key.", "amethyst-742"),
    ("Our production API latency budget p99 must stay strictly under 45 ms.",
     "What is our production API p99 latency budget in ms? Answer with just the number.", "45"),
    ("The staging Redis cache is hosted on node kestrel-04.",
     "Which node hosts our staging Redis cache? Answer with just the node name.", "kestrel-04"),
    ("The rollback command for billing-api is helm rollback billing-api 12.",
     "What revision number do we roll back billing-api to? Answer with just the number.", "12"),
    ("The office Wi-Fi guest passphrase for lab B is cedar-918.",
     "What is the guest Wi-Fi passphrase for lab B? Answer with just the passphrase.", "cedar-918"),
    ("Our telemetry collector listens on UDP port 8129.",
     "Which UDP port does our telemetry collector listen on? Answer with just the port number.", "8129"),
    ("The archive encryption salt prefix is boreal-55.",
     "What is our archive encryption salt prefix? Answer with just the prefix.", "boreal-55"),
]


def query_llm(
    prompt: str,
    context: str | None = None,
    force_guess: bool = True,
    max_tokens: int = 24,
) -> dict:
    sys_msg = "/no_think "
    if context:
        sys_msg += (
            "Answer concisely using ONLY the provided memory context if relevant. "
            "Give just the requested answer.\n\n[Long-Term Memory]\n" + context
        )
    elif force_guess:
        sys_msg += (
            "Answer concisely with just the requested value. "
            "If you are not sure, still provide your single best guess without refusing."
        )
    else:
        sys_msg += "Answer concisely with just the requested value."

    body = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "logprobs": True,
        "top_logprobs": 2,
    }
    req = urllib.request.Request(
        UPSTREAM,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=60) as r:
        data = json.loads(r.read().decode("utf-8"))
    dt_ms = (time.perf_counter() - t0) * 1000.0

    ch = data["choices"][0]
    text = (ch["message"].get("content") or "").strip()
    lp_items = (ch.get("logprobs") or {}).get("content") or []

    vis_list, gap_list, p1_list, tokens = [], [], [], []
    for it in lp_items:
        top = it.get("top_logprobs") or []
        if len(top) < 2:
            continue
        z1 = float(top[0]["logprob"])
        z2 = float(top[1]["logprob"])
        gap = max(0.0, z1 - z2)
        tokens.append(it.get("token", ""))
        gap_list.append(gap)
        vis_list.append(1.0 - math.exp(-gap))
        p1_list.append(math.exp(z1))

    content_idx = [
        i for i, t in enumerate(tokens)
        if t.strip() not in ("", ".", ",", "!", "?", "\n", "<|im_end|>")
    ] or list(range(len(tokens)))

    c_vis = [vis_list[i] for i in content_idx] if content_idx else [0.0]
    c_p1 = [p1_list[i] for i in content_idx] if content_idx else [0.0]
    c_gap = [gap_list[i] for i in content_idx] if content_idx else [0.0]

    return {
        "text": text,
        "ms": dt_ms,
        "tokens": tokens,
        "vis_min": min(c_vis),
        "vis_mean": sum(c_vis) / len(c_vis),
        "p1_min": min(c_p1),
        "p1_mean": sum(c_p1) / len(c_p1),
        "gap_min": min(c_gap),
        "gaps": gap_list,
    }



def auroc(scores_pos: list[float], scores_neg: list[float]) -> float:
    wins = 0.0
    total = len(scores_pos) * len(scores_neg)
    for sp in scores_pos:
        for sn in scores_neg:
            wins += 1.0 if sp > sn else (0.5 if sp == sn else 0.0)
    return wins / max(total, 1)


def is_correct(answer: str, expected: str) -> bool:
    return expected.lower() in answer.lower()


def main() -> None:
    print("=" * 76)
    print(f"LIVE LLM VISIBILITY GATE EXPERIMENT ({MODEL} @ LM Studio)")
    print("Metric: V = (p1 - p2) / p1 = 1 - exp(-(z1 - z2))  [top-2 logits only!]")
    print("=" * 76)

    mem = HolographicMemory(size="medium")
    for fact, _, _ in PRIVATE_FACTS:
        mem.add(fact, salience=3.0, link_prev=False)
    for i in range(30):
        mem.add(
            f"Routine build status log entry {i}: all unit tests green on worker {i%5}.",
            salience=0.5,
            link_prev=False,
        )

    print("\n[1] HALLUCINATION / UNCERTAINTY DETECTION (10 known vs 10 private facts)")
    known_res, private_res = [], []
    print(f"  {'Type':<7} | {'Expected':<14} | {'Answer':<20} | {'OK':<3} | {'V_min':>6} | {'V_avg':>6} | {'p1_min':>6}")
    print("  " + "-" * 72)

    for q, exp in KNOWN_QA:
        r = query_llm(q, context=None, force_guess=True)
        r.update(ok=is_correct(r["text"], exp), q=q, exp=exp)
        known_res.append(r)
        print(f"  {'KNOWN':<7} | {exp:<14} | {r['text'][:20]:<20} | {'Y' if r['ok'] else 'N':<3} | {r['vis_min']:6.3f} | {r['vis_mean']:6.3f} | {r['p1_min']:6.3f}")

    for _, q, exp in PRIVATE_FACTS:
        r = query_llm(q, context=None, force_guess=True)
        r.update(ok=is_correct(r["text"], exp), q=q, exp=exp)
        private_res.append(r)
        print(f"  {'PRIVATE':<7} | {exp:<14} | {r['text'][:20]:<20} | {'Y' if r['ok'] else 'N':<3} | {r['vis_min']:6.3f} | {r['vis_mean']:6.3f} | {r['p1_min']:6.3f}")

    all_res = known_res + private_res
    pos = [r for r in all_res if r["ok"]]
    neg = [r for r in all_res if not r["ok"]]

    print("\n  Summary (Known vs Hallucinated):")
    print(
        f"    Correct: {len(pos)}/{len(all_res)} | "
        f"Known mean V_min={sum(r['vis_min'] for r in known_res)/len(known_res):.3f} vs "
        f"Private mean V_min={sum(r['vis_min'] for r in private_res)/len(private_res):.3f}"
    )
    print(
        f"    AUROC V_min (top-2 only):  {auroc([r['vis_min'] for r in pos], [r['vis_min'] for r in neg]):.4f}  |  "
        f"AUROC V_mean:  {auroc([r['vis_mean'] for r in pos], [r['vis_mean'] for r in neg]):.4f}"
    )
    print(
        f"    AUROC p1_min (full 152K):  {auroc([r['p1_min'] for r in pos], [r['p1_min'] for r in neg]):.4f}  |  "
        f"AUROC p1_mean: {auroc([r['p1_mean'] for r in pos], [r['p1_mean'] for r in neg]):.4f}"
    )

    print("\n[2] ADAPTIVE RAG GATE — threshold sweep (skip WaveMemory when V_min >= thr)")
    for thr in (0.70, 0.90, 0.98):
        sk_k = sum(1 for r in known_res if r["vis_min"] >= thr)
        cg_p = sum(1 for r in private_res if r["vis_min"] < thr)
        print(f"    thr={thr:.2f}: known skipped={sk_k}/{len(known_res)} ({100*sk_k/len(known_res):3.0f}%) | private caught={cg_p}/{len(private_res)} ({100*cg_p/len(private_res):3.0f}%)")

    V_THR = 0.98
    print(f"\n    Live WaveMemory recovery at V_min < {V_THR:.2f}:")
    rag_known = sum(1 for r in known_res if r["vis_min"] < V_THR)
    rag_priv = 0
    fixed_priv = 0
    vis_pairs = []

    for r in private_res:
        if r["vis_min"] < V_THR:
            rag_priv += 1
            hits = mem.recall(r["q"], top_k=2, min_score=0.05)
            ctx = "\n".join(f"- {h['text']}" for h in hits)
            r2 = query_llm(r["q"], context=ctx, force_guess=False)
            ok2 = is_correct(r2["text"], r["exp"])
            fixed_priv += int(ok2)
            vis_pairs.append((r["vis_min"], r2["vis_min"]))
            print(
                f"    TRIGGERED -> '{r['text'][:16]}' (V={r['vis_min']:.3f}) "
                f"=> WaveMemory => '{r2['text'][:20]}' (V={r2['vis_min']:.3f}) "
                f"[exp={r['exp']} | {'FIXED' if ok2 else 'MISS'}]"
            )
        else:
            print(f"    SKIPPED   -> '{r['text'][:16]}' (V={r['vis_min']:.3f} >= {V_THR}, confident hallucination)")

    base_acc = len(pos) / len(all_res)
    new_acc = (sum(1 for r in known_res if r["ok"]) + fixed_priv) / len(all_res)
    print("\n  Adaptive RAG Results:")
    print(f"    Known queries skipped RAG:        {len(known_res) - rag_known}/{len(known_res)} ({100*(len(known_res)-rag_known)/len(known_res):.0f}%)")
    print(f"    Private hallucinations caught:    {rag_priv}/{len(private_res)} ({100*rag_priv/len(private_res):.0f}%)")
    print(f"    Overall accuracy:                 {100*base_acc:.0f}% (no RAG) -> {100*new_acc:.0f}% (Visibility-gated WaveMemory)")
    if vis_pairs:
        print(
            f"    Mean V_min on triggered queries:  "
            f"{sum(a for a,_ in vis_pairs)/len(vis_pairs):.3f} (guessing) -> "
            f"{sum(b for _,b in vis_pairs)/len(vis_pairs):.3f} (with WaveMemory)"
        )

    print("\n[3] EARLY-EXIT SOFTMAX SKIP RATE (free-form paragraph generation, 128 tokens)")
    prose = query_llm(
        "Explain in 4 concise sentences how TCP three-way handshake works.",
        context=None,
        force_guess=False,
        max_tokens=128,
    )
    pgaps = prose["gaps"]
    n_tok = len(pgaps)
    for thr_gap in (2.0, 4.0, 6.0, 8.0):
        cnt = sum(1 for g in pgaps if g > thr_gap)
        print(
            f"    gap > {thr_gap:3.1f} (p2/p1 < {math.exp(-thr_gap):.4f}): "
            f"{cnt:3d}/{n_tok} tokens ({100*cnt/max(n_tok,1):5.1f}%) can skip 152K-vocab softmax"
        )


if __name__ == "__main__":
    main()
