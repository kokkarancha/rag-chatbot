"""Evaluation: retrieval (Recall@k, MRR), latency (p50/p95), citation accuracy, hallucination rate.
   python eval/evaluate.py [--qa eval/qa.jsonl] [--no-generate] [--judge]
qa.jsonl lines: {"question": ..., "gold": {"filename": ..., "pages": [..]}}  (+ optional "answer")"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from rag import generate
from rag.pipeline import NOT_FOUND, RAG

ap = argparse.ArgumentParser()
ap.add_argument("--qa", default=str(Path(__file__).parent / "qa.jsonl"))
ap.add_argument("--no-generate", action="store_true", help="retrieval metrics only")
ap.add_argument("--judge", action="store_true", help="LLM-as-judge faithfulness (hallucination rate)")
ap.add_argument("--k", type=int, default=10)
a = ap.parse_args()

qa = [json.loads(l) for l in open(a.qa) if l.strip()]
rag = RAG()
KS = [1, 3, 5, 10]


def is_gold(h, gold):
    return h["filename"] == gold["filename"] and bool(set(h["pages"]) & set(gold["pages"]))


JUDGE = ("You are a strict fact-checker. Given CONTEXT and an ANSWER, reply with exactly one word: "
         "SUPPORTED if every factual claim in ANSWER is stated in CONTEXT, otherwise UNSUPPORTED.\n\n"
         "CONTEXT:\n{ctx}\n\nANSWER:\n{ans}")

rec = {k: [] for k in KS}; rr = []; lat = []; ttft = []; cit_ok = []; halluc = []; abstain = 0
for i, ex in enumerate(qa, 1):
    gold = ex["gold"]
    if a.no_generate:
        ret = rag.retrieve(ex["question"], top_k=a.k)
        hits, T = ret["hits"], ret["timings"]
        answer = None
    else:
        r = rag.ask(ex["question"], top_k=a.k if False else config.TOP_K)
        hits, T, answer = r["hits"], r["timings"], r["answer"]
        lat.append(T["total_ms"]); ttft.append(T["ttft_ms"] or 0)
        # retrieval metrics need a deeper list than the LLM context -> separate cheap call
        hits_deep = rag.retrieve(ex["question"], top_k=a.k)["hits"]
    deep = hits if a.no_generate else hits_deep
    if a.no_generate:
        lat.append(T["retrieval_ms"])
    ranks = [j for j, h in enumerate(deep, 1) if is_gold(h, gold)]
    for k in KS:
        rec[k].append(float(bool(ranks and ranks[0] <= k)))
    rr.append(1 / ranks[0] if ranks else 0.0)

    if answer is not None:
        if answer.strip().startswith(NOT_FOUND[:25]):
            abstain += 1
        else:
            cited = [n for n in generate.cited_indices(answer)]
            valid = [n for n in cited if 1 <= n <= len(hits)]
            good = bool(valid) and len(valid) == len(cited) and any(is_gold(hits[n - 1], gold) for n in valid)
            cit_ok.append(float(good))
            if a.judge:
                ctx = "\n\n".join(h["text"] for h in hits)
                v = generate.chat([{"role": "user", "content": JUDGE.format(ctx=ctx, ans=answer)}], 5)
                halluc.append(float("UNSUPPORTED" in v.upper()))
    print(f"\r{i}/{len(qa)}", end="", flush=True)

pct = lambda x, p: float(np.percentile(x, p)) if len(x) else None
report = {
    "n_questions": len(qa),
    "retrieval": {**{f"recall@{k}": float(np.mean(v)) for k, v in rec.items()}, "mrr": float(np.mean(rr))},
    "latency_ms": {"p50": pct(lat, 50), "p95": pct(lat, 95), "mean": float(np.mean(lat)),
                   "metric": "retrieval only" if a.no_generate else "end-to-end (query -> full answer)"},
}
if not a.no_generate:
    report["latency_ms"]["ttft_p50"] = pct(ttft, 50); report["latency_ms"]["ttft_p95"] = pct(ttft, 95)
    report["share_under_5s"] = float(np.mean([l <= 5000 for l in lat]))
    report["citation_accuracy"] = float(np.mean(cit_ok)) if cit_ok else None
    report["abstain_rate"] = abstain / len(qa)
    if a.judge:
        report["hallucination_rate"] = float(np.mean(halluc)) if halluc else None
print()
print(json.dumps(report, indent=2))
(Path(__file__).parent / "report.json").write_text(json.dumps(report, indent=2))
