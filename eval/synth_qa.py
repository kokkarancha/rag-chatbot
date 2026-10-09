"""Build an evaluation set automatically: sample chunks, ask the LLM to write a question
answerable only from that chunk. Gold = (filename, pages of that chunk).
   python eval/synth_qa.py --n 60  ->  eval/qa.jsonl   (review/clean a sample by hand!)"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from rag import generate, store

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=60)
ap.add_argument("--seed", type=int, default=7)
a = ap.parse_args()

pool, offset = [], None
while True:
    pts, offset = store.client().scroll(config.COLLECTION, limit=512, offset=offset, with_payload=True)
    pool += [p.payload for p in pts if p.payload["n_tokens"] >= 150]
    if offset is None:
        break
random.Random(a.seed).shuffle(pool)

PROMPT = ("From the passage below write ONE specific question that can be answered only using this passage "
          "(no references like 'the passage' or 'the text'), and a short reference answer. "
          'Return JSON: {"question": "...", "answer": "..."}\n\nPassage:\n')
out = Path(__file__).parent / "qa.jsonl"
n = 0
with out.open("w") as f:
    for p in pool:
        if n >= a.n:
            break
        try:
            raw = generate.chat([{"role": "user", "content": PROMPT + p["text"][:2500]}], 200)
            js = json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
            f.write(json.dumps({"question": js["question"], "answer": js["answer"],
                                "gold": {"filename": p["filename"], "pages": p["pages"]}}) + "\n")
            n += 1
        except Exception:
            continue
print(f"wrote {n} QA pairs -> {out}")
