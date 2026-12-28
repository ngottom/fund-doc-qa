"""Evaluation: retrieval hit rate and MRR offline; answer quality with an LLM judge on Bedrock."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from .chunk import load_chunks
from .retrieve import BM25

ROOT = Path(__file__).resolve().parents[2]
JUDGE = ("You grade answers to questions about mutual funds and ETFs. Compare the answer with the reference. "
         "Reply with JSON only: {\"correct\": 0 or 1, \"grounded\": 0 or 1, \"reason\": \"...\"}. "
         "correct = the answer agrees with the reference. grounded = every claim is supported by the cited sources. "
         "If the reference is NONE, correct = 1 only if the answer says it can't find the information.")


def load_questions(path: Path = ROOT / "eval" / "questions.jsonl") -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def retrieval_metrics(retriever, questions, k: int = 3) -> dict:
    qs = [q for q in questions if q["evidence"]]
    hit1 = hitk = rr = 0.0
    misses = []
    for q in qs:
        hits = retriever.search(q["question"], k)
        ranks = [i for i, (c, _) in enumerate(hits, 1) if q["evidence"].lower() in (c.section + " " + c.text).lower()]
        if ranks:
            hitk += 1
            hit1 += ranks[0] == 1
            rr += 1 / ranks[0]
        else:
            misses.append(q["id"])
    n = len(qs)
    return {"questions": n, "hit@1": hit1 / n, f"hit@{k}": hitk / n, "mrr": rr / n, "misses": misses}


def parse_judge(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    d = json.loads(m.group(0)) if m else {}
    return {"correct": int(d.get("correct", 0)), "grounded": int(d.get("grounded", 0)), "reason": d.get("reason", "")}


def judge_answers(questions, retriever, chat, k: int = 3) -> dict:
    from .answer import answer
    rows = []
    for q in questions:
        a = answer(q["question"], retriever, chat, k)
        ref = q["answer"] or "NONE"
        cited = "\n".join(f"[{s['n']}] {s['id']}" for s in a.sources)
        verdict = parse_judge(chat(JUDGE, f"Question: {q['question']}\nReference: {ref}\nAnswer: {a.text}\nCited: {cited}"))
        rows.append({"id": q["id"], "answer": a.text, **verdict})
    n = len(rows)
    return {"questions": n, "correct": sum(r["correct"] for r in rows) / n,
            "grounded": sum(r["grounded"] for r in rows) / n, "rows": rows}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Evaluate retrieval (offline) or full answers (needs AWS Bedrock).")
    ap.add_argument("--judge", action="store_true", help="also generate answers with Claude and grade them (Bedrock)")
    ap.add_argument("--embeddings", action="store_true", help="use Titan embeddings instead of BM25 (Bedrock)")
    ap.add_argument("--chunk-size", type=int, default=120)
    a = ap.parse_args(argv)
    chunks = load_chunks(ROOT / "docs", a.chunk_size)
    if a.embeddings:
        from .bedrock import embed
        from .retrieve import EmbeddingRetriever
        retriever = EmbeddingRetriever(chunks, embed)
    else:
        retriever = BM25(chunks)
    qs = load_questions()
    out = {"chunks": len(chunks), "retriever": "titan" if a.embeddings else "bm25", "retrieval": retrieval_metrics(retriever, qs)}
    if a.judge:
        from .bedrock import chat
        out["answers"] = judge_answers(qs, retriever, chat)
    print(json.dumps({k: v for k, v in out.items()}, indent=2, default=str)[:4000])
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / f"eval_{out['retriever']}_{a.chunk_size}.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
