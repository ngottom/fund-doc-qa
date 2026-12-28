import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "api"))

from fundqa.answer import NOT_FOUND, answer, build_prompt, cited_numbers  # noqa: E402
from fundqa.chunk import chunk_text, load_chunks  # noqa: E402
from fundqa.evaluate import load_questions, parse_judge, retrieval_metrics  # noqa: E402
from fundqa.retrieve import BM25, EmbeddingRetriever  # noqa: E402

CHUNKS = load_chunks(ROOT / "docs")


def test_chunks_keep_section_and_overlap():
    pieces = chunk_text(" ".join(str(i) for i in range(300)), size=120, overlap=20)
    assert pieces[1].split()[0] == "100"            # 20 words shared with the previous chunk
    assert all(c.section for c in CHUNKS)
    assert len({c.id for c in CHUNKS}) == len(CHUNKS)


def test_bm25_finds_the_right_passage():
    top, _ = BM25(CHUNKS).search("who gets the redemption fee", 1)[0]
    assert "paid directly to the mutual fund" in top.text


def test_retrieval_metrics_on_eval_set():
    m = retrieval_metrics(BM25(CHUNKS), load_questions())
    assert m["questions"] == 27 and m["hit@3"] == 1.0


def test_embedding_retriever_with_fake_embeddings():
    vocab = ["redemption", "breakpoints", "premium"]
    fake = lambda t: [t.lower().count(w) + 0.01 for w in vocab]
    top, _ = EmbeddingRetriever(CHUNKS, fake).search("breakpoints", 1)[0]
    assert "breakpoints" in top.text


def test_prompt_numbers_sources_and_citations_are_checked():
    hits = BM25(CHUNKS).search("expense ratio", 3)
    p = build_prompt("What is an expense ratio?", hits)
    assert "[1]" in p and "[3]" in p and "Question:" in p
    assert cited_numbers("See [1] and [3], not [9].", 3) == [1, 3]


def test_answer_with_fake_model():
    fake = lambda system, user: "It is total operating expenses as a percent of average net assets [1]."
    a = answer("What is an expense ratio?", BM25(CHUNKS), fake)
    assert not a.refused and a.sources and a.sources[0]["n"] == 1


def test_refusal_is_detected():
    a = answer("What was the S&P 500 return in 2024?", BM25(CHUNKS), lambda s, u: NOT_FOUND)
    assert a.refused and a.sources == []


def test_judge_output_parsing():
    assert parse_judge('Sure. {"correct": 1, "grounded": 0, "reason": "no cite"}') == {"correct": 1, "grounded": 0, "reason": "no cite"}
    assert parse_judge("not json")["correct"] == 0


def test_lambda_handler():
    import handler
    fake = lambda system, user: "Twice a year [1]."
    r = handler.handler({"body": json.dumps({"question": "How often are shareholder reports sent?"})}, chat=fake)
    body = json.loads(r["body"])
    assert r["statusCode"] == 200 and body["answer"].startswith("Twice")
    assert handler.handler({"body": "{}"}, chat=fake)["statusCode"] == 400
    assert handler.handler({"body": "not json"}, chat=fake)["statusCode"] == 400
