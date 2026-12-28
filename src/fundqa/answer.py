"""Build the prompt from retrieved chunks, ask the model, and check its citations."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

SYSTEM = ("You answer questions about mutual funds and ETFs using only the numbered sources provided. "
          "Cite every claim with its source number in square brackets, like [2]. "
          "If the sources do not contain the answer, reply exactly: I can't find that in the documents.")
NOT_FOUND = "I can't find that in the documents."


@dataclass
class Answer:
    question: str
    text: str
    sources: list[dict] = field(default_factory=list)   # the chunks actually cited
    retrieved: list[str] = field(default_factory=list)  # ids of all chunks shown to the model
    refused: bool = False


def build_prompt(question: str, hits) -> str:
    lines = [f"[{i}] ({c.section}) {c.text}" for i, (c, _) in enumerate(hits, start=1)]
    return "Sources:\n" + "\n\n".join(lines) + f"\n\nQuestion: {question}"


def cited_numbers(text: str, n_sources: int) -> list[int]:
    nums = {int(m) for m in re.findall(r"\[(\d+)\]", text)}
    return sorted(x for x in nums if 1 <= x <= n_sources)


def answer(question: str, retriever, chat, k: int = 3) -> Answer:
    hits = retriever.search(question, k)
    reply = chat(SYSTEM, build_prompt(question, hits)).strip()
    refused = reply.startswith(NOT_FOUND)
    cites = cited_numbers(reply, len(hits))
    sources = [{"n": i, "id": hits[i - 1][0].id, "section": hits[i - 1][0].section} for i in cites]
    return Answer(question, reply, sources, [c.id for c, _ in hits], refused)
