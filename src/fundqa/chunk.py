"""Split markdown documents into small chunks, keeping the section heading with each one."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Chunk:
    id: str          # e.g. "mutual-fund-and-etf-fees-and-expenses#12"
    doc: str
    section: str
    text: str


def _sections(md: str) -> list[tuple[str, str]]:
    out, title, buf = [], "Introduction", []
    for line in md.splitlines():
        m = re.match(r"^#{1,6}\s+(.*)", line)
        if m:
            if buf:
                out.append((title, "\n".join(buf).strip()))
            title, buf = m.group(1).strip(), []
        elif not line.startswith("Source:"):
            buf.append(line)
    if buf:
        out.append((title, "\n".join(buf).strip()))
    return [(t, b) for t, b in out if b]


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    words = text.split()
    if len(words) <= size:
        return [" ".join(words)]
    step = max(1, size - overlap)
    return [" ".join(words[i:i + size]) for i in range(0, len(words) - overlap, step)]


def load_chunks(doc_dir: Path, size: int = 120, overlap: int = 20) -> list[Chunk]:
    chunks = []
    for path in sorted(Path(doc_dir).glob("*.md")):
        n = 0
        for section, body in _sections(path.read_text()):
            for piece in chunk_text(body, size, overlap):
                chunks.append(Chunk(f"{path.stem}#{n}", path.stem, section, piece))
                n += 1
    return chunks
