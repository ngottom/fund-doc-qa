"""AWS Lambda handler behind API Gateway: POST /ask with {"question": "..."}."""
from __future__ import annotations

import json
import os
import sys
import time
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))          # src/ and docs/ are copied next to the handler by CDK
sys.path.insert(0, str(HERE.parent / "src"))   # so the handler also runs from the repo

from fundqa.answer import answer          # noqa: E402
from fundqa.chunk import load_chunks      # noqa: E402
from fundqa.retrieve import BM25          # noqa: E402

DOCS = HERE / "docs" if (HERE / "docs").exists() else HERE.parent / "docs"
RETRIEVER = BM25(load_chunks(DOCS))       # built once per cold start


def _log(item: dict) -> None:
    table = os.environ.get("TABLE_NAME")
    if not table:
        return
    import boto3
    boto3.resource("dynamodb").Table(table).put_item(Item=item)


def _resp(status: int, body: dict) -> dict:
    return {"statusCode": status, "headers": {"Content-Type": "application/json"}, "body": json.dumps(body)}


def handler(event, context=None, chat=None):
    try:
        body = json.loads(event.get("body") or "{}")
    except json.JSONDecodeError:
        return _resp(400, {"error": "body must be JSON"})
    q = (body.get("question") or "").strip()
    if not q or len(q) > 500:
        return _resp(400, {"error": "question must be 1 to 500 characters"})
    if chat is None:
        from fundqa.bedrock import chat
    a = answer(q, RETRIEVER, chat)
    _log({"id": str(uuid.uuid4()), "ts": int(time.time()), "question": q, "answer": a.text,
          "sources": [s["id"] for s in a.sources], "refused": a.refused})
    return _resp(200, {"answer": a.text, "sources": a.sources, "refused": a.refused})
