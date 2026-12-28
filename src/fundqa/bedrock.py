"""Amazon Bedrock calls: Claude through the Anthropic Bedrock client, Titan embeddings through boto3.
Model IDs come from environment variables so they are easy to change."""
from __future__ import annotations

import json
import os

REGION = os.environ.get("AWS_REGION", "us-east-1")
CHAT_MODEL = os.environ.get("CHAT_MODEL_ID", "us.anthropic.claude-opus-5-6")
EMBED_MODEL = os.environ.get("EMBED_MODEL_ID", "amazon.titan-embed-text-v2:0")

_claude = None


def chat(system: str, user: str, max_tokens: int = 2000) -> str:
    global _claude
    if _claude is None:
        from anthropic import AnthropicBedrock  # pip install "anthropic[bedrock]"
        _claude = AnthropicBedrock(aws_region=REGION)
    msg = _claude.messages.create(
        model=CHAT_MODEL,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": user}],
        output_config={"effort": "low"},  # short factual answers don't need deep reasoning
    )
    if msg.stop_reason == "refusal":
        return "I can't find that in the documents."
    return "".join(b.text for b in msg.content if b.type == "text")


def embed(text: str) -> list[float]:
    import boto3
    client = boto3.client("bedrock-runtime", region_name=REGION)
    resp = client.invoke_model(modelId=EMBED_MODEL, body=json.dumps({"inputText": text}))
    return json.loads(resp["body"].read())["embedding"]
