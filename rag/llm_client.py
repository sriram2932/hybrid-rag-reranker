"""Pluggable LLM client: a local stub by default, optional remote endpoint."""

import json
import os
import urllib.request


def first_sentence(text):
    """First sentence of a document's body, skipping header and title lines."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if lines and lines[0].startswith("Sample document"):
        lines = lines[1:]
    if lines and "." not in lines[0] and len(lines[0]) < 60:
        lines = lines[1:]
    body = " ".join(lines)
    for end in (". ", ".\n"):
        cut = body.find(end)
        if cut != -1:
            return body[: cut + 1]
    return body[:200]


class LocalStubClient:
    """Deterministic local stub. It does not call any model.

    It composes an answer from the retrieved chunks and cites them, so the
    demo and the tests run offline. What it can do: show that retrieval,
    reranking, and citation formatting work end to end. What it cannot do:
    understand a question, reason, or write new text beyond stitching
    sentences from the retrieved docs. If the retrieved docs do not contain
    the answer, the stub says so instead of inventing one.
    """

    name = "local-stub"

    def complete(self, question, chunks):
        if not chunks:
            return "I could not find anything in the docs that answers that question."
        parts = [f"Here is what the retrieved docs say about '{question}'."]
        for i, chunk in enumerate(chunks, start=1):
            parts.append(f"[{i}] {first_sentence(chunk['text'])}")
        parts.append(
            "This answer is stitched together from the retrieved docs only. "
            "It is not written by a language model."
        )
        return " ".join(parts)


class OpenAICompatibleClient:
    """A client for any OpenAI-compatible chat completions endpoint.

    Reads LLM_BASE_URL, LLM_API_KEY, and LLM_MODEL from the environment.
    The key is never written to a file or printed. This client is only used
    when both a base URL and a key are set; otherwise the stub is used.
    """

    name = "openai-compatible"

    def __init__(self, base_url=None, api_key=None, model=None):
        self.base_url = (base_url or os.environ.get("LLM_BASE_URL", "")).rstrip("/")
        self.api_key = api_key or os.environ.get("LLM_API_KEY", "")
        self.model = model or os.environ.get("LLM_MODEL", "")
        if not self.base_url or not self.api_key or not self.model:
            raise ValueError(
                "LLM_BASE_URL, LLM_API_KEY, and LLM_MODEL must all be set "
                "to use the remote client."
            )

    def complete(self, question, chunks):
        context = "\n\n".join(
            f"[{i}] {chunk['text']}" for i, chunk in enumerate(chunks, start=1)
        )
        messages = [
            {
                "role": "system",
                "content": (
                    "Answer the question using only the documents below. "
                    "Cite each claim with the document number in square "
                    "brackets, like [1]. If the documents do not answer the "
                    "question, say so."
                ),
            },
            {
                "role": "user",
                "content": f"Documents:\n{context}\n\nQuestion: {question}",
            },
        ]
        payload = json.dumps({"model": self.model, "messages": messages}).encode()
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            data = json.loads(response.read())
        return data["choices"][0]["message"]["content"]


def get_client():
    """Return the remote client when it is configured, else the local stub."""
    if os.environ.get("LLM_BASE_URL") and os.environ.get("LLM_API_KEY"):
        return OpenAICompatibleClient()
    return LocalStubClient()
