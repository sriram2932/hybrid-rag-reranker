"""Shared fixtures for the hybrid-rag-reranker tests."""

import pytest

from rag.llm_client import LocalStubClient
from rag.pipeline import RagPipeline

SAMPLE_DOCS = [
    {
        "id": "retention",
        "title": "Retention",
        "text": "Retention is money held back from each progress payment. "
        "A common retention rate is 5 percent of the value of work done.",
    },
    {
        "id": "curing",
        "title": "Concrete curing",
        "text": "Curing keeps fresh concrete moist while it gains strength. "
        "Concrete hardens through hydration, a reaction between cement and water.",
    },
    {
        "id": "claims",
        "title": "Progress claims",
        "text": "A progress claim is how a contractor asks to be paid for work done. "
        "The consultant certifies the amount due after checking the quantities.",
    },
]


@pytest.fixture
def docs():
    return [dict(doc) for doc in SAMPLE_DOCS]


@pytest.fixture
def pipeline(docs):
    return RagPipeline(docs=docs, client=LocalStubClient())
