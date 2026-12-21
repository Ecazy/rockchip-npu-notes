#!/usr/bin/env python3
"""Shared expanded corpus/length plan for the 2026-12-21 non-quant followup."""
from __future__ import annotations
DOCS_64 = [
    "encyclopedia_dev", "encyclopedia_val1", "encyclopedia_val2", "encyclopedia_val3",
    "code_dev", "code_val1", "code_val2", "code_val3",
    "dialogue_dev", "dialogue_val1", "dialogue_val2", "dialogue_val3",
]
LONG_RUNS = [
    ("encyclopedia_dev", 128), ("encyclopedia_dev", 256), ("encyclopedia_dev", 512),
    ("code_dev", 512), ("dialogue_dev", 512),
]
PLAN = [(d, 64) for d in DOCS_64] + LONG_RUNS
def domain_of(doc_id: str) -> str:
    return doc_id.split("_", 1)[0]
def chain_key(doc_id: str, tokens: int) -> str:
    return f"{doc_id}_T{int(tokens)}"
