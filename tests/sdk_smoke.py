"""Exercise the supplied SDK's public API before decoder implementation."""

import json
import time
from pathlib import Path

from llm_sdk import Small_LLM_Model


def main() -> None:
    """Print real model, Unicode, vocabulary and logits compatibility."""
    started = time.perf_counter()
    model = Small_LLM_Model()
    initialized = time.perf_counter()
    sample = 'Hello, café — Привет 世界 👋 "\\"'
    encoded = model.encode(sample)
    ids = encoded.tolist()[0]
    decoded = model.decode(ids)
    assert decoded == sample, (sample, decoded)
    logits = model.get_logits_from_input_ids(ids)
    with Path(model.get_path_to_vocab_file()).open(encoding="utf-8") as file:
        vocabulary = json.load(file)
    with Path(model.get_path_to_tokenizer_file()).open(
        encoding="utf-8"
    ) as file:
        tokenizer = json.load(file)
    added = tokenizer["added_tokens"]
    assert max(vocabulary.values()) < len(logits)
    assert max(token["id"] for token in added) < len(logits)
    assert all(isinstance(value, float) for value in logits)
    print(json.dumps({
        "device": str(encoded.device),
        "shape": list(encoded.shape),
        "tokens": len(ids),
        "unicode_roundtrip": decoded == sample,
        "vocab_entries": len(vocabulary),
        "max_vocab_id": max(vocabulary.values()),
        "added_tokens": len(added),
        "max_added_id": max(token["id"] for token in added),
        "logits": len(logits),
        "initialization_seconds": initialized - started,
        "total_seconds": time.perf_counter() - started,
    }, indent=2))


if __name__ == "__main__":
    main()
