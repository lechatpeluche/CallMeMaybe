"""Keep all model interaction behind the supplied SDK's public API."""

import sys
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict


class ModelAdapter(BaseModel):
    """Validate public SDK results without importing its internal libraries."""

    model_config = ConfigDict(arbitrary_types_allowed=True)
    sdk: Any

    def encode(self, text: str) -> list[int]:
        """Flatten the SDK's single-item tensor batch into token IDs."""
        batch = self.sdk.encode(text).tolist()
        if not isinstance(batch, list) or len(batch) != 1:
            raise ValueError("SDK encode must return one token batch")
        row = batch[0]
        if not isinstance(row, list) or not all(
            type(item) is int and item >= 0 for item in row
        ):
            raise ValueError("SDK encode returned invalid token IDs")
        return list(row)

    def logits(self, ids: list[int]) -> NDArray[np.float64]:
        """Return the next-token logits as a one-dimensional NumPy array."""
        values = np.asarray(
            self.sdk.get_logits_from_input_ids(ids), dtype=np.float64
        )
        if values.ndim != 1 or values.size == 0:
            raise ValueError("SDK logits must be a nonempty vector")
        return values


def accelerator_failure(error: Exception) -> bool:
    """Recognize initialization failures where a CPU retry is appropriate."""
    message = str(error).lower()
    if "device_map" in message and "accelerate" in message:
        return True
    accelerator = any(word in message for word in ("mps", "cuda", "metal"))
    failure = any(phrase in message for phrase in (
        "not available", "not supported", "not compiled", "out of memory",
        "driver", "initialization", "not linked",
    ))
    return accelerator and failure


def load_model(device: str | None = None) -> ModelAdapter:
    """Load Qwen, retrying only a known accelerator initialization error."""
    from llm_sdk import Small_LLM_Model

    try:
        sdk = Small_LLM_Model(device=device)
    except (RuntimeError, ValueError) as error:
        if device == "cpu" or not accelerator_failure(error):
            raise
        print(
            f"Accelerator initialization failed; retrying on CPU: {error}",
            file=sys.stderr,
        )
        sdk = Small_LLM_Model(device="cpu")
    return ModelAdapter(sdk=sdk)
