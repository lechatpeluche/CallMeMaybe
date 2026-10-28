"""Exercise one complete call using the SDK's public CPU option."""

import json
import time
from pathlib import Path

from src.decoder import generate_batch
from src.files import load_inputs
from src.models import Prompt
from src.sdk import load_model


def main() -> None:
    """Verify CPU placement and a constrained call through public APIs."""
    started = time.perf_counter()
    definitions, _ = load_inputs(
        Path("data/input/functions_definition.json"),
        Path("data/input/function_calling_tests.json"),
        Path("data/output/cpu_smoke.json"),
    )
    model = load_model(device="cpu")
    device = str(model.sdk.encode("device check").device)
    assert device == "cpu", device
    results = generate_batch(
        definitions, [Prompt(prompt='Reverse the string "stressed".')], model
    )
    assert results[0].name == "fn_reverse_string"
    assert results[0].parameters == {"s": "stressed"}
    report = {
        "device": device, "elapsed_seconds": time.perf_counter() - started,
        "results": [result.model_dump() for result in results],
    }
    path = Path("data/output/evaluation/cpu_report.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
