"""Read strict JSON inputs and publish complete output batches atomically."""

import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

from pydantic import TypeAdapter

from src.models import FunctionDefinition, Prompt, Result


def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Reject duplicate keys instead of silently discarding earlier values."""
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        value[key] = item
    return value


def finite_float(text: str) -> float:
    """Parse a JSON fraction or exponent, rejecting floating-point overflow."""
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"Non-finite JSON number: {text}")
    return value


def invalid_constant(text: str) -> None:
    """Reject non-standard NaN and infinity tokens."""
    raise ValueError(f"Invalid JSON constant: {text}")


def parse_json(text: str) -> Any:
    """Parse strict JSON without converting integer literals into floats."""
    return json.loads(
        text, object_pairs_hook=unique_object,
        parse_float=finite_float, parse_constant=invalid_constant,
    )


def read_json(path: Path) -> Any:
    """Read a UTF-8 JSON document with a contextual error."""
    try:
        with path.open(encoding="utf-8") as file:
            return parse_json(file.read())
    except (OSError, UnicodeError, ValueError, RecursionError) as error:
        raise ValueError(f"Cannot read {path}: {error}") from error


def load_inputs(
    functions_path: Path, input_path: Path, output_path: Path
) -> tuple[list[FunctionDefinition], list[Prompt]]:
    """Validate both documents and output collisions before model creation."""
    for source in (functions_path, input_path):
        same_path = source.resolve() == output_path.resolve()
        same_file = (
            source.exists() and output_path.exists()
            and source.samefile(output_path)
        )
        if same_path or same_file:
            raise ValueError("Output path must not overwrite an input file")
    raw_definitions = read_json(functions_path)
    # This includes descriptive return metadata, not just scalar parameters.
    json.dumps(raw_definitions, ensure_ascii=False).encode("utf-8")
    definitions = TypeAdapter(list[FunctionDefinition]).validate_python(
        raw_definitions, strict=True
    )
    prompts = TypeAdapter(list[Prompt]).validate_python(
        read_json(input_path), strict=True
    )
    names = [definition.name for definition in definitions]
    if len(set(names)) != len(names):
        raise ValueError("Function names must be unique")
    if prompts and not definitions:
        raise ValueError("Nonempty input requires at least one function")
    return definitions, prompts


def write_results(path: Path, results: list[Result]) -> None:
    """Replace the destination after writing and flushing a complete file."""
    serialized = json.dumps(
        [result.model_dump() for result in results],
        ensure_ascii=False, allow_nan=False, indent=2,
    ) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent,
            prefix=f".{path.name}.", suffix=".tmp", delete=False,
        ) as file:
            temporary = Path(file.name)
            file.write(serialized)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
