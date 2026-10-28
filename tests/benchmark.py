"""Run frozen real-model evaluation without importing implementation code."""

import argparse
import hashlib
import json
import math
import re
import subprocess
import time
from pathlib import Path
from typing import Any, cast


ROOT = Path(__file__).resolve().parents[1]
HOLDOUT = ROOT / "tests" / "holdout"


def load(path: Path) -> Any:
    """Read a JSON fixture or generated result."""
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def check_frozen() -> None:
    """Reject changes to any frozen holdout fixture."""
    manifest = load(HOLDOUT / "manifest.json")
    for name, expected in manifest["sha256"].items():
        actual = hashlib.sha256((HOLDOUT / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Frozen fixture changed: {name}")


def scalar_valid(value: Any, kind: str) -> bool:
    """Check JSON types independently, preserving arbitrary-size integers."""
    if kind == "string":
        return isinstance(value, str)
    if kind == "integer":
        return type(value) is int
    if kind == "number":
        return type(value) is int or (
            type(value) is float and math.isfinite(value)
        )
    if kind == "boolean":
        return type(value) is bool
    return value is None if kind == "null" else False


def valid_row(row: Any, prompt: str, definitions: list[Any]) -> bool:
    """Check exact keys, original prompt, selected schema, and scalar types."""
    if not isinstance(row, dict):
        return False
    if set(row) != {"prompt", "name", "parameters"}:
        return False
    if row["prompt"] != prompt or not isinstance(row["parameters"], dict):
        return False
    for definition in definitions:
        if row["name"] != definition["name"]:
            continue
        schema = definition["parameters"]
        params = row["parameters"]
        return set(params) == set(schema) and all(
            scalar_valid(params[key], spec["type"])
            for key, spec in schema.items()
        )
    return False


def correct_row(row: dict[str, Any], expected: dict[str, Any]) -> bool:
    """Score complete calls, with semantic regex and commutative addition."""
    if row["name"] != expected["name"]:
        return False
    actual = row["parameters"]
    target = expected["parameters"]
    if "regex_probes" in expected:
        if any(actual[key] != target[key]
               for key in ("source_string", "replacement")):
            return False
        probes = [target["source_string"], *expected["regex_probes"]]
        try:
            return all(
                re.sub(actual["regex"], actual["replacement"], text)
                == re.sub(target["regex"], target["replacement"], text)
                for text in probes
            )
        except (re.error, TypeError, IndexError, OverflowError):
            return False
    if row["name"] == "fn_add_numbers":
        return bool(actual == target or actual == {
            "a": target["b"], "b": target["a"]
        })
    return bool(actual == target)


def paths(group: str) -> tuple[Path, Path, Path]:
    """Resolve the supplied suite or a frozen holdout group."""
    if group == "provided":
        return (
            ROOT / "data/input/functions_definition.json",
            ROOT / "data/input/function_calling_tests.json",
            ROOT / "tests/provided_expected.json",
        )
    return (
        HOLDOUT / f"{group}_functions.json",
        HOLDOUT / f"{group}_inputs.json",
        HOLDOUT / f"{group}_expected.json",
    )


def evaluate(group: str, score_only: bool = False) -> dict[str, Any]:
    """Time a full CLI process and retain outputs, logs, and all failures."""
    definitions_path, inputs_path, expected_path = paths(group)
    definitions = load(definitions_path)
    expected = load(expected_path)
    directory = ROOT / "data/output/evaluation"
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / f"{group}_results.json"
    command = [
        "uv", "run", "python", "-m", "src",
        "--functions_definition", str(definitions_path),
        "--input", str(inputs_path), "--output", str(output),
    ]
    elapsed: float | None = None
    returncode = 0
    if not score_only:
        if output.exists():
            output.unlink()
        start = time.perf_counter()
        try:
            process = subprocess.run(
                command, cwd=ROOT, capture_output=True, text=True, timeout=1800
            )
            returncode = process.returncode
            stdout, stderr = process.stdout, process.stderr
        except subprocess.TimeoutExpired:
            returncode = 124
            stdout, stderr = "", "Benchmark process exceeded 1800 seconds."
        elapsed = time.perf_counter() - start
        (directory / f"{group}_stdout.log").write_text(stdout)
        (directory / f"{group}_stderr.log").write_text(stderr)
    rows: list[Any] = []
    if output.exists() and returncode == 0:
        try:
            payload = load(output)
        except (OSError, ValueError, RecursionError):
            payload = None
        if isinstance(payload, list):
            rows = payload
    valid = 0
    correct = 0
    failures = []
    for index, target in enumerate(expected):
        row = rows[index] if index < len(rows) else None
        schema_ok = len(rows) == len(expected) and valid_row(
            row, target["prompt"], definitions
        )
        call_ok = (schema_ok and isinstance(row, dict)
                   and correct_row(row, target))
        valid += int(schema_ok)
        correct += int(call_ok)
        if not call_ok:
            failures.append({
                "index": index, "schema_valid": schema_ok,
                "expected": target, "actual": row,
            })
    report = {
        "group": group, "command": command, "returncode": returncode,
        "elapsed_seconds": elapsed, "total": len(expected),
        "correct": correct, "schema_valid": valid,
        "output_count": len(rows),
        "accuracy": correct / len(expected), "failures": failures,
    }
    if not score_only:
        (directory / f"{group}_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n"
        )
    return report


def main() -> None:
    """Run the selected evaluation group and print a reproducible report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("provided", "standard", "novel"))
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    check_frozen()
    report = evaluate(cast(str, args.group), bool(args.score_only))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
