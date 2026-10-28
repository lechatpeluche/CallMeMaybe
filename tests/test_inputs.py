"""Check input contracts and atomic output without loading model weights."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pydantic import ValidationError

from src.cli import main
from src.files import load_inputs, parse_json, write_results
from src.models import FunctionDefinition, Result, validate_call


def definition(kind: str = "number") -> FunctionDefinition:
    """Build a scalar-argument function with an informational object return."""
    return FunctionDefinition.model_validate({
        "name": "custom", "description": "A test function",
        "parameters": {"value": {"type": kind}},
        "returns": {"type": "object", "properties": {}},
    })


def reject(function: object, *args: object) -> None:
    """Assert an operation raises a validation or I/O error."""
    assert callable(function)
    try:
        function(*args)
    except (ValueError, OSError, ValidationError):
        return
    raise AssertionError("Expected a rejected input")


def test_json_and_scalar_validation() -> None:
    """Reject malformed JSON, coercions, duplicate keys, and infinities."""
    for invalid in ('{"x":1,"x":2}', 'NaN', 'Infinity', '1e999', '[1,]'):
        reject(parse_json, invalid)
    value = 2**64 + 7
    result = validate_call(
        {"name": "custom", "parameters": {"value": value}}, [definition()]
    )
    assert type(result.parameters["value"]) is int
    assert result.parameters["value"] == value
    for invalid_scalar in (True, "3", float("nan"), float("inf")):
        reject(validate_call, {
            "name": "custom", "parameters": {"value": invalid_scalar}
        }, [definition()])
    for kind, good, bad in (
        ("integer", 42, 42.0), ("boolean", False, 0),
        ("null", None, "null"), ("string", "café 🐍", 123),
    ):
        validate_call({
            "name": "custom", "parameters": {"value": good}
        }, [definition(kind)])
        reject(validate_call, {
            "name": "custom", "parameters": {"value": bad}
        }, [definition(kind)])
    reject(definition, "array")
    reject(validate_call, {
        "name": "custom", "parameters": {"value": 3, "extra": 0}
    }, [definition()])


def test_inputs_and_empty_cli() -> None:
    """Check invalid files and empty batches before inference is imported."""
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        functions = root / "functions.json"
        inputs = root / "inputs.json"
        output = root / "out.json"
        functions.write_text("[]", encoding="utf-8")
        inputs.write_text("[]", encoding="utf-8")
        argv = [
            "--functions_definition", str(functions), "--input", str(inputs),
            "--output", str(output),
        ]
        with contextlib.redirect_stderr(io.StringIO()):
            assert main(argv) == 0
        assert json.loads(output.read_text()) == []
        inputs.write_text('[{"prompt":"request"}]', encoding="utf-8")
        reject(load_inputs, functions, inputs, output)
        inputs.write_text("[]", encoding="utf-8")
        reject(load_inputs, functions, inputs, functions)
        functions.write_text('{"not":"an array"}', encoding="utf-8")
        reject(load_inputs, functions, inputs, output)
        functions.unlink()
        with contextlib.redirect_stderr(io.StringIO()):
            assert main(argv) == 2


def test_atomic_output() -> None:
    """Preserve existing output on replace failure and remove temp files."""
    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory) / "out.json"
        output.write_text("previous", encoding="utf-8")
        result = Result(prompt="原文", name="custom", parameters={"value": 1})
        with patch("src.files.os.replace", side_effect=OSError("disk error")):
            reject(write_results, output, [result])
        assert output.read_text() == "previous"
        assert list(Path(directory).glob("*.tmp")) == []
        with patch("src.files.os.fsync", side_effect=OSError("flush failed")):
            reject(write_results, output, [result])
        assert output.read_text() == "previous"
        assert list(Path(directory).glob("*.tmp")) == []
        write_results(output, [result])
        assert json.loads(output.read_text()) == [result.model_dump()]


def test_cli_error_boundary() -> None:
    """Keep malformed metadata, deep JSON, links and SDK failures graceful."""
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        functions = root / "functions.json"
        inputs = root / "inputs.json"
        output = root / "out.json"
        good_definition = definition().model_dump(exclude_none=True)
        functions.write_text(json.dumps([good_definition]), encoding="utf-8")
        inputs.write_text('[{"prompt":"request"}]', encoding="utf-8")
        output.write_text("old", encoding="utf-8")
        argv = [
            "--functions_definition", str(functions), "--input", str(inputs),
            "--output", str(output),
        ]
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            with patch("src.decoder.generate_batch", side_effect=RuntimeError(
                "SDK failed"
            )):
                assert main(argv) == 1
        assert "SDK failed" in stderr.getvalue()
        assert output.read_text() == "old"
        inputs.write_text("[" * 2000 + "]" * 2000, encoding="utf-8")
        with contextlib.redirect_stderr(io.StringIO()):
            assert main(argv) == 2
        inputs.write_text("[]", encoding="utf-8")
        good_definition["returns"]["type"] = "\ud800"
        functions.write_text(json.dumps([good_definition]), encoding="utf-8")
        with contextlib.redirect_stderr(io.StringIO()):
            assert main(argv) == 2
        functions.unlink()
        functions.symlink_to(root / "loop")
        (root / "loop").symlink_to(functions)
        with contextlib.redirect_stderr(io.StringIO()):
            assert main(argv) == 2
        assert output.read_text() == "old"


def test_invalid_schema_before_model() -> None:
    """Reject duplicate names and unsupported shapes without calling an LLM."""
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        functions = root / "functions.json"
        inputs = root / "inputs.json"
        output = root / "out.json"
        good = definition().model_dump(exclude_none=True)
        good_input = [{"prompt": "request"}]
        bad_function = dict(good, parameters={"value": {"type": "object"}})
        variants = (
            ([good, good], good_input),
            ([bad_function], good_input),
            ([good], [{"prompt": 1}]),
            ([good], [{"prompt": "request", "extra": True}]),
            ([good], {"prompt": "request"}),
            ([dict(good, parameters=[])], good_input),
            ([dict(good, description=True)], good_input),
        )
        argv = [
            "--functions_definition", str(functions), "--input", str(inputs),
            "--output", str(output),
        ]
        for definitions, prompts in variants:
            functions.write_text(json.dumps(definitions), encoding="utf-8")
            inputs.write_text(json.dumps(prompts), encoding="utf-8")
            with patch("src.decoder.generate_batch") as generate:
                with contextlib.redirect_stderr(io.StringIO()):
                    assert main(argv) == 2
                generate.assert_not_called()
            assert not output.exists()


def load_tests(
    loader: unittest.TestLoader, tests: unittest.TestSuite, pattern: str | None
) -> unittest.TestSuite:
    """Register functional tests without introducing non-Pydantic classes."""
    return unittest.TestSuite(unittest.FunctionTestCase(test) for test in (
        test_json_and_scalar_validation, test_inputs_and_empty_cli,
        test_atomic_output, test_cli_error_boundary,
        test_invalid_schema_before_model,
    ))
