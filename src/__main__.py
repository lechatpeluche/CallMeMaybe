"""Command-line entry point: ``uv run python -m src [options]``."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from pydantic import TypeAdapter

from src.decoder import DEFAULT_MODEL, generate_all
from src.models import FunctionDefinition, Prompt


def read_json(path: Path) -> Any:
    """Load a JSON document, naming the file in any error message."""
    try:
        with path.open(encoding="utf-8") as file:
            return json.load(file)
    except (OSError, ValueError) as error:
        raise ValueError(f"cannot read {path}: {error}") from error


def main(argv: list[str] | None = None) -> int:
    """Run the tool and return the process exit code."""
    parser = argparse.ArgumentParser(
        prog="python -m src",
        description="Translate natural-language prompts into function calls.",
    )
    parser.add_argument(
        "--functions_definition", type=Path,
        default=Path("data/input/functions_definition.json"),
        help="JSON array of available functions",
    )
    parser.add_argument(
        "--input", type=Path,
        default=Path("data/input/function_calling_tests.json"),
        help="JSON array of objects with a prompt field",
    )
    parser.add_argument(
        "--output", type=Path,
        default=Path("data/output/function_calling_results.json"),
        help="where to write the JSON array of results",
    )
    parser.add_argument(
        "--model", default=DEFAULT_MODEL,
        help="Hugging Face id of a Qwen chat model (default: %(default)s)",
    )
    parser.add_argument(
        "--trace", action="store_true",
        help="print every decoding step to stderr",
    )
    args = parser.parse_args(argv)
    try:
        definitions = TypeAdapter(list[FunctionDefinition]).validate_python(
            read_json(args.functions_definition)
        )
        prompts = TypeAdapter(list[Prompt]).validate_python(
            read_json(args.input)
        )
        if len({item.name for item in definitions}) != len(definitions):
            raise ValueError("function names must be unique")
        if prompts and not definitions:
            raise ValueError("no functions are defined")
        results = generate_all(
            definitions, prompts, model=args.model, trace=args.trace,
        ) if prompts else []
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as file:
            json.dump(
                [result.model_dump() for result in results], file,
                ensure_ascii=False, indent=2, allow_nan=False,
            )
            file.write("\n")
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130
    except Exception as error:  # the tool must never end with a traceback
        print(f"Error: {error}", file=sys.stderr)
        return 1
    failed = len(prompts) - len(results)
    if failed:
        print(f"Wrote {len(results)} of {len(prompts)} result(s) to "
              f"{args.output}; {failed} failed", file=sys.stderr)
        return 1
    print(f"Wrote {len(results)} result(s) to {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
