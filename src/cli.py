"""Implement the required command-line interface and error boundary."""

import argparse
import sys
from pathlib import Path

from src.files import load_inputs, write_results


def arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the three optional file paths defined by the subject."""
    parser = argparse.ArgumentParser(
        description="Translate requests into constrained JSON function calls."
    )
    parser.add_argument(
        "--functions_definition", type=Path,
        default=Path("data/input/functions_definition.json"),
        help="JSON array of available function definitions",
    )
    parser.add_argument(
        "--input", type=Path,
        default=Path("data/input/function_calling_tests.json"),
        help="JSON array of requests containing a prompt field",
    )
    parser.add_argument(
        "--output", type=Path,
        default=Path("data/output/function_calling_results.json"),
        help="destination for the complete JSON results array",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Return a useful exit code and never expose an unhandled traceback."""
    args = arguments(argv)
    try:
        definitions, prompts = load_inputs(
            args.functions_definition, args.input, args.output
        )
    except KeyboardInterrupt:
        print("Interrupted while reading inputs.", file=sys.stderr)
        return 130
    except Exception as error:
        print(f"Input error: {error}", file=sys.stderr)
        return 2
    try:
        results = []
        if prompts:
            from src.decoder import generate_batch

            results = generate_batch(definitions, prompts)
        write_results(args.output, results)
    except KeyboardInterrupt:
        print("Interrupted; existing output was preserved.", file=sys.stderr)
        return 130
    except Exception as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    print(f"Wrote {len(results)} result(s) to {args.output}", file=sys.stderr)
    return 0
