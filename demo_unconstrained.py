"""Print raw model answers without grammar constraints or output checks."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from llm_sdk import Small_LLM_Model

from src.decoder import DEFAULT_MODEL, MAX_NEW_TOKENS, make_prompt
from src.models import FunctionDefinition

INPUT_DIR = Path(__file__).resolve().parent / "data" / "input"
EXAMPLES = '''Examples of the requested output format:
Request: Add 7 and 11.
Answer: {"name":"fn_add_numbers","parameters":{"a":7,"b":11}}
Request: Greet Ada.
Answer: {"name":"fn_greet","parameters":{"name":"Ada"}}

Now return the function call for this request:
'''


def demonstrate(
    sdk: Small_LLM_Model, prompt: str, stop_ids: set[int], max_tokens: int,
) -> None:
    """Pick the highest raw logit until an end token or the length limit."""
    ids: list[int] = sdk.encode(prompt).tolist()[0]
    generated: list[int] = []
    reason = f"limit of {max_tokens} generated tokens"
    for _ in range(max_tokens):
        logits = sdk.get_logits_from_input_ids(ids)
        token = int(np.argmax(logits))
        if token in stop_ids:
            reason = f"end token {token}"
            break
        ids.append(token)
        generated.append(token)
    print(sdk.decode(generated), flush=True)
    print(f"[Stopped: {reason}; {len(generated)} text tokens]", flush=True)


def main() -> int:
    """Run the supplied requests or one custom request as a demonstration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prompt", help="one request instead of all supplied requests",
    )
    parser.add_argument(
        "--no-examples", action="store_true",
        help="use exactly the project's prompt, without extra examples",
    )
    parser.add_argument(
        "--max-new-tokens", type=int, default=MAX_NEW_TOKENS,
        help="generation limit per request (default: %(default)s)",
    )
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    try:
        definitions = [FunctionDefinition.model_validate(item) for item in
                       json.loads((INPUT_DIR / "functions_definition.json")
                                  .read_text(encoding="utf-8"))]
        requests = [args.prompt] if args.prompt is not None else [
            item["prompt"] for item in json.loads(
                (INPUT_DIR / "function_calling_tests.json")
                .read_text(encoding="utf-8")
            )
        ]
        print(f"Model: {DEFAULT_MODEL}\nUnconstrained greedy generation.",
              flush=True)
        if not args.no_examples:
            print(EXAMPLES, flush=True)
        sdk = Small_LLM_Model(DEFAULT_MODEL)
        stop_ids = {sdk.encode(marker).tolist()[0][0] for marker in
                    ("<|im_end|>", "<|endoftext|>")}
        for index, request in enumerate(requests, start=1):
            print(f"\n[{index}/{len(requests)}] Request: {request}\nAnswer:",
                  flush=True)
            context = request if args.no_examples else EXAMPLES + request
            demonstrate(sdk, make_prompt(definitions, context), stop_ids,
                        args.max_new_tokens)
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130
    except Exception as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
