"""Generate function calls by masking invalid logits before every selection."""

import json
import sys

import numpy as np
from numpy.typing import NDArray

from src.files import parse_json
from src.grammar import Grammar, compile_grammar, consume, finished
from src.grammar import initial_state
from src.models import FunctionCall, FunctionDefinition, Prompt, Result
from src.models import validate_call
from src.sdk import ModelAdapter, load_model
from src.vocabulary import Vocabulary, allowed_tokens, load_vocabulary

MAX_NEW_TOKENS = 1024
MAX_CONTEXT_TOKENS = 32768


def make_prompt(definitions: list[FunctionDefinition], request: str) -> str:
    """Use Qwen's non-thinking prefix and compact function metadata."""
    functions = json.dumps(
        [item.model_dump(exclude_none=True) for item in definitions],
        ensure_ascii=False, separators=(",", ":"),
    )
    system = (
        "Select the function that fulfills the user's request and extract "
        "its arguments. Do not execute the function or calculate its result. "
        "Preserve the original argument text exactly, including case. "
        'Return only a JSON object with "name" and "parameters". '
        "All parameters are required. Available functions:\n" + functions
    )
    return (
        "<|im_start|>system\n" + system + "<|im_end|>\n"
        "<|im_start|>user\n" + request + "<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def select_token(logits: NDArray[np.float64], allowed: list[int]) -> int:
    """Mask invalid logits with negative infinity, then take finite argmax."""
    if not allowed:
        raise ValueError("No vocabulary token can continue the JSON grammar")
    masked = np.full(logits.shape, -np.inf, dtype=np.float64)
    indexes = np.asarray(allowed, dtype=np.int64)
    if int(indexes.max()) >= logits.size:
        raise ValueError("Tokenizer IDs exceed the SDK logits dimension")
    values = logits[indexes]
    masked[indexes] = np.where(np.isfinite(values), values, -np.inf)
    chosen = int(np.argmax(masked))
    if not np.isfinite(masked[chosen]):
        raise ValueError("SDK produced no finite allowed-token logit")
    return chosen


def generate_call(
    model: ModelAdapter, vocabulary: Vocabulary, grammar: Grammar,
    definitions: list[FunctionDefinition], request: str,
) -> FunctionCall:
    """Generate a complete constrained object and validate without repair."""
    ids = model.encode(make_prompt(definitions, request))
    if len(ids) + MAX_NEW_TOKENS > MAX_CONTEXT_TOKENS:
        raise ValueError(
            f"Prompt exceeds the {MAX_CONTEXT_TOKENS}-token application "
            f"context limit with {MAX_NEW_TOKENS} tokens reserved"
        )
    state = initial_state()
    output = bytearray()
    for _ in range(MAX_NEW_TOKENS):
        logits = model.logits(ids)
        if max(vocabulary.tokens) >= logits.size:
            raise ValueError("Vocabulary and SDK logits dimensions disagree")
        allowed = allowed_tokens(vocabulary, grammar, state)
        token = select_token(logits, allowed)
        data = vocabulary.tokens[token]
        next_state = consume(grammar, state, data)
        if next_state is None:
            raise ValueError("Selected token violated the JSON grammar")
        state = next_state
        output.extend(data)
        ids.append(token)
        if finished(grammar, state):
            parsed = parse_json(output.decode("utf-8"))
            return validate_call(parsed, definitions)
    raise ValueError(f"Generation exceeded {MAX_NEW_TOKENS} new tokens")


def generate_batch(
    definitions: list[FunctionDefinition], prompts: list[Prompt],
    model: ModelAdapter | None = None,
) -> list[Result]:
    """Reuse one model and vocabulary for requests in their original order."""
    if not prompts:
        return []
    if not definitions:
        raise ValueError("Cannot generate calls without functions")
    if model is None:
        model = load_model()
    vocabulary = load_vocabulary(model)
    grammar = compile_grammar(definitions)
    results: list[Result] = []
    for index, prompt in enumerate(prompts, start=1):
        try:
            call = generate_call(
                model, vocabulary, grammar, definitions, prompt.prompt
            )
        except Exception as error:
            raise RuntimeError(f"Request {index} failed: {error}") from error
        results.append(Result(
            prompt=prompt.prompt, name=call.name, parameters=call.parameters
        ))
        print(f"[{index}/{len(prompts)}] {call.name}", file=sys.stderr)
    return results
