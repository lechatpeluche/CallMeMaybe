"""Greedy decoding with grammar-masked logits through the public SDK API."""

import json
import sys
from typing import Any

import numpy as np
from llm_sdk import Small_LLM_Model
from numpy.typing import NDArray
from pydantic import BaseModel

from src.grammar import MODES, Grammar, State, compile_grammar
from src.models import FunctionDefinition, Prompt, Result

DEFAULT_MODEL = "Qwen/Qwen3-0.6B"
MAX_NEW_TOKENS = 512
Cache = dict[State, NDArray[np.intp]]


class Vocabulary(BaseModel):
    """Bytes of every ordinary token and a trie over those byte strings."""

    tokens: dict[int, bytes]
    children: list[dict[int, int]] = [{}]
    endings: dict[int, list[int]] = {}

    def model_post_init(self, context: Any) -> None:
        """Index every token in the byte trie."""
        for token_id, data in self.tokens.items():
            node = 0
            for byte in data:
                if byte not in self.children[node]:
                    self.children.append({})
                    self.children[node][byte] = len(self.children) - 1
                node = self.children[node][byte]
            self.endings.setdefault(node, []).append(token_id)


def byte_alphabet() -> dict[str, int]:
    """Invert the byte-to-character mapping of GPT-2 style ``vocab.json``.

    Printable Latin-1 bytes stand for themselves; the other 68 bytes are
    written as the characters from U+0100 onwards, in increasing order.
    """
    printable = [*range(33, 127), *range(161, 173), *range(174, 256)]
    characters = {byte: chr(byte) for byte in printable}
    for byte in range(256):
        if byte not in characters:
            characters[byte] = chr(256 + len(characters) - len(printable))
    return {character: byte for byte, character in characters.items()}


def load_vocabulary(sdk: Small_LLM_Model) -> Vocabulary:
    """Read the token bytes from the SDK's ``vocab.json``.

    Special tokens are not listed in that file, so they are never allowed.
    """
    with open(sdk.get_path_to_vocab_file(), encoding="utf-8") as file:
        entries: dict[str, int] = json.load(file)
    alphabet = byte_alphabet()
    return Vocabulary(tokens={
        token_id: bytes(alphabet[character] for character in text)
        for text, token_id in entries.items()
    })


def allowed_tokens(
    vocabulary: Vocabulary, grammar: Grammar, state: State
) -> list[int]:
    """Return every token whose bytes the grammar accepts from ``state``.

    Walking the trie checks each shared prefix once and stops at the first
    rejected byte, so most of the vocabulary is discarded early.
    """
    allowed: list[int] = []
    stack = [(0, state)]
    while stack:
        node, current = stack.pop()
        allowed.extend(vocabulary.endings.get(node, []))
        for byte, child in vocabulary.children[node].items():
            following = grammar.step(current, byte)
            if following is not None:
                stack.append((child, following))
    return allowed


def make_prompt(
    definitions: list[FunctionDefinition], request: str,
) -> str:
    """Build a shared ChatML prompt with functions and an empty think block."""
    functions = json.dumps(
        [definition.model_dump() for definition in definitions],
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
        "<|im_start|>assistant\n"
        "<think>\n\n</think>\n\n"
    )


def token_text(vocabulary: Vocabulary, token: int) -> str:
    """Printable form of one token's bytes."""
    data = vocabulary.tokens.get(token)
    if data is None:
        return f"<token {token}>"
    return repr(data.decode("utf-8", "backslashreplace"))


def trace_step(
    vocabulary: Vocabulary, step: int, state: State,
    allowed: NDArray[np.intp], logits: NDArray[np.float64], token: int,
) -> bool:
    """Print one step to stderr; tell whether the mask changed the choice."""
    best = int(logits.argmax())
    print(
        f"step {step:3d}  {MODES[state[1]]:6s}  allowed={len(allowed):6d}  "
        f"model: {token_text(vocabulary, best)} ({logits[best]:.2f})  "
        f"chosen: {token_text(vocabulary, token)} ({logits[token]:.2f})"
        + ("  <- masked" if best != token else ""),
        file=sys.stderr,
    )
    return best != token


def generate(
    sdk: Small_LLM_Model, vocabulary: Vocabulary, grammar: Grammar,
    definitions: list[FunctionDefinition], prompt: str, *,
    cache: Cache | None = None,
    trace: bool = False,
) -> Result:
    """Generate one function call token by token under the grammar.

    ``cache`` maps grammar states to their allowed tokens; share it between
    calls that use the same grammar to skip repeated trie walks.
    """
    text = make_prompt(definitions, prompt)
    ids: list[int] = sdk.encode(text).tolist()[0]
    cache = {} if cache is None else cache
    state = grammar.start()
    output = bytearray()
    overrides = 0
    for step in range(MAX_NEW_TOKENS):
        logits = np.asarray(sdk.get_logits_from_input_ids(ids))
        if state not in cache:
            cache[state] = np.array(
                allowed_tokens(vocabulary, grammar, state), dtype=np.intp
            )
        allowed = cache[state]
        masked = np.full(logits.shape, -np.inf)
        masked[allowed] = logits[allowed]
        token = int(masked.argmax())
        if trace:
            overrides += trace_step(
                vocabulary, step, state, allowed, logits, token
            )
        following = grammar.consume(state, vocabulary.tokens[token])
        if following is None:
            raise ValueError("no token can continue the JSON object")
        state = following
        output += vocabulary.tokens[token]
        ids.append(token)
        if grammar.finished(state):
            if trace:
                print(f"done: {step + 1} tokens, the mask overrode the model "
                      f"{overrides} time(s)", file=sys.stderr)
            return Result(prompt=prompt, **json.loads(output.decode()))
    raise ValueError(f"no complete call within {MAX_NEW_TOKENS} tokens")


def generate_all(
    definitions: list[FunctionDefinition], prompts: list[Prompt], *,
    model: str = DEFAULT_MODEL, trace: bool = False,
) -> list[Result]:
    """Load the model once and process every prompt in order.

    A prompt that fails is reported on stderr and skipped, and Ctrl+C stops
    the loop, so the results produced so far are never lost.
    """
    sdk = Small_LLM_Model(model)
    vocabulary = load_vocabulary(sdk)
    grammar = compile_grammar(definitions)
    cache: Cache = {}
    results: list[Result] = []
    for index, item in enumerate(prompts, start=1):
        try:
            result = generate(
                sdk, vocabulary, grammar, definitions, item.prompt,
                cache=cache, trace=trace,
            )
        except KeyboardInterrupt:
            print(f"[{index}/{len(prompts)}] interrupted", file=sys.stderr)
            break
        except Exception as error:  # report it and go on with the next one
            print(f"[{index}/{len(prompts)}] error: {error}", file=sys.stderr)
            continue
        print(f"[{index}/{len(prompts)}] {result.name}", file=sys.stderr)
        results.append(result)
    return results
