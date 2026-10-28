"""Greedy decoding with grammar-masked logits through the public SDK API."""

import json
import sys
from typing import Any

import numpy as np
from llm_sdk import Small_LLM_Model
from pydantic import BaseModel

from src.grammar import Grammar, State, compile_grammar
from src.models import FunctionDefinition, Prompt, Result

MAX_NEW_TOKENS = 512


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


def make_prompt(definitions: list[FunctionDefinition], request: str) -> str:
    """Build a Qwen chat prompt with the functions and no thinking block."""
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
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def generate(
    sdk: Small_LLM_Model, vocabulary: Vocabulary, grammar: Grammar,
    definitions: list[FunctionDefinition], prompt: str,
) -> Result:
    """Generate one function call token by token under the grammar."""
    ids: list[int] = sdk.encode(make_prompt(definitions, prompt)).tolist()[0]
    state = grammar.start()
    output = bytearray()
    for _ in range(MAX_NEW_TOKENS):
        logits = np.asarray(sdk.get_logits_from_input_ids(ids))
        allowed = allowed_tokens(vocabulary, grammar, state)
        masked = np.full(logits.shape, -np.inf)
        masked[allowed] = logits[allowed]
        token = int(masked.argmax())
        following = grammar.consume(state, vocabulary.tokens[token])
        if following is None:
            raise ValueError("no token can continue the JSON object")
        state = following
        output += vocabulary.tokens[token]
        ids.append(token)
        if grammar.finished(state):
            return Result(prompt=prompt, **json.loads(output.decode()))
    raise ValueError(f"no complete call within {MAX_NEW_TOKENS} tokens")


def generate_all(
    definitions: list[FunctionDefinition], prompts: list[Prompt]
) -> list[Result]:
    """Load the model once and process every prompt in order."""
    sdk = Small_LLM_Model()
    vocabulary = load_vocabulary(sdk)
    grammar = compile_grammar(definitions)
    results: list[Result] = []
    for index, item in enumerate(prompts, start=1):
        result = generate(sdk, vocabulary, grammar, definitions, item.prompt)
        print(f"[{index}/{len(prompts)}] {result.name}", file=sys.stderr)
        results.append(result)
    return results
