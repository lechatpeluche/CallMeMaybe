"""Recover token bytes and traverse their trie with the JSON grammar."""

from pathlib import Path

from pydantic import BaseModel, Field

from src.files import read_json
from src.grammar import Grammar, State, step
from src.sdk import ModelAdapter


class Vocabulary(BaseModel):
    """Represent allowed tokenizer IDs as bytes and a shared-prefix trie."""

    tokens: dict[int, bytes]
    children: list[dict[int, int]] = Field(
        default_factory=lambda: [dict[int, int]()]
    )
    endings: dict[int, list[int]] = Field(default_factory=dict)


def byte_alphabet() -> dict[str, int]:
    """Invert Qwen2/GPT-2's reversible byte-to-Unicode alphabet."""
    visible = list(range(33, 127)) + list(range(161, 173))
    visible += list(range(174, 256))
    alphabet = dict(zip(visible, visible))
    extra = 256
    for byte in range(256):
        if byte not in alphabet:
            alphabet[byte] = extra
            extra += 1
    return {chr(character): byte for byte, character in alphabet.items()}


def build_vocabulary(tokens: dict[int, bytes]) -> Vocabulary:
    """Construct a byte trie, preserving multiple IDs for identical tokens."""
    vocabulary = Vocabulary(tokens=tokens)
    for token_id, data in tokens.items():
        if token_id < 0 or not data:
            raise ValueError("Expected nonnegative IDs and nonempty tokens")
        node = 0
        for byte in data:
            if byte not in vocabulary.children[node]:
                vocabulary.children[node][byte] = len(vocabulary.children)
                vocabulary.children.append({})
            node = vocabulary.children[node][byte]
        vocabulary.endings.setdefault(node, []).append(token_id)
    return vocabulary


def load_vocabulary(model: ModelAdapter) -> Vocabulary:
    """Read public SDK files; added non-special tokens are literal UTF-8."""
    raw = read_json(Path(model.sdk.get_path_to_vocab_file()))
    tokenizer = read_json(Path(model.sdk.get_path_to_tokenizer_file()))
    if not isinstance(raw, dict) or not isinstance(tokenizer, dict):
        raise ValueError("SDK tokenizer files must contain JSON objects")
    if tokenizer.get("model", {}).get("type") != "BPE":
        raise ValueError("Expected the Qwen BPE tokenizer")
    reverse = byte_alphabet()
    tokens: dict[int, bytes] = {}
    for text, token_id in raw.items():
        if not isinstance(text, str) or type(token_id) is not int:
            raise ValueError("Invalid SDK vocabulary entry")
        if token_id in tokens:
            raise ValueError("Duplicate SDK vocabulary ID")
        try:
            tokens[token_id] = bytes(reverse[character] for character in text)
        except KeyError as error:
            raise ValueError("Invalid BPE byte-alphabet character") from error
    for token in tokenizer.get("added_tokens", []):
        token_id = token["id"]
        if type(token_id) is not int or type(token["special"]) is not bool:
            raise ValueError("Invalid added-token metadata")
        if token["special"]:
            tokens.pop(token_id, None)
        else:
            tokens[token_id] = token["content"].encode("utf-8")
    return build_vocabulary(tokens)


def allowed_tokens(
    vocabulary: Vocabulary, grammar: Grammar, state: State
) -> list[int]:
    """Visit shared prefixes once and reject tokens on their first bad byte."""
    allowed: list[int] = []
    stack = [(0, state)]
    while stack:
        node, current = stack.pop()
        allowed.extend(vocabulary.endings.get(node, ()))
        for byte, child in vocabulary.children[node].items():
            next_state = step(grammar, current, byte)
            if next_state is not None:
                stack.append((child, next_state))
    return allowed
