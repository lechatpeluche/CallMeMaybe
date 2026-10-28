"""Incremental byte grammar for exact function schemas and JSON scalars."""

import json
import math

from pydantic import BaseModel, Field

from src.models import FunctionDefinition, ScalarType

# State = graph node, scalar mode, number/literal bytes, hex value, hex count.
State = tuple[int, int, bytes, int, int]
STRUCTURE = 0
STRING = 1
ESCAPE = 2
UNICODE = 3
HIGH_SLASH = 4
HIGH_U = 5
LOW_UNICODE = 6
UTF8_ONE = 10
UTF8_TWO = 11
UTF8_THREE = 12
UTF8_E0 = 13
UTF8_ED = 14
UTF8_F0 = 15
UTF8_F4 = 16
NUMBER_START = 20
NUMBER_SIGN = 21
NUMBER_ZERO = 22
NUMBER_INT = 23
NUMBER_DOT = 24
NUMBER_FRAC = 25
NUMBER_E = 26
NUMBER_E_SIGN = 27
NUMBER_EXP = 28
LITERAL = 30
JSON_WHITESPACE = b" \t\r\n"


class Grammar(BaseModel):
    """Store a fixed structural graph with typed scalar transitions."""

    edges: list[dict[int, int]] = Field(
        default_factory=lambda: [dict[int, int]()]
    )
    scalar_types: dict[int, ScalarType] = Field(default_factory=dict)
    scalar_ends: dict[int, int] = Field(default_factory=dict)
    complete: set[int] = Field(default_factory=set)
    whitespace: set[int] = Field(default_factory=lambda: {0})


def initial_state() -> State:
    """Return the state before the first output byte."""
    return (0, STRUCTURE, b"", 0, 0)


def literal(grammar: Grammar, node: int, text: str) -> int:
    """Add a JSON fragment and allow whitespace outside its strings."""
    in_string = False
    escaped = False
    for byte in text.encode("utf-8"):
        if not in_string:
            grammar.whitespace.add(node)
        if byte not in grammar.edges[node]:
            grammar.edges[node][byte] = len(grammar.edges)
            grammar.edges.append({})
        node = grammar.edges[node][byte]
        if escaped:
            escaped = False
        elif in_string and byte == 92:
            escaped = True
        elif byte == 34:
            in_string = not in_string
        if not in_string:
            grammar.whitespace.add(node)
    return node


def compile_grammar(definitions: list[FunctionDefinition]) -> Grammar:
    """Compile known names and ordered argument keys around scalar values."""
    grammar = Grammar()
    for definition in definitions:
        name = json.dumps(definition.name, ensure_ascii=False)
        node = literal(grammar, 0, '{"name":' + name + ',"parameters":{')
        parameters = definition.parameters.items()
        for index, (key, parameter) in enumerate(parameters):
            prefix = "," if index else ""
            key_json = json.dumps(key, ensure_ascii=False)
            node = literal(grammar, node, prefix + key_json + ":")
            grammar.scalar_types[node] = parameter.type
            after = len(grammar.edges)
            grammar.edges.append({})
            grammar.scalar_ends[node] = after
            node = after
        node = literal(grammar, node, "}}")
        grammar.complete.add(node)
    return grammar


def finished(grammar: Grammar, state: State) -> bool:
    """Require a complete structural path outside scalar literals."""
    return state[1] == STRUCTURE and state[0] in grammar.complete


def string_step(state: State, byte: int) -> State | None:
    """Advance a JSON string, including strict UTF-8 and surrogate pairs."""
    node, mode, buffer, value, remaining = state
    if mode == ESCAPE:
        if byte in b'"\\/bfnrt':
            return (node, STRING, b"", 0, 0)
        if byte == ord("u"):
            return (node, UNICODE, b"", 0, 4)
        return None
    if mode in (UNICODE, LOW_UNICODE):
        digit = chr(byte).lower()
        if digit not in "0123456789abcdef":
            return None
        value = value * 16 + int(digit, 16)
        remaining -= 1
        if remaining:
            return (node, mode, b"", value, remaining)
        if mode == LOW_UNICODE:
            if not 0xDC00 <= value <= 0xDFFF:
                return None
        elif 0xD800 <= value <= 0xDBFF:
            return (node, HIGH_SLASH, b"", 0, 0)
        elif 0xDC00 <= value <= 0xDFFF:
            return None
        return (node, STRING, b"", 0, 0)
    if mode == HIGH_SLASH:
        return (node, HIGH_U, b"", 0, 0) if byte == 92 else None
    if mode == HIGH_U:
        return (node, LOW_UNICODE, b"", 0, 4) if byte == 117 else None
    utf8 = {
        UTF8_ONE: (0x80, 0xBF, STRING),
        UTF8_TWO: (0x80, 0xBF, UTF8_ONE),
        UTF8_THREE: (0x80, 0xBF, UTF8_TWO),
        UTF8_E0: (0xA0, 0xBF, UTF8_ONE),
        UTF8_ED: (0x80, 0x9F, UTF8_ONE),
        UTF8_F0: (0x90, 0xBF, UTF8_TWO),
        UTF8_F4: (0x80, 0x8F, UTF8_TWO),
    }
    if mode in utf8:
        low, high, next_mode = utf8[mode]
        return (node, next_mode, b"", 0, 0) if low <= byte <= high else None
    if byte == 92:
        return (node, ESCAPE, b"", 0, 0)
    if 0x20 <= byte < 0x80 and byte != 34:
        return state
    if 0xC2 <= byte <= 0xDF:
        return (node, UTF8_ONE, b"", 0, 0)
    if byte == 0xE0:
        return (node, UTF8_E0, b"", 0, 0)
    if byte == 0xED:
        return (node, UTF8_ED, b"", 0, 0)
    if 0xE1 <= byte <= 0xEF:
        return (node, UTF8_TWO, b"", 0, 0)
    if byte == 0xF0:
        return (node, UTF8_F0, b"", 0, 0)
    if byte == 0xF4:
        return (node, UTF8_F4, b"", 0, 0)
    if 0xF1 <= byte <= 0xF3:
        return (node, UTF8_THREE, b"", 0, 0)
    return None


def number_step(
    grammar: Grammar, state: State, byte: int
) -> State | None:
    """Advance the JSON number DFA, checking finiteness at its delimiter."""
    node, mode, buffer, _, _ = state
    integer = grammar.scalar_types[node] == "integer"
    next_mode: int | None = None
    if mode == NUMBER_START and byte == 45:
        next_mode = NUMBER_SIGN
    elif mode in (NUMBER_START, NUMBER_SIGN) and byte == 48:
        next_mode = NUMBER_ZERO
    elif mode in (NUMBER_START, NUMBER_SIGN) and 49 <= byte <= 57:
        next_mode = NUMBER_INT
    elif mode == NUMBER_INT and 48 <= byte <= 57:
        next_mode = NUMBER_INT
    elif mode in (NUMBER_ZERO, NUMBER_INT) and byte == 46 and not integer:
        next_mode = NUMBER_DOT
    elif mode in (NUMBER_DOT, NUMBER_FRAC) and 48 <= byte <= 57:
        next_mode = NUMBER_FRAC
    elif mode in (NUMBER_ZERO, NUMBER_INT, NUMBER_FRAC):
        if byte in (69, 101) and not integer:
            next_mode = NUMBER_E
    elif mode == NUMBER_E and byte in (43, 45):
        next_mode = NUMBER_E_SIGN
    if mode in (NUMBER_E, NUMBER_E_SIGN, NUMBER_EXP) and 48 <= byte <= 57:
        next_mode = NUMBER_EXP
    if next_mode is not None:
        return (node, next_mode, buffer + bytes((byte,)), 0, 0)
    if mode not in (NUMBER_ZERO, NUMBER_INT, NUMBER_FRAC, NUMBER_EXP):
        return None
    if b"." in buffer or b"e" in buffer.lower():
        if not math.isfinite(float(buffer)):
            return None
    after = (grammar.scalar_ends[node], STRUCTURE, b"", 0, 0)
    return step(grammar, after, byte)


def step(grammar: Grammar, state: State, byte: int) -> State | None:
    """Consume exactly one byte, rejecting any grammar or schema violation."""
    node, mode, buffer, _, _ = state
    if mode == STRUCTURE:
        if byte in JSON_WHITESPACE and node in grammar.whitespace:
            return state
        kind = grammar.scalar_types.get(node)
        if kind == "string":
            return (node, STRING, b"", 0, 0) if byte == 34 else None
        if kind in ("number", "integer"):
            return number_step(
                grammar, (node, NUMBER_START, b"", 0, 0), byte
            )
        if kind in ("boolean", "null"):
            options = (b"true", b"false") if kind == "boolean" else (b"null",)
            for option in options:
                if byte == option[0]:
                    return (node, LITERAL, option[1:], 0, 0)
            return None
        target = grammar.edges[node].get(byte)
        return (target, STRUCTURE, b"", 0, 0) if target is not None else None
    if mode == LITERAL:
        if byte != buffer[0]:
            return None
        if len(buffer) == 1:
            return (grammar.scalar_ends[node], STRUCTURE, b"", 0, 0)
        return (node, LITERAL, buffer[1:], 0, 0)
    if mode >= NUMBER_START:
        return number_step(grammar, state, byte)
    if mode == STRING and byte == 34:
        return (grammar.scalar_ends[node], STRUCTURE, b"", 0, 0)
    return string_step(state, byte)


def consume(grammar: Grammar, state: State, data: bytes) -> State | None:
    """Check all token bytes, including multiple structural boundaries."""
    current = state
    for byte in data:
        next_state = step(grammar, current, byte)
        if next_state is None:
            return None
        current = next_state
    return current
