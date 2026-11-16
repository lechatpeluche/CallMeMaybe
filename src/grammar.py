"""Byte-level grammar: which bytes may follow the JSON generated so far.

The grammar is a graph of fixed JSON tokens (braces, keys, function names,
``true``/``false``/``null``) with typed slots for string and number values.
A state is ``(node, mode, pending)``: the graph node, the mode of the small
automaton for strings and numbers, and the UTF-8 continuation state.
``pending`` is a remaining byte count, or a special lead byte whose first
continuation has a narrower valid range.
"""

import json

from pydantic import BaseModel

from src.models import FunctionDefinition, ScalarType

State = tuple[int, int, int]
MODES = ("STRUCT", "STRING", "ESCAPE", "SIGN", "ZERO", "INT", "DOT", "FRAC")
STRUCT, STRING, ESCAPE, SIGN, ZERO, INT, DOT, FRAC = range(len(MODES))
WHITESPACE = b" \t\r\n"
DIGITS = b"0123456789"
QUOTE, BACKSLASH, MINUS, POINT = b'"\\-.'
UTF8_FIRST = {
    0xE0: (0xA0, 0xBF, 1),  # exclude overlong three-byte encodings
    0xED: (0x80, 0x9F, 1),  # exclude UTF-16 surrogates
    0xF0: (0x90, 0xBF, 2),  # exclude overlong four-byte encodings
    0xF4: (0x80, 0x8F, 2),  # stop at U+10FFFF
}


class Grammar(BaseModel):
    """Graph of JSON tokens plus value slots for one set of functions."""

    edges: list[dict[int, int]] = [{}]
    spaces: set[int] = set()
    values: dict[int, tuple[ScalarType, int]] = {}
    final: set[int] = set()

    def add(self, node: int, token: str, end: int | None = None) -> int:
        """Attach one JSON token after ``node`` and return its last node.

        Whitespace may precede a token. Existing edges are reused, so
        functions sharing a prefix share nodes. ``end`` joins the last byte
        to an existing node, which lets ``true`` and ``false`` meet again.
        """
        self.spaces.add(node)
        data = token.encode()
        for index, byte in enumerate(data):
            if byte not in self.edges[node]:
                if end is not None and index == len(data) - 1:
                    self.edges[node][byte] = end
                else:
                    self.edges.append({})
                    self.edges[node][byte] = len(self.edges) - 1
            node = self.edges[node][byte]
        return node

    def value(self, node: int, kind: ScalarType) -> int:
        """Attach a value slot of type ``kind``; return the node after it."""
        self.edges.append({})
        after = len(self.edges) - 1
        if kind == "boolean":
            self.add(node, "true", after)
            self.add(node, "false", after)
        elif kind == "null":
            self.add(node, "null", after)
        else:
            self.spaces.add(node)
            self.values[node] = (kind, after)
        return after

    def start(self) -> State:
        """Return the state before the first byte."""
        return (0, STRUCT, 0)

    def finished(self, state: State) -> bool:
        """Tell whether the state closes a complete function call."""
        return state[1] == STRUCT and state[0] in self.final

    def step(self, state: State, byte: int) -> State | None:
        """Consume one byte, or return None if the grammar forbids it."""
        node, mode, pending = state
        if mode == STRUCT:
            if byte in WHITESPACE and node in self.spaces:
                return state
            if node in self.values:
                kind, after = self.values[node]
                if kind == "string":
                    return (after, STRING, 0) if byte == QUOTE else None
                return self.number(state, byte)
            target = self.edges[node].get(byte)
            return None if target is None else (target, STRUCT, 0)
        if mode == ESCAPE:
            return (node, STRING, 0) if byte in b'"\\/bfnrt' else None
        if mode != STRING:
            return self.number(state, byte)
        if pending:
            low, high, remaining = UTF8_FIRST.get(
                pending, (0x80, 0xBF, pending - 1)
            )
            if low <= byte <= high:
                return (node, STRING, remaining)
            return None
        if byte == QUOTE:
            return (node, STRUCT, 0)
        if byte == BACKSLASH:
            return (node, ESCAPE, 0)
        if 0x20 <= byte < 0x80:
            return state
        if 0xC2 <= byte <= 0xDF:
            return (node, STRING, 1)
        if byte in UTF8_FIRST:
            return (node, STRING, byte)
        if 0xE0 <= byte <= 0xEF:
            return (node, STRING, 2)
        if 0xF0 <= byte <= 0xF4:
            return (node, STRING, 3)
        return None

    def number(self, state: State, byte: int) -> State | None:
        """Advance a JSON number; any other byte ends a complete number."""
        node, mode, _ = state
        kind, after = self.values[node]
        digit = byte in DIGITS
        if mode == STRUCT and byte == MINUS:
            return (node, SIGN, 0)
        if mode in (STRUCT, SIGN) and digit:
            return (node, ZERO if byte == DIGITS[0] else INT, 0)
        if mode == INT and digit:
            return state
        if mode in (ZERO, INT) and byte == POINT and kind == "number":
            return (node, DOT, 0)
        if mode in (DOT, FRAC) and digit:
            return (node, FRAC, 0)
        if mode in (ZERO, INT, FRAC):
            return self.step((after, STRUCT, 0), byte)
        return None

    def consume(self, state: State, data: bytes) -> State | None:
        """Consume every byte of ``data``; None if any byte is forbidden."""
        for byte in data:
            following = self.step(state, byte)
            if following is None:
                return None
            state = following
        return state


def compile_grammar(definitions: list[FunctionDefinition]) -> Grammar:
    """Build the grammar of ``{"name": <a function>, "parameters": {...}}``.

    Parameters must appear in definition order, and every one is required.
    """
    grammar = Grammar()
    for definition in definitions:
        node = 0
        name = json.dumps(definition.name, ensure_ascii=False)
        for token in ("{", '"name"', ":", name, ",", '"parameters"', ":", "{"):
            node = grammar.add(node, token)
        parameters = definition.parameters.items()
        for index, (key, parameter) in enumerate(parameters):
            if index:
                node = grammar.add(node, ",")
            node = grammar.add(node, json.dumps(key, ensure_ascii=False))
            node = grammar.add(node, ":")
            node = grammar.value(node, parameter.type)
        node = grammar.add(grammar.add(node, "}"), "}")
        grammar.final.add(node)
    return grammar
