"""Adversarial byte grammar, token masking, and SDK-boundary tests."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from src.decoder import generate_call, select_token
from src.grammar import compile_grammar, consume, finished, initial_state
from src.models import FunctionDefinition
from src.sdk import ModelAdapter, load_model
from src.vocabulary import allowed_tokens, build_vocabulary, byte_alphabet
from src.vocabulary import load_vocabulary


def function(
    types: dict[str, str], name: str = "custom"
) -> FunctionDefinition:
    """Construct a runtime schema with arbitrary names and scalar types."""
    return FunctionDefinition.model_validate({
        "name": name, "description": "Test dynamic arguments",
        "parameters": {key: {"type": kind} for key, kind in types.items()},
        "returns": {"type": "array", "items": {"type": "object"}},
    })


def accepts(definition: FunctionDefinition, text: bytes) -> bool:
    """Check whether the byte grammar accepts a complete object."""
    grammar = compile_grammar([definition])
    state = consume(grammar, initial_state(), text)
    return state is not None and finished(grammar, state)


def scalar_text(value: str) -> bytes:
    """Embed a raw scalar literal into an otherwise valid compact call."""
    return ('{"name":"custom","parameters":{"value":' + value + '}}').encode()


def test_number_grammar() -> None:
    """Cover exact integers, fractions, exponents, overflow and JSON syntax."""
    definition = function({"value": "number"})
    for value in (
        "0", "-0", "42", "-42", str(2**100 + 1), "0.5", "-0.125",
        "1e10", "1E-100", "2.25e+4", "1e308", "1e-999",
    ):
        assert accepts(definition, scalar_text(value)), value
    for value in (
        "01", "+1", ".5", "1.", "1e", "-", "NaN", "Infinity", "1e309",
        "true", '"42"', "null", "[]", "1e+", "--1", "1.2.3",
    ):
        assert not accepts(definition, scalar_text(value)), value
    integer = function({"value": "integer"})
    assert accepts(integer, scalar_text(str(2**100 + 1)))
    for value in ("1.0", "1e2", "false"):
        assert not accepts(integer, scalar_text(value))


def test_strings_and_utf8() -> None:
    """Exercise escapes, Unicode boundaries, surrogates and malformed UTF-8."""
    definition = function({"value": "string"})
    grammar = compile_grammar([definition])
    for value in ("", 'quotes " / \\ \n\t', "café 世界 👋", r"\d+\s*", "a\x00b"):
        encoded = scalar_text(json.dumps(value, ensure_ascii=False))
        state = initial_state()
        for byte in encoded:
            next_state = consume(grammar, state, bytes((byte,)))
            assert next_state is not None, value
            state = next_state
        assert finished(grammar, state), value
    assert accepts(definition, scalar_text(r'"\uD83D\uDE00"'))
    for bad in (r'"\x20"', r'"\uD800"', r'"\uDC00"', r'"\uD800\u0041"'):
        assert not accepts(definition, scalar_text(bad)), bad
    prefix = b'{"name":"custom","parameters":{"value":"'
    suffix = b'"}}'
    for bad_utf8 in (
        b"\x80", b"\xc0\xaf", b"\xed\xa0\x80", b"\xf4\x90\x80\x80",
        b"\xf5\x80\x80\x80", b"\xe2\x82", b"\x01", b"\n",
    ):
        assert not accepts(definition, prefix + bad_utf8 + suffix), bad_utf8
    partial = consume(grammar, initial_state(), prefix + b"\xe2")
    assert partial is not None
    assert consume(grammar, partial, b'"}}') is None
    final = consume(grammar, partial, b"\x82\xac" + suffix)
    assert final is not None and finished(grammar, final)


def test_schemas_and_token_boundaries() -> None:
    """Accept new names and whole-token transitions, rejecting extra fields."""
    definitions = [
        function({}, "none"),
        function({"flag": "boolean", "blank": "null", "n": "integer"}, "new"),
    ]
    good = b'{"name":"new","parameters":{"flag":false,"blank":null,"n":4}}'
    for arranged in (definitions, list(reversed(definitions))):
        grammar = compile_grammar(arranged)
        state = consume(grammar, initial_state(), good)
        assert state is not None and finished(grammar, state)
        vocabulary = build_vocabulary({
            0: good, 1: good + b"extra", 2: good.replace(b"false", b'"false"'),
            3: b'{"name":"none","parameters":{}}',
            4: b'{"name":"unknown","parameters":{}}',
        })
        allowed = allowed_tokens(vocabulary, grammar, initial_state())
        assert set(allowed) == {0, 3}
    assert accepts(definitions[0], b'{"name":"none","parameters":{}}')
    for bad in (
        good.replace(b'"n":4', b'"n":4,"extra":1'),
        good.replace(b',"n":4', b""),
        good.replace(b'"blank":null', b'"blank":false'),
        good.replace(b'"flag":false', b'"flag":0'),
    ):
        assert not accepts(definitions[1], bad), bad
    weird = function({'a"b': "string"}, "名\n")
    text = json.dumps({
        "name": weird.name, "parameters": {'a"b': "ok"}
    }, ensure_ascii=False, separators=(",", ":")).encode()
    assert accepts(weird, text)


def test_whitespace_selection_regression() -> None:
    """Keep a leading-space quote token from forcing an unrelated name."""
    definitions = [function({}, "log_measurement"), function({}, "reset")]
    vocabulary = build_vocabulary({
        0: b'{"name":', 1: b' "', 2: b'"log_measurement', 3: b'reset',
        4: b'", "parameters": {}}\n',
    })
    scores = (
        [10.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 37.0, 11.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 40.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 40.0],
    )
    sdk = SimpleNamespace(
        encode=lambda text: SimpleNamespace(tolist=lambda: [[99]]),
        get_logits_from_input_ids=lambda ids: scores[len(ids) - 1],
    )
    for arranged in (definitions, list(reversed(definitions))):
        result = generate_call(
            ModelAdapter(sdk=sdk), vocabulary, compile_grammar(arranged),
            arranged, "Reset it",
        )
        assert result.name == "reset"
    for kind, value in (
        ("string", '"a b"'), ("integer", "42"),
        ("boolean", "true"), ("null", "null"),
    ):
        text = (
            ' \n{ "name" : "custom" , "parameters" : { "value" : '
            + value + ' \t} \r} \n'
        ).encode()
        assert accepts(function({"value": kind}), text)
    assert not accepts(
        function({"value": "number"}), scalar_text("1 2")
    )
    assert not accepts(
        function({}), b'{"na me":"custom","parameters":{}}'
    )


def test_mask_and_generation_limits() -> None:
    """Make forbidden logits win before masking and check explicit failures."""
    definition = function({"value": "integer"})
    good = scalar_text(str(2**60 + 1))
    vocabulary = build_vocabulary({0: good, 1: scalar_text("true")})
    sdk = SimpleNamespace(
        encode=lambda text: SimpleNamespace(tolist=lambda: [[2]]),
        get_logits_from_input_ids=lambda ids: [1.0, 100.0, 1000.0],
    )
    model = ModelAdapter(sdk=sdk)
    grammar = compile_grammar([definition])
    result = generate_call(model, vocabulary, grammar, [definition], "request")
    assert result.parameters["value"] == 2**60 + 1
    assert type(result.parameters["value"]) is int
    assert select_token(np.array([float("nan"), 1.0, 100.0]), [0, 1]) == 1
    for logits, allowed in ((np.array([1.0]), []), (np.array([-np.inf]), [0])):
        try:
            select_token(logits, allowed)
        except ValueError:
            pass
        else:
            raise AssertionError("Expected no-token error")
    with patch("src.decoder.MAX_NEW_TOKENS", 0):
        try:
            generate_call(model, vocabulary, grammar, [definition], "request")
        except ValueError as error:
            assert "new tokens" in str(error)
        else:
            raise AssertionError("Expected generation limit")
    with patch("src.decoder.MAX_CONTEXT_TOKENS", 1):
        try:
            generate_call(model, vocabulary, grammar, [definition], "request")
        except ValueError as error:
            assert "context limit" in str(error)
        else:
            raise AssertionError("Expected context limit")


def test_vocabulary_and_added_tokens() -> None:
    """Invert all byte values and treat added tokens as literal UTF-8."""
    alphabet = byte_alphabet()
    assert set(alphabet.values()) == set(range(256))
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        vocab = root / "vocab.json"
        tokenizer = root / "tokenizer.json"
        vocab.write_text(json.dumps({"Ġ": 0, "A": 1}), encoding="utf-8")
        tokenizer.write_text(json.dumps({
            "model": {"type": "BPE"},
            "added_tokens": [
                {"id": 2, "content": "Ġ世界", "special": False},
                {"id": 3, "content": "<|eos|>", "special": True},
            ],
        }), encoding="utf-8")
        model = ModelAdapter(sdk=SimpleNamespace(
            get_path_to_vocab_file=lambda: str(vocab),
            get_path_to_tokenizer_file=lambda: str(tokenizer),
        ))
        vocabulary = load_vocabulary(model)
        assert vocabulary.tokens == {0: b" ", 1: b"A", 2: "Ġ世界".encode()}
        assert 3 not in vocabulary.tokens


def test_sdk_retry_boundary() -> None:
    """Retry accelerator initialization once, never a generic network error."""
    factory = Mock(side_effect=[RuntimeError("MPS not available"), object()])
    with patch.dict("sys.modules", {"llm_sdk": SimpleNamespace(
        Small_LLM_Model=factory
    )}):
        load_model()
    assert factory.call_count == 2
    assert factory.call_args.kwargs == {"device": "cpu"}
    factory = Mock(side_effect=RuntimeError("network unavailable"))
    with patch.dict("sys.modules", {"llm_sdk": SimpleNamespace(
        Small_LLM_Model=factory
    )}):
        try:
            load_model()
        except RuntimeError:
            pass
        else:
            raise AssertionError("Expected network error")
    assert factory.call_count == 1


def load_tests(
    loader: unittest.TestLoader, tests: unittest.TestSuite, pattern: str | None
) -> unittest.TestSuite:
    """Register standard-library functional tests."""
    return unittest.TestSuite(unittest.FunctionTestCase(test) for test in (
        test_number_grammar, test_strings_and_utf8,
        test_schemas_and_token_boundaries,
        test_whitespace_selection_regression,
        test_mask_and_generation_limits,
        test_vocabulary_and_added_tokens, test_sdk_retry_boundary,
    ))
