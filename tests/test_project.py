"""Edge-case tests that run without loading the model."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.__main__ import main
from src.decoder import Vocabulary, allowed_tokens, byte_alphabet, generate
from src.grammar import compile_grammar
from src.models import FunctionDefinition


def function(name: str = "fn", **types: str) -> FunctionDefinition:
    """Build a definition whose parameters have the given scalar types."""
    return FunctionDefinition.model_validate({
        "name": name, "description": "test",
        "parameters": {key: {"type": kind} for key, kind in types.items()},
        "returns": {"type": "string"},
    })


def call(value: str | bytes, name: str = "fn") -> bytes:
    """Wrap one raw JSON value into a call of ``name`` with parameter x."""
    if isinstance(value, str):
        value = value.encode()
    head = b'{"name":"' + name.encode() + b'","parameters":{"x":'
    return head + value + b"}}"


def accepts(definition: FunctionDefinition, text: bytes) -> bool:
    """Tell whether the grammar of one function accepts a complete call."""
    grammar = compile_grammar([definition])
    state = grammar.consume(grammar.start(), text)
    return state is not None and grammar.finished(state)


def test_numbers() -> None:
    number = function(x="number")
    for good in ("0", "-0", "42", "-42", str(2**70), "0.5", "-0.125", "10.25"):
        assert accepts(number, call(good)), good
    for bad in ("01", "+1", ".5", "1.", "-", '"42"', "true", "1e5", "1 2"):
        assert not accepts(number, call(bad)), bad
    integer = function(x="integer")
    assert accepts(integer, call("-7"))
    assert not accepts(integer, call("1.5"))


def test_literals() -> None:
    boolean = function(x="boolean")
    assert accepts(boolean, call("true")) and accepts(boolean, call("false"))
    assert not accepts(boolean, call("0"))
    assert not accepts(boolean, call('"t"'))
    null = function(x="null")
    assert accepts(null, call("null")) and not accepts(null, call("false"))


def test_strings() -> None:
    string = function(x="string")
    texts = ("", 'say "hi"', "back\\slash", "tab\tnew\nline", "café 世界 👋",
             r"\d+\s*", "C:\\tmp\\notes.txt")
    for text in texts:
        assert accepts(string, call(json.dumps(text, ensure_ascii=False)))
    for bad in (b'"raw\nline"', b'"\\x41"', b'"\x80"', b'"\xe2\x82"',
                b'"\xe2\x82\xac\xac"', b"42"):
        assert not accepts(string, call(bad)), bad
    grammar = compile_grammar([string])
    partial = grammar.consume(grammar.start(), call(b'"\xe2')[:-2])
    assert partial is not None and grammar.consume(partial, b'"}}') is None
    whole = grammar.consume(partial, b'\x82\xac"}}')
    assert whole is not None and grammar.finished(whole)


def test_structure() -> None:
    alpha = function("alpha", a="integer", b="string")
    definitions = [alpha, function("beta")]
    grammar = compile_grammar(definitions)

    def ok(text: bytes) -> bool:
        state = grammar.consume(grammar.start(), text)
        return state is not None and grammar.finished(state)

    assert ok(b'{"name":"alpha","parameters":{"a":1,"b":"x"}}')
    assert ok(b'{"name":"beta","parameters":{}}')
    spaced = (b' {\n"name" : "alpha" ,\t"parameters" : '
              b'{ "a" : 1 , "b" : "x" } }')
    assert ok(spaced)
    assert not ok(b'{"name":"gamma","parameters":{}}')
    assert not ok(b'{"name":"alpha","parameters":{"b":"x","a":1}}')
    assert not ok(b'{"name":"alpha","parameters":{"a":1}}')
    assert not ok(b'{"name":"alpha","parameters":{"a":1,"b":"x","c":2}}')
    assert not ok(b'{"na me":"beta","parameters":{}}')
    assert not ok(b'{"name":"beta","parameters":{}}}')
    fresh = compile_grammar([function("beta")])
    assert len(fresh.edges) < len(grammar.edges)


def test_masking() -> None:
    """The best allowed token wins even when a forbidden one scores higher."""
    definitions = [function("log_measurement"), function("reset")]
    vocabulary = Vocabulary(tokens={
        0: b'{"name":', 1: b' "', 2: b'"log_measurement', 3: b"reset",
        4: b'", "parameters": {}}', 5: b"<|im_end|>",
    })
    scores = ([10, 0, 0, 0, 0, 99], [0, 37, 11, 0, 0, 99],
              [0, 0, 0, 40, 0, 99], [0, 0, 0, 0, 40, 99])
    sdk = SimpleNamespace(
        encode=lambda text: SimpleNamespace(tolist=lambda: [[7]]),
        get_logits_from_input_ids=lambda ids: scores[len(ids) - 1],
    )
    for arranged in (definitions, definitions[::-1]):
        grammar = compile_grammar(arranged)
        assert allowed_tokens(vocabulary, grammar, grammar.start()) == [0]
        result = generate(sdk, vocabulary, grammar, arranged, "Reset it")
        assert result.name == "reset" and result.parameters == {}
    assert sorted(byte_alphabet().values()) == list(range(256))
    assert byte_alphabet()["Ġ"] == ord(" ")


def test_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    functions = tmp_path / "functions.json"
    prompts = tmp_path / "prompts.json"
    output = tmp_path / "out.json"
    argv = ["--functions_definition", str(functions), "--input", str(prompts),
            "--output", str(output)]
    good = [function(x="number").model_dump()]
    bad_type = [dict(good[0], parameters={"x": {"type": "object"}})]
    cases = (
        (None, '[{"prompt": "x"}]'),
        ("[", '[{"prompt": "x"}]'),
        (json.dumps(good), '[{"prompt": 1}]'),
        (json.dumps(good), '{"prompt": "x"}'),
        (json.dumps(bad_type), '[{"prompt": "x"}]'),
        (json.dumps(good + good), '[{"prompt": "x"}]'),
        ("[]", '[{"prompt": "x"}]'),
    )
    for functions_text, prompts_text in cases:
        functions.unlink(missing_ok=True)
        if functions_text is not None:
            functions.write_text(functions_text, encoding="utf-8")
        prompts.write_text(prompts_text, encoding="utf-8")
        assert main(argv) == 1, (functions_text, prompts_text)
        assert capsys.readouterr().err.startswith("Error:")
        assert not output.exists()
    functions.write_text(json.dumps(good), encoding="utf-8")
    prompts.write_text("[]", encoding="utf-8")
    assert main(argv) == 0
    assert json.loads(output.read_text(encoding="utf-8")) == []
