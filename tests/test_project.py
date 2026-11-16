"""Edge-case tests that run without loading the model."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import src.decoder as decoder
from src.__main__ import main
from src.decoder import (Cache, Vocabulary, allowed_tokens, byte_alphabet,
                         generate, load_vocabulary, make_prompt)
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


def scripted_sdk(scores: list[list[float]]) -> Any:
    """Fake SDK whose logits at step ``i`` are ``scores[i]``."""
    return SimpleNamespace(
        encode=lambda text: SimpleNamespace(tolist=lambda: [[7]]),
        get_logits_from_input_ids=lambda ids: scores[len(ids) - 1],
    )


RESET = [function("log_measurement"), function("reset")]
RESET_VOCABULARY = Vocabulary(tokens={
    0: b'{"name":', 1: b' "', 2: b'"log_measurement', 3: b"reset",
    4: b'", "parameters": {}}', 5: b"<|im_end|>",
})
RESET_SCORES: list[list[float]] = [
    [10, 0, 0, 0, 0, 99], [0, 37, 11, 0, 0, 99],
    [0, 0, 0, 40, 0, 99], [0, 0, 0, 0, 40, 99],
]


def test_numbers() -> None:
    """Accept supported numbers; reject bad syntax and fractional integers."""
    number = function(x="number")
    for good in ("0", "-0", "42", "-42", str(2**70), "0.5", "-0.125", "10.25"):
        assert accepts(number, call(good)), good
    for bad in ("01", "+1", ".5", "1.", "-", '"42"', "true", "1e5", "1 2"):
        assert not accepts(number, call(bad)), bad
    integer = function(x="integer")
    assert accepts(integer, call("-7"))
    assert not accepts(integer, call("1.5"))


def test_literals() -> None:
    """Accept only the JSON literals allowed by boolean and null types."""
    boolean = function(x="boolean")
    assert accepts(boolean, call("true")) and accepts(boolean, call("false"))
    assert not accepts(boolean, call("0"))
    assert not accepts(boolean, call('"t"'))
    null = function(x="null")
    assert accepts(null, call("null")) and not accepts(null, call("false"))


def test_strings() -> None:
    """Accept strings and escapes while rejecting invalid UTF-8 boundaries."""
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
    """Enforce function names, ordered required keys, and JSON structure."""
    alpha = function("alpha", a="integer", b="string")
    definitions = [alpha, function("beta")]
    grammar = compile_grammar(definitions)

    def ok(text: bytes) -> bool:
        """Return whether the shared grammar accepts the complete call."""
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
    """Choose the best allowed token regardless of function order."""
    sdk = scripted_sdk(RESET_SCORES)
    for arranged in (RESET, RESET[::-1]):
        grammar = compile_grammar(arranged)
        start = grammar.start()
        assert allowed_tokens(RESET_VOCABULARY, grammar, start) == [0]
        result = generate(sdk, RESET_VOCABULARY, grammar, arranged, "Reset it")
        assert result.name == "reset" and result.parameters == {}


def test_values_across_tokens() -> None:
    """Preserve number, UTF-8, and escape state across token boundaries."""
    definitions = [function(x="number", y="string")]
    vocabulary = Vocabulary(tokens={
        0: b'{"name":"fn","parameters":{"x":', 1: b"1", 2: b"2", 3: b".",
        4: b',"y":"', 5: b"\xe2\x82", 6: b"\xac", 7: b"\\", 8: b"n",
        9: b'"}}',
    })
    # (token the model prefers, allowed token it must fall back to)
    script = ((0, 0), (1, 1), (2, 2), (3, 3), (4, 2), (4, 4), (5, 5),
              (9, 6), (7, 7), (4, 8), (9, 9))
    scores = []
    for preferred, fallback in script:
        row = [0.0] * len(vocabulary.tokens)
        row[preferred], row[fallback] = 9.0, max(row[fallback], 5.0)
        scores.append(row)
    result = generate(scripted_sdk(scores), vocabulary,
                      compile_grammar(definitions), definitions, "x")
    assert result.parameters == {"x": 12.2, "y": "€\n"}


def test_load_vocabulary(tmp_path: Path) -> None:
    """Recover token bytes from vocab.json and index them in the trie."""
    path = tmp_path / "vocab.json"
    entries = {"a": 0, "Ġa": 1, "Ã©": 2, "Ċ": 3}
    path.write_text(json.dumps(entries), encoding="utf-8")
    sdk = SimpleNamespace(get_path_to_vocab_file=lambda: str(path))
    vocabulary = load_vocabulary(sdk)
    assert vocabulary.tokens == {0: b"a", 1: b" a", 2: "é".encode(), 3: b"\n"}
    assert vocabulary.endings == {1: [0], 3: [1], 5: [2], 6: [3]}
    assert sorted(byte_alphabet().values()) == list(range(256))


def test_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reuse cached allowed tokens without trie walks or changed results."""
    grammar = compile_grammar(RESET)
    cache: Cache = {}
    sdk = scripted_sdk(RESET_SCORES)
    first = generate(sdk, RESET_VOCABULARY, grammar, RESET, "x", cache=cache)
    assert all(list(allowed) == allowed_tokens(RESET_VOCABULARY, grammar, s)
               for s, allowed in cache.items())
    monkeypatch.setattr(decoder, "allowed_tokens",
                        lambda *args: pytest.fail("cache miss"))
    second = generate(sdk, RESET_VOCABULARY, grammar, RESET, "x", cache=cache)
    assert first == second


def test_trace(capsys: pytest.CaptureFixture[str]) -> None:
    """Report decoding steps, masked choices, and the final trace summary."""
    grammar = compile_grammar(RESET)
    generate(scripted_sdk(RESET_SCORES), RESET_VOCABULARY, grammar, RESET,
             "x", trace=True)
    lines = capsys.readouterr().err.splitlines()
    assert lines[0].startswith("step   0  STRUCT  allowed=     1")
    assert all("<- masked" in line for line in lines[:-1])
    assert lines[-1].startswith("done: 4 tokens, the mask overrode")


def test_prompt() -> None:
    """Start the assistant response with the shared empty think block."""
    assert make_prompt(RESET, "x").endswith(
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def test_recovery(tmp_path: Path, capsys: pytest.CaptureFixture[str],
                  monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep successful calls after errors or token limits; report failure."""
    vocab = tmp_path / "vocab.json"
    vocab.write_text(json.dumps({'{"name":"fn","parameters":{}}': 0, "Ġ": 1}))
    loaded: list[str] = []

    def fake_model(model_name: str) -> Any:
        """Finish at once, loop forever or crash, depending on the prompt."""
        seen = {"text": ""}

        def logits(ids: list[int]) -> list[float]:
            """Simulate an error, endless whitespace, or completion."""
            if "crash" in seen["text"]:
                raise RuntimeError("boom")
            return [0.0, 1.0] if "forever" in seen["text"] else [1.0, 0.0]

        def encode(text: str) -> Any:
            """Remember the prompt and return a minimal batch of token IDs."""
            seen["text"] = text
            return SimpleNamespace(tolist=lambda: [[7]])

        loaded.append(model_name)
        return SimpleNamespace(
            encode=encode, get_logits_from_input_ids=logits,
            get_path_to_vocab_file=lambda: str(vocab),
        )

    monkeypatch.setattr(decoder, "Small_LLM_Model", fake_model)
    functions, prompts, output = (tmp_path / name for name in
                                  ("f.json", "p.json", "out.json"))
    functions.write_text(json.dumps([function().model_dump()]))
    prompts.write_text(json.dumps([{"prompt": p} for p in
                                   ("fine", "crash", "forever", "fine too")]))
    assert main(["--functions_definition", str(functions), "--input",
                 str(prompts), "--output", str(output), "--model", "x"]) == 1
    err = capsys.readouterr().err
    assert "[2/4] error: boom" in err and "[3/4] error: no complete" in err
    assert err.rstrip().endswith(f"4 result(s) to {output}; 2 failed")
    assert [r["prompt"] for r in json.loads(output.read_text())] == [
        "fine", "fine too"]
    assert loaded == ["x"]


def test_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Reject bad inputs without output; accept an empty request list."""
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
