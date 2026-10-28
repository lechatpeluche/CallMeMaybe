"""Diagnose token selection without altering benchmark fixtures."""

import json
from pathlib import Path

import numpy as np

from src.decoder import make_prompt, select_token
from src.files import read_json
from src.grammar import compile_grammar, consume, initial_state
from src.models import FunctionDefinition
from src.sdk import load_model
from src.vocabulary import allowed_tokens, load_vocabulary


def main() -> None:
    """Print ranked tokens while selecting different function names."""
    raw = read_json(Path("tests/holdout/novel_functions.json"))
    definitions = [FunctionDefinition.model_validate(item) for item in raw]
    renamed = [definition.model_copy(update={"name": f"action_{index}"})
               for index, definition in enumerate(definitions)]
    model = load_model()
    vocabulary = load_vocabulary(model)
    probes = (
        (definitions, "Reset the workspace."),
        (list(reversed(definitions)), "Store contact Nora in Lyon."),
        (renamed, "Reset the workspace."),
        (list(reversed(renamed)), "Store contact Nora in Lyon."),
    )
    for arranged, request in probes:
        grammar = compile_grammar(arranged)
        print("REQUEST", request, flush=True)
        print("NAMES", [item.name for item in arranged], flush=True)
        ids = model.encode(make_prompt(arranged, request))
        state = initial_state()
        output = b""
        for _ in range(20):
            logits = model.logits(ids)
            allowed = allowed_tokens(vocabulary, grammar, state)
            ranked = sorted(
                allowed, key=lambda item: logits[item], reverse=True
            )
            token = select_token(logits, allowed)
            data = vocabulary.tokens[token]
            next_state = consume(grammar, state, data)
            assert next_state is not None
            state = next_state
            output += data
            ids.append(token)
            print(json.dumps({
                "output": output.decode("utf-8", errors="replace"),
                "top_allowed": [
                    [item, repr(vocabulary.tokens[item]), float(logits[item])]
                    for item in ranked[:8]
                ],
                "top_raw": [
                    [int(item), repr(vocabulary.tokens.get(int(item))),
                     float(logits[item])]
                    for item in np.argsort(logits)[-5:][::-1]
                ],
            }, ensure_ascii=False), flush=True)
            if b'"parameters"' in output:
                break


if __name__ == "__main__":
    main()
