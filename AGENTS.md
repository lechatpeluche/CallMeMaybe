# Repository Guidelines

42 project "call me maybe": a CLI that turns natural-language prompts into
JSON function calls with Qwen3-0.6B and a byte-level constrained decoder.
`subject.callmemaybe.pdf` (transcribed in `subject.callmemaybe.md`) is the
assignment; `README.md` documents the implementation.

## Layout

- `src/__main__.py` CLI, input validation, output file.
- `src/models.py` Pydantic models for the input files and results.
- `src/grammar.py` byte-level JSON grammar compiled from the function definitions.
- `src/decoder.py` token bytes from `vocab.json`, logit masking, greedy
  generation, per-state cache of allowed tokens, `--trace` output,
  per-prompt error recovery.
- `tests/test_project.py` pytest edge cases that run without the model.
- `llm_sdk/`, `data/input/`: supplied by the subject; do not modify.
- `test.py`, `test2.py`, `logits.txt` in the root are the author's scratch
  experiments; leave them alone.

## Commands

`make install`, `make run [ARGS=...]`, `make debug`, `make lint`, `make test`,
`make clean`. `make run` needs the cached Qwen weights (first run downloads
them). CLI flags: `--functions_definition`, `--input`, `--output`,
`--model <HF id of a Qwen chat model>`, `--trace`. `make lint` runs the
exact flake8 and mypy commands from the subject.

## Constraints from the subject

- Python 3.10+, flake8 clean, mypy clean with the subject's flags, type hints
  and PEP 257 docstrings everywhere.
- Every own class is a Pydantic model. Only numpy, json and the public
  `llm_sdk` API may be used for inference; never import torch or
  transformers in `src/`, never touch private SDK attributes.
- The model picks the function and the argument values; the grammar only
  masks logits. No heuristics, no hardcoded answers, no function execution.
- Errors must produce a message and a non-zero exit code, never a traceback.
- Keep the code small and explainable; the project is defended orally.
