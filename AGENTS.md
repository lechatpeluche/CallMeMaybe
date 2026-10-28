# Repository Guidelines

## Project Structure & Module Organization

The mandatory implementation is complete and independently reviewed. Real
MPS evaluation reached 10/11 supplied calls and 37/40 frozen validation calls,
with 100% schema validity; a CPU end-to-end probe passed. See README for the
measurement conditions and known semantic failures. This file
was created by the standard Codex `/init` and refined against the approved plan.

- `subject.callmemaybe.pdf` is the assignment authority; `subject.callmemaybe.md` and `subject.callmemaybe-assets/` provide its transcription and figures.
- `PROJECT_PLAN.md` records the approved mandatory scope, architecture, and acceptance criteria. Read it before implementing.
- `llm_sdk/` contains the supplied inference SDK. Preserve it, the source archives, and supplied inputs unchanged.
- `data/input/` contains function definitions and 11 sample prompts.
- There is no evaluation checklist; the user explicitly skipped it. The subject
  is authoritative, its verified transcription is the working reference, and
  `PROJECT_PLAN.md` is the approved implementation specification.
- `src/` contains the CLI, validation, SDK adapter, constrained decoder, and
  writer. `tests/` contains local development tests and fixed evaluation inputs;
  `data/output/` contains generated results. Both latter paths are ignored for
  submission. `README.md` provides English usage, algorithm and actual metrics.

## Build, Test, and Development Commands

The root `pyproject.toml` and `Makefile` define these interfaces:

- `uv sync` / `make install`: install runtime and development dependencies.
- `uv run python -m src` / `make run`: process the default inputs. Override paths with `--functions_definition`, `--input`, and `--output`.
- `make debug`: run through Python's `pdb` debugger.
- `make clean`: remove temporary files and caches.
- `make lint`: run flake8 and mypy with the assignment's required flags:

```sh
uv run flake8 .
uv run mypy . --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs
```

## Coding Style & Naming Conventions

Use Python 3.10+, four-space indentation, `snake_case` modules/functions, and `PascalCase` classes. Add type hints and PEP 257 docstrings. Every custom class must inherit Pydantic `BaseModel`. Prefer functions, context managers, and explicit error handling. Keep vendor code excluded from application linting.

## Testing Guidelines

Use standard-library `unittest`, with local files named `tests/test_*.py`; run `uv run python -m unittest discover -s tests`. Cover strict scalar types, Unicode, token boundaries, malformed inputs, SDK failures, and atomic output preservation.

Acceptance requires 100% schema-valid output, at least 10/11 correct supplied calls and 36/40 fixed holdout calls, and a supplied run under 300 seconds with cached weights. Report actual measurements. Exclude local tests, outputs, environments, and caches from submission.

## Architecture Constraints

Use Qwen3-0.6B through public SDK APIs only. Implement logits masking directly;
do not import torch/transformers or add decoding libraries. The model selects
functions and values; functions are never executed. Preserve input prompts and
write atomically to `data/output/function_calling_results.json` by default.

Data flow: strict Pydantic inputs → SDK adapter → byte-token trie and incremental
JSON grammar → masked logits/argmax → independent output validation → atomic
write. Use one model instance for the batch. Do not access private SDK attributes,
including its cache. Runtime dependencies are NumPy, Pydantic 2, and the supplied
local SDK installed by uv; SDK internal dependencies remain the SDK's responsibility.

Support scalar parameters only; all declared parameters are required. `returns`
is descriptive and may contain array/object types. Preserve large integers, reject
bool-as-number and non-finite floats. Validate inputs before loading the model.
Keep prior output untouched on any failure. Follow the application limits and
targeted initialization fallback in the plan. Subject V.6 omits `data/` in one
output path; use V.4's default and document the discrepancy.

The grammar accepts legal JSON whitespace outside strings and literals. Do not
force compact-only JSON: this previously masked a preferred space-and-quote
token and biased selection toward an unrelated function prefix. Preserve its
regression test. Do not alter frozen fixtures to improve reported accuracy.

## Implementation and Handoff

Follow the sequential stages in `PROJECT_PLAN.md`: environment, real SDK smoke
before the full decoder, I/O, decoder, real-model measurements, documentation and
review. The primary agent owns integration and final verification; implementation
was delegated to a native agent in this chat. Preserve unrelated edits.

README must be English and start with the italicized sentence:
`This project has been created as part of the 42 curriculum by cseabass.`
Include all subject VI sections and real measurements. No bonuses or function
execution. No unrequested commits or publication. SDK compatibility and full
context recomputation speed must be measured; unknown moulinette and unspecified
standard hardware must not be claimed as tested.

Update this file when architecture, commands, tools, or important paths change.
Do not claim completion without fresh validation of the plan's acceptance criteria.
