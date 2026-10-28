*This project has been created as part of the 42 curriculum by cseabass.*

# Call me maybe

## Description

This command-line application translates natural-language requests into JSON
function calls using **Qwen/Qwen3-0.6B** and a custom constrained decoder.
The model chooses the function and argument values. A byte-level grammar limits
each generated token to the supplied function definitions. Functions are **not
executed**: asking for the square root of 16 produces an argument of 16, not 4.

The implementation covers the mandatory assignment. It supports required scalar
arguments (`string`, `number`, `integer`, `boolean`, and `null`), including
functions with no arguments. Nested arguments and bonus features are excluded.

The assignment is preserved in [the original PDF](subject.callmemaybe.pdf) and
[its verified transcription](subject.callmemaybe.md). The approved design and
requirement mapping are in [PROJECT_PLAN.md](PROJECT_PLAN.md). No evaluation
checklist was provided.

## Instructions

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and use
Python 3.10 or newer. From the project root:

```sh
uv sync
uv run python -m src
```

`uv sync` creates the virtual environment and installs NumPy, Pydantic 2, the
provided local `llm-sdk` package, and development tools. The SDK installs its
own inference dependencies. Its source files remain unchanged. The root
`uv.lock` records the tested dependency resolution; the original SDK lock is
preserved separately. The first model initialization needs Internet access to
download the public weights and tokenizer into the SDK's Hugging Face cache.

The supported command is:

```sh
uv run python -m src \
  --functions_definition data/input/functions_definition.json \
  --input data/input/function_calling_tests.json \
  --output data/output/function_calling_results.json
```

All three options are optional. The paths above are the defaults and are
relative to the current working directory. The output directory is created
when needed. Subject V.6 shortens the output path to `output/`; this project
uses the explicit `data/output/function_calling_results.json` from V.4,
consistent with the default directory in IV.3.2.

| Command | Purpose |
| --- | --- |
| `make install` | Run `uv sync` |
| `make run` | Process the default files |
| `make run ARGS='--input requests.json --output calls.json'` | Override CLI paths |
| `make debug` | Start the application under `pdb`; use `c` to continue, `q` to quit |
| `make clean` | Remove application/test bytecode, development caches and temporary output files |
| `make lint` | Run the subject's flake8 and mypy commands |

`make clean` preserves the environment, downloaded model, source files and
completed results. The SDK chooses MPS, CUDA, or CPU using its public default
behavior. A recognized accelerator initialization failure triggers one public
CPU retry; unrelated errors are reported without retrying.

## Input and output contract

Function definitions are an array of objects with `name`, `description`,
`parameters`, and `returns`. For example:

```json
[
  {
    "name": "say_hello",
    "description": "Greet a person by name.",
    "parameters": {"person": {"type": "string"}},
    "returns": {"type": "string"}
  }
]
```

Each parameter is required. A parameter may also have a textual `description`.
The `returns` object is descriptive metadata: `object` and `array` return types
are allowed because the program does not compute a function result.
Input requests are an array such as `[{"prompt": "Greet Ada"}]`.

Output contains exactly `prompt`, `name`, and `parameters` for each request,
preserving the original prompt, order and duplicates. No additional prose or
error records are included in the output array.

Validation rejects malformed JSON, duplicate object keys/function names,
unsupported parameter schemas, wrong types, non-finite numbers and malformed
Unicode before loading the model. Integer literals retain Python integer
precision, including values above `2**53`; booleans are not accepted as numbers.
Decimal/exponent literals use finite Python floats. Empty requests produce
`[]` without loading the model. Nonempty requests require at least one function.

Failures produce a diagnostic on stderr and a nonzero exit code: 2 for
input/argument errors, 1 for generation or writing errors, and 130 for an
interrupted operation. Successful execution returns 0. The output path cannot
overwrite an input file. Results are serialized into a temporary file beside
the target, flushed, and atomically replaced only after the whole batch
succeeds. A failed batch preserves an existing result file.

## Algorithm explanation

1. **Validate and describe the task.** Pydantic validates input structures. A
   short Qwen chat prompt contains the actual definitions and the request, with
   Qwen's non-thinking assistant prefix. No hardcoded function selection or
   argument extraction is used.
2. **Recover token bytes.** Public SDK vocabulary/tokenizer files provide the
   mapping. Ordinary BPE token strings are converted through the inverse
   Qwen2 byte alphabet. Added non-special tokens use their literal UTF-8 bytes.
   Special tokens and IDs missing from the vocabulary are unavailable.
3. **Compile the schema.** A shared structural graph permits only an object
   with `name` and `parameters`. Name paths enumerate the available functions.
   Each selected name leads to its exact argument keys, in definition order.
   Standard JSON whitespace is allowed outside strings and scalar literals.
4. **Track scalar syntax incrementally.** The state records the graph position,
   string/escape/UTF-8 mode, or number/literal progress. It rejects unescaped
   control characters, malformed UTF-8, isolated Unicode surrogates, invalid
   numeric syntax and non-finite floating-point values. Surrogate pairs and
   UTF-8 characters may span multiple tokens.
5. **Find valid tokens.** A vocabulary byte trie shares prefix checks. Every byte
   of each candidate token must advance the grammar; one token may cross
   several JSON fields. Checking just a token's first character is insufficient.
6. **Mask and choose.** For each step, request logits through the public SDK.
   Initialize a NumPy vector to negative infinity, copy only finite logits for
   allowed tokens, and choose its argmax. Append that token and repeat.
7. **Finish and verify.** Stop when the grammar has completed the object. Parse
   the resulting bytes as JSON and independently validate the selected schema.
   This check never repairs or edits the model's arguments. Attach the original
   prompt and publish the completed batch atomically.

The decoder caps generation at 1024 new tokens and reserves that budget within
a 32768-token total context limit. These are application limits, not claims
about the model's configured maximum. Exceeding a limit or having no finite
allowed token is an explicit error; inputs and outputs are never truncated.

## Design decisions

| Module | Responsibility |
| --- | --- |
| `src/__main__.py`, `src/cli.py` | CLI options, diagnostics and exit codes |
| `src/models.py` | Strict Pydantic models and final scalar/schema checks |
| `src/files.py` | Strict JSON loading, duplicate checks and atomic output |
| `src/sdk.py` | Public SDK adapter, tensor-batch flattening and targeted CPU retry |
| `src/grammar.py` | Structural graph and incremental scalar state machine |
| `src/vocabulary.py` | Token-byte mapping and vocabulary trie |
| `src/decoder.py` | Prompt construction, logit masking and batch generation |

One model, vocabulary and grammar are reused within a batch. The SDK recomputes
the entire context at every step; there is no public persistent KV-cache API,
so the implementation does not access its private cache or other private
attributes. Application code does not import torch, transformers, Hugging Face
libraries or ready-made constrained-decoding frameworks. All custom classes
derive from Pydantic models; most algorithms are functions.

Syntax and schema constraints cannot determine the correct meaning of a
request. Ambiguous requests still produce a model-selected available function;
there is no invented refusal function. Semantic accuracy is measured separately
from JSON/schema validity.

## Performance analysis

Measured on **2026-10-24**, Apple M5 Pro, 48 GiB RAM, macOS 26.6.2, MPS,
Python 3.12.12, torch 2.10.0 and transformers 5.0.0. The root environment used
NumPy 2.5.4 and Pydantic 2.14.1. All runs below used cached model weights.

| Dataset | Fully correct calls | Schema-valid results | Wall time |
| --- | --- | --- | --- |
| Supplied 11 requests | 10/11 (90.91%) | 11/11 | 33.49 s |
| 20 new requests, reordered supplied functions | 18/20 (90%) | 20/20 | 49.84 s |
| 20 new requests, six new function definitions | 19/20 (95%) | 20/20 | 48.43 s |
| Combined fixed 40-request validation set | 37/40 (92.5%) | 40/40 | 98.27 s, two processes |

Times cover the complete `uv run python -m src` process, including model
initialization, vocabulary/grammar setup, inference and writing. The two
40-request groups load the model independently. The supplied run is below
the subject's 300-second target on this machine. Unknown moulinette cases
and the subject's unspecified “standard hardware” have not been tested.

Accuracy requires the correct function and all argument values; failures
remain in the denominator. Addition accepts swapped operands. Regex calls
are compared by behavior on the source string and distinguishing probes,
rather than requiring the same pattern text.

The supplied failure uses `cat` where whole-word matching requires
`\bcat\b`: it works on the supplied sentence but also matches inside
`catapult`. The new-set failures are two incorrect regex patterns and the
model copying `6.02e23` as `6.02`. These are semantic errors; the returned
types and JSON remain valid.

A separate public-API CPU probe produced the correct call for reversing
`stressed`, taking **12.09 s** including model loading but excluding Python
startup and initial module imports. A separate fresh network transfer of
`model.safetensors` (1,503,300,328 bytes) took **48.28 s** through HTTPS,
including redirects and excluding model initialization. Download time depends
on the connection and is excluded from the cached-weight benchmark table.

## Challenges faced

- **Formatting can bias selection.** The first decoder required compact JSON.
  On new function names, the model preferred a token containing a legal space
  before the opening quote. Blocking that token made a token already containing
  the wrong function-name prefix win. The initial new-function group scored
  3/20. Allowing legal JSON whitespace fixed this without changing the prompt
  or fixtures. A regression test reproduces the exact competing-token case;
  real probes also test reordered and neutrally renamed functions.
- **Tokens are bytes, not complete characters.** Decoding each token separately
  can lose partial Unicode sequences. The grammar instead validates UTF-8
  incrementally across token boundaries, including JSON escape sequences.
- **Numbers need strict handling.** Python booleans are integer subclasses and
  large integers lose precision when coerced to floats. Exact type checks and
  separate integer/float parsing avoid both problems.
- **Graceful failure must include file-system edge cases.** Tests cover deep
  JSON, invalid metadata Unicode, symlink loops, model failures and failed
  flush/replace operations, preserving earlier results.

## Testing strategy

Development tests use the standard library and are kept locally in `tests/`.
Subject IV.3 excludes test programs from submission; `.gitignore` therefore
excludes that directory, generated outputs, environments and caches. The
application and `make lint` work without the local tests directory.

For a development checkout with the local test files:

```sh
uv run python -m unittest discover -s tests -v
uv run python tests/benchmark.py provided
uv run python tests/benchmark.py standard
uv run python tests/benchmark.py novel
uv run python -m tests.cpu_smoke
```

The 12 functional test groups cover schema changes, all five scalar types,
empty/Unicode strings, large integers, fractions/exponents, invalid numbers,
multi-field tokens, unfinished UTF-8, forbidden/special tokens, generation and
context limits, SDK retry boundaries, invalid inputs and atomic publication.
The 40-request fixtures were frozen with SHA-256 hashes before initial
evaluation and stayed unchanged during the whitespace fix. They are a fixed
validation set, not an estimate of accuracy on every possible request.
Reports, retained baseline outputs and logs live locally under
`data/output/evaluation/` and are excluded from submission.

Independent review compared trie masking with direct byte-by-byte checks on
the real tokenizer vocabulary. Additional checks exercised 1000 mixed-scalar
serializations and 670 whitespace/grammar cases. No model output is repaired
to make a test pass.

The required lint commands are:

```sh
uv run flake8 .
uv run mypy . --warn-return-any --warn-unused-ignores \
  --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs
```

Configuration excludes the supplied SDK and environment from analysis of
third-party code. Application checks and local test checks remain enabled.

## Example usage

```sh
make run
uv run python -m src --input my_requests.json --output my_calls.json
```

For the supplied request `What is the sum of 2 and 3?`, a valid output entry is:

```json
{
  "prompt": "What is the sum of 2 and 3?",
  "name": "fn_add_numbers",
  "parameters": {"a": 2, "b": 3}
}
```

The actual output file is an array of these entries. Diagnostics and progress
go to stderr. To add a function, edit the input definition file and add matching
requests; no implementation changes are required for supported scalar schemas.

## Resources

- [RFC 8259: JSON](https://www.rfc-editor.org/rfc/rfc8259) — syntax, literals, strings and whitespace.
- [Python JSON documentation](https://docs.python.org/3/library/json.html) — parsing hooks and serialization.
- [Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B) — model and non-thinking mode.
- [Qwen tokenizer chat template](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/tokenizer_config.json) — chat delimiters and assistant prefix.
- [Official Qwen2 tokenizer implementation](https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/qwen2/tokenization_qwen2.py) — reversible byte alphabet.
- [Pydantic strict mode](https://docs.pydantic.dev/latest/concepts/strict_mode/) — avoiding implicit conversion.
- [uv path dependencies](https://docs.astral.sh/uv/concepts/projects/dependencies/#path) — installing the supplied SDK locally.

### AI usage

Codex agents assisted with the full assignment transcription and independent
verification, requirements analysis, architecture, implementation of the CLI,
validation, grammar, tokenizer-byte mapping and decoder, local test design,
bug diagnosis, code review and documentation. A separate implementation agent
worked under the primary agent's integration and verification review. The
40-request validation set and scorer were prepared independently of the
implementation. All measurements above came from executed local checks.

The submitted code remains the student's responsibility: study the state
transitions, token masking, SDK boundary, numerical checks and atomic writer,
and be prepared to explain or modify them during peer review.
