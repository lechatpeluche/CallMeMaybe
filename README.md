*This project has been created as part of the 42 curriculum by cseabass.*

# Call me maybe

## Description

A command-line tool that turns natural-language requests into JSON function
calls. Given a list of available functions and a prompt such as
`What is the sum of 2 and 3?`, it answers with the function to call and its
typed arguments, not with the result:

```json
{"name": "fn_add_numbers", "parameters": {"a": 2, "b": 3}}
```

The default model is **Qwen/Qwen3-0.6B**, driven through the supplied
`llm_sdk` package; compatible Qwen chat models can be selected with `--model`.
Such a small model cannot be trusted to produce valid JSON on its own, so the
tool uses **constrained decoding**: at every step it computes which tokens keep
the output a valid call of one of the listed functions and sets the logits of
all other tokens to minus infinity before picking the best one. The output
contains only successfully validated calls and matches the function schema;
the model only decides *which* function and *which* values. Failed requests
are reported and skipped with a non-zero exit status.

Supported argument types are the JSON scalars `string`, `number`, `integer`,
`boolean` and `null`. Every declared parameter is required and is generated
in definition order. Functions are never executed.

## Instructions

Requirements: Python 3.10 or newer and [uv](https://docs.astral.sh/uv/).

```sh
uv sync                     # or: make install
uv run python -m src        # or: make run
```

The first run downloads the model weights (about 1.5 GB for Qwen3-0.6B) into
the Hugging Face cache; later runs work offline. The SDK picks MPS, CUDA or
CPU itself.

```sh
uv run python -m src \
  --functions_definition data/input/functions_definition.json \
  --input data/input/function_calling_tests.json \
  --output data/output/function_calling_results.json \
  --model Qwen/Qwen3-0.6B
```

All options are optional and default to the values shown above. Two more
flags exist: `--model <id>` selects another Qwen chat model from the Hugging
Face Hub and `--trace` prints every decoding step to stderr (see *Bonus
features*). Other targets: `make debug` (runs under `pdb`), `make lint` (the
subject's flake8 and mypy commands), `make test` (pytest), `make clean`
(caches).

To demonstrate the default model without constrained decoding, run:

```sh
uv run python demo_unconstrained.py
uv run python demo_unconstrained.py --prompt "Greet Alice"
uv run python demo_unconstrained.py --no-examples
```

This standalone demo prints answers to the 11 supplied requests, or to one
custom request. It uses the same function definitions and shared prompt,
with two extra format examples unless `--no-examples` is passed. Each token
is the argmax of the original logits: there is no byte analysis, grammar,
masking, JSON validation, repair, or function execution. Generation stops
at an end token or `--max-new-tokens` (default 512). Answers may be correct;
the demo does not force a failure and is not part of pytest.

Input and output formats follow the subject. `functions_definition.json` is
an array of objects with `name`, `description`, `parameters` (a map of
parameter name to `{"type": ...}`) and `returns`. `function_calling_tests.json`
is an array of `{"prompt": ...}` objects. The output is an array of objects
with exactly `prompt`, `name` and `parameters`, in input order.

A problem with the inputs (missing or malformed file, wrong types, unknown
model) prints `Error: ...` to stderr and exits with status 1 without writing
any output. A problem with one prompt during generation is reported as
`[i/n] error: ...`, the prompt is skipped and the others are still written;
the exit status is then 1 as well. `Ctrl+C` stops generation and keeps the
results produced so far.

## Algorithm explanation

Everything lives in four small modules.

1. **Validate the inputs** (`src/__main__.py`, `src/models.py`). Pydantic
   models check both files before the model is loaded.
2. **Recover token bytes** (`src/decoder.py`). `vocab.json`, obtained through
   the SDK, maps token strings to IDs. Qwen's tokenizer is byte-level: each
   token string is a sequence of characters that stand for bytes, so the
   GPT-2 byte alphabet is inverted to get the real bytes of every token.
   The 151 643 tokens are indexed in a byte trie. Special tokens are not in
   `vocab.json`, so they can never be generated.
3. **Compile the grammar** (`src/grammar.py`). The function definitions are
   turned into a graph of fixed JSON tokens: `{`, `"name"`, `:`, one of the
   function names, `,`, `"parameters"`, `:`, `{`, then each parameter key with
   a typed value slot, then `}}`. Functions sharing a prefix share nodes, so
   after `{"name":"fn_` the only legal continuations are the listed names.
   Value slots are checked by a tiny byte automaton: strings (with escapes
   and strictly valid multi-byte UTF-8 that may be split across tokens), numbers
   (`-?(0|[1-9][0-9]*)(\.[0-9]+)?`, no fraction for `integer`), and the
   literals `true`, `false`, `null` which are compiled as ordinary tokens.
   JSON whitespace is allowed between tokens.
4. **Generate** (`src/decoder.py`). The prompt is the ChatML template with a
   system message listing the functions and an empty `<think>` block for
   every model. Then, until the grammar reports a complete object: ask the
   SDK for the logits, look up the allowed tokens for the current grammar state (a
   trie walk the first time, a cache hit afterwards), copy only their logits
   into a vector of `-inf`, take the argmax, feed its bytes to the grammar
   and append the token to the context.
5. **Finish**. The generated bytes are parsed with `json.loads`, combined with
   the original prompt and written to the output file.

## Design decisions

- **Bytes, not characters.** Tokens are byte strings and one Unicode
  character can span several tokens, so the grammar works on bytes and tracks
  how many UTF-8 continuation bytes are still expected. For lead bytes
  `E0`, `ED`, `F0` and `F4`, the state also restricts the first continuation
  byte to exclude overlong encodings, surrogates and values above U+10FFFF.
- **One trie walk per state.** Checking all 151 643 tokens one by one against
  the grammar would be slow in Python. The trie checks every shared prefix
  once and prunes a whole subtree at the first rejected byte. The result
  depends only on the grammar state, so it is cached for the whole run.
- **Whitespace is legal.** Forbidding spaces between JSON tokens made the
  model pick a token that happened to start with the wrong function name,
  because its preferred token `␣"` was masked. Allowing JSON whitespace fixed
  function selection without touching the prompt.
- **A JSON subset is enough.** Exponent notation and `\uXXXX` escapes are
  not generated; Unicode is emitted as valid UTF-8. Decimal values must fit
  a finite Python float: overflow is rejected by the result model and that
  prompt fails gracefully. The JSON writer also forbids NaN and Infinity.
- **No repair step and no retries.** The output is never edited after
  generation, and decoding is deterministic (argmax), so a failed prompt is
  reported and skipped rather than retried.
- **Pydantic everywhere.** `Grammar`, `Vocabulary` and the input/output
  records are the only classes, and all of them are Pydantic models.

## Performance analysis

Earlier baseline measurements on an Apple M5 Pro (48 GiB, macOS 26.6.2, MPS)
with Python 3.12.12, torch 2.10.0, transformers 5.0.0 and cached weights.
Times are for the whole `make run` process, including model loading.

| Model (`--model`) | Weights | Right function | Right arguments | Valid JSON and schema | Wall time |
| --- | --- | --- | --- | --- | --- |
| Qwen/Qwen3-0.6B (default) | 1.4 GB | 11/11 | 10/11 | 11/11 | 29 s |
| Qwen/Qwen3-1.7B | 3.8 GB | 11/11 | 9/11 | 11/11 | 26 s |
| Qwen/Qwen2.5-0.5B-Instruct | 1.0 GB | 11/11 | 8/11 | 11/11 | 13 s |

The Qwen2.5 row was measured before adopting the shared prompt, without
the empty `<think>` block.

Final verification on 2026-11-16, after the UTF-8, numeric-overflow and trace
fixes: the default model processed the supplied 11 prompts in 24.69 s,
with 11/11 correct functions, 10/11 correct argument sets and 11/11 valid
JSON records. Four additional requests with different functions passed in
8.11 s with tracing enabled. The 90.9% argument accuracy applies to the
supplied set: three separate multi-parameter edge requests produced valid
schemas, but only one had entirely correct values (the model mishandled
an empty string and a file path). Structural validity does not guarantee
semantic accuracy on unseen requests.

The argument errors are all semantic and come from the model, never from the
decoder: `cat` instead of `\bcat\b` (every model), a JavaScript-style
`/[aeiou]/i` regex (1.7B), an empty replacement string and a lowercase-only
vowel class (2.5-0.5B). Function selection and JSON validity were perfect in
every run. A bigger model is not automatically better at this task.

The SDK recomputes the full context for every token, which is the main cost:
the 11 prompts take 381 decoding steps, about 24 s of model time. Those steps
visit only 92 distinct grammar states, so the per-state cache cuts the trie
walks from 5.5 s to 0.5 s and the total run from 33 s to 29 s. Inside a
string value about 147 000 tokens are allowed, which is why those states are
the expensive ones to compute and the most worth caching.

## Challenges faced

- **Function choice was biased by formatting.** The first version only
  allowed compact JSON and scored badly on new function names (see the
  whitespace note above). The regression is covered by `test_masking`.
- **Tokens are not characters.** A naive design decodes every token to text
  before checking it, which breaks on partial UTF-8 sequences. Working on
  bytes and counting continuation bytes solved this.
- **One shared prompt.** Every model receives the same empty `<think>`
  block. It skips reasoning in Qwen3 and is ordinary text for Qwen2.5.
  Both variants completed all 11 supplied Qwen2.5 requests with the correct
  function, so the prompt has no model-specific branch.
- **Keeping the code small.** An earlier version had nine modules, a
  tempfile-based atomic writer, a CPU retry and a 40-prompt benchmark.
  These were removed. Strict UTF-8 validation uses four special lead-byte
  cases in the existing state machine.

## Testing strategy

`tests/test_project.py` holds twelve tests that run in about a second
without loading the model:

- grammar acceptance and rejection for every scalar type, escapes, invalid
  and split UTF-8, leading zeros and other malformed numbers;
- structural rules: known names only, parameter order, no missing or extra
  keys, whitespace between tokens but not inside keys;
- masking with a fake SDK whose best raw logit is always a forbidden token;
- a scripted generation where a number is ended by the next token and a
  string is assembled from UTF-8 fragments and an escape spread over tokens;
- `vocab.json` loading, including the GPT-2 byte alphabet;
- the shared prompt includes the empty `<think>` block;
- bonus checks: the cache serves a second call with the trie walk
  disabled, `--trace` reports each step and the masked ones, and a batch with
  a crashing prompt and a never-ending prompt still writes the other results
  and exits with 1;
- CLI error handling for missing files, invalid JSON, wrong types, duplicate
  names and an empty prompt list.

End-to-end checks run the real models on the supplied inputs (the table
above) and on an extra set covering the non-string types, quotes,
backslashes, negative floats and non-Latin text. `make lint` runs flake8 and
mypy with the flags required by the subject.

## Example usage

```sh
make run
make run ARGS='--input my_prompts.json --output my_calls.json'
make run ARGS='--model Qwen/Qwen3-1.7B'
make run ARGS='--trace --input one_prompt.json'
```

For `Replace all vowels in 'Programming is fun' with asterisks` the tool
writes:

```json
{
  "prompt": "Replace all vowels in 'Programming is fun' with asterisks",
  "name": "fn_substitute_string_with_regex",
  "parameters": {
    "source_string": "Programming is fun",
    "regex": "([aeiouAEIOU])",
    "replacement": "*"
  }
}
```

With `--trace`, the beginning of `What is the sum of 2 and 3?` looks like
this on stderr (grammar mode, number of allowed tokens, the token the model
would have picked, the token actually chosen):

```text
step   0  STRUCT  allowed=   439  model: '```' (32.06)  chosen: '{\n' (28.94)  <- masked
step   3  STRUCT  allowed=     4  model: 'name' (40.75)  chosen: 'name' (40.75)
step   7  STRUCT  allowed=    16  model: '_add' (36.91)  chosen: '_add' (36.91)
step  20  STRUCT  allowed=   434  model: '2' (38.50)  chosen: '2' (38.50)
step  21  INT     allowed=   446  model: ',\n' (30.16)  chosen: ',\n' (30.16)
done: 32 tokens, the mask overrode the model 1 time(s)
```

To support new functions, edit the definitions file; no code changes are
needed for any scalar schema.

## Bonus features

Implemented and demonstrable (subject chapter VII):

- **Performance optimization: caching.** Allowed tokens are cached per
  grammar state and shared across the prompts of one run (numbers above).
  Batching several prompts into one forward pass is not possible through
  the public SDK API, which scores one sequence at a time, so it was not
  attempted.
- **Advanced error recovery.** Failures are isolated per prompt: the error
  is printed, the prompt is skipped, all other results are written and the
  exit status tells that something was lost. `Ctrl+C` keeps partial results.
- **Support for multiple models.** `--model` selects a compatible Qwen chat
  model; the three in the table above were verified. Each model's vocabulary
  is loaded through the SDK. The grammar, decoder and shared ChatML prompt
  need no model-specific branch.
- **Visualization of the generation process.** `--trace` prints one line per
  decoding step and a summary of how often the mask overrode the model.
- **Comprehensive test suite.** Twelve model-free tests covering the core
  decoder and the implemented bonus paths, see
  *Testing strategy*.

Not implemented: the tokenizer bonuses (`encode` of the SDK is still used to
tokenize the prompt; decoding already goes through our own `vocab.json`
table) and nested function arguments.

## Resources

- [RFC 8259: The JSON Data Interchange Format](https://www.rfc-editor.org/rfc/rfc8259)
- [Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B) and its
  [chat template](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/tokenizer_config.json);
  [Qwen2.5-0.5B-Instruct model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
- [GPT-2 byte-level BPE tokenizer](https://github.com/openai/gpt-2/blob/master/src/encoder.py),
  the origin of the byte-to-character alphabet used by Qwen's `vocab.json`
- [Pydantic documentation](https://docs.pydantic.dev/latest/)
- [uv: path dependencies](https://docs.astral.sh/uv/concepts/projects/dependencies/#path)
- Willard & Louf, *Efficient Guided Generation for Large Language Models*
  (2023), the paper behind grammar-constrained decoding libraries

### How AI was used

AI coding agents (Codex and Claude Code) wrote the first implementation,
the tests and the documentation, later simplified the code base and added
the bonus features. The author directed the work, reviewed every module, ran
the measurements above and is responsible for the final result.
