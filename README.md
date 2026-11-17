*This project has been created as part of the 42 curriculum by cseabass.*

# Call me maybe

## Description

**Turn everyday language into structured function calls with a local,
0.6B-parameter model.** Give it the available functions and a request;
it selects the function and fills in the arguments as JSON.

![Available function definitions and a user request flow into Qwen3-0.6B; constrained decoding produces a JSON function call.](docs/assets/function-calling.svg)

**A tiny example.** Supply a function catalog (two entries shown):

```json
[
  {"name": "fn_add_numbers", "description": "Add two numbers together and return their sum.",
   "parameters": {"a": {"type": "number"}, "b": {"type": "number"}}, "returns": {"type": "number"}},
  {"name": "fn_greet", "description": "Generate a greeting message for a person by name.",
   "parameters": {"name": {"type": "string"}}, "returns": {"type": "string"}}
]
```

Then send requests such as `What is the sum of 2 and 3?` or `Greet shrek`.
The saved results have this form:

```json
[
  {"prompt": "What is the sum of 2 and 3?", "name": "fn_add_numbers", "parameters": {"a": 2, "b": 3}},
  {"prompt": "Greet shrek", "name": "fn_greet", "parameters": {"name": "shrek"}}
]
```

Built with **Qwen3-0.6B**, the supplied `llm_sdk` and **constrained decoding**:
the decoder masks tokens that do not fit the function schema at each step.
The program generates calls; it does not execute functions. The `prompt`
field is attached by the program when saving each model-generated call.

Supported argument types: `string`, `number`, `integer`, `boolean` and
`null`. All declared arguments are required; nested arguments are not
supported.

## Instructions

Requires Make and [uv](https://docs.astral.sh/uv/). Keep the supplied
`llm_sdk/` directory beside `src/`. CUDA inference requires a compatible
NVIDIA driver on the host.

Set `DEPS_BASE` in `Makefile` to an absolute writable path without quotes
(default: the project directory). Packages, caches, model weights and any
Python downloaded by uv are stored in its `.call-me-maybe/` child:

```make
DEPS_BASE ?= /absolute/writable/path
```

```sh
make install  # use a compatible Python (>=3.10) and install dependencies
make run      # download weights on first run and execute the program
make debug    # run under pdb
make clean    # remove dependencies, weights, caches and generated output
```

uv uses an existing compatible Python or downloads one if needed. The
system Python is not removed by `make clean`. The first installation and
model download require internet access. Choose storage outside generated
output/cache folders; clean before changing `DEPS_BASE`. Custom output
files elsewhere must be removed separately.

The subject's commands are also supported (Python 3.10 or later):

```sh
uv sync
uv run python -m src
```

These direct commands use default storage locations; `DEPS_BASE` applies
only to Make targets.

Default files:

- Function definitions: `data/input/functions_definition.json`.
- Requests: `data/input/function_calling_tests.json`.
- Generated results: `data/output/function_calling_results.json`.

## Algorithm explanation

1. Validate the inputs with Pydantic and build a byte-level grammar from
   the function definitions. It enforces names, argument types and JSON
   structure.
2. Load token bytes from the SDK's `vocab.json` and index them in a trie,
   a tree that groups tokens by shared byte prefixes.
3. Encode a prompt containing the functions and the user's request.
   Ask the SDK for the next-token logits.
4. Find tokens whose bytes the grammar accepts. Set all other logits to
   negative infinity and select the highest remaining logit. Add the token
   to the context and advance the grammar state.
5. Repeat until the call is complete, with a limit of 512 generated tokens.
   Decode the bytes, parse the JSON, validate the result and attach the
   original request before saving it.

The grammar only limits allowed tokens; it does not choose answers or
repair generated text.

## Design decisions

- **Byte-level processing** handles characters split across tokens.
- **A trie and per-state cache** avoid checking the entire vocabulary at
  every step. The cache is shared across requests in a run.
- **Scalar arguments in definition order** keep the grammar small.
  JSON whitespace is allowed between structural tokens.
- **Pydantic validation** checks inputs and results. Numeric overflow is
  rejected instead of writing `Infinity` to JSON.

## Performance analysis

The latest local run with Qwen3-0.6B and cached weights processed the 11
supplied requests in **23.92 seconds**, including model loading.

| Check | Result |
| --- | --- |
| Correct function | 11/11 |
| Correct argument values | 10/11 |
| Valid JSON and matching schema | 11/11 |

The argument error was a regex without word boundaries: `cat` instead of
`\bcat\b`. These results describe the supplied dataset; correct structure
does not guarantee correct meaning on new requests.

Invalid inputs produce an error and a non-zero exit status. If a request
fails during generation, successful results are saved and the exit status
is 1.

## Challenges faced

- Tokens can contain only part of a Unicode character. Tracking byte
  sequences across tokens avoids decoding each token separately.
- Restricting output to compact JSON affected function selection.
  Allowing whitespace between JSON tokens resolved this.
- Repeated vocabulary scans slowed generation. A trie and cached allowed
  tokens reduced that work.

## Testing strategy

The 12 existing tests run without loading a model. They cover grammar
rules, argument types, escaping, split UTF-8, token masking, vocabulary
loading, caching, tracing and error handling.

```sh
make test
make lint
```

Real-model checks used the supplied requests and additional function
definitions.

## Bonus features

- **Multiple models.** `--model` selects a compatible Qwen chat model.
  Run `make run ARGS="--model Qwen/Qwen2.5-0.5B-Instruct"` and inspect
  `data/output/function_calling_results.json` for the generated calls.
- **Generation trace.** `make run ARGS="--trace"` prints each step to
  stderr: grammar state, allowed-token count, the model's preferred token
  and the selected token. Look for `<- masked` when the constraint changes
  the choice, followed by a token/override summary for each completed call.
- **Error recovery.** Failed requests are reported and skipped; successful
  results are saved with exit status 1 if any request failed.
  `make test ARGS="-q -k recovery"` simulates a model error and a token-limit
  failure, then checks that later requests still succeed and are saved.
- **Caching.** A token trie and a cache of allowed tokens per grammar state
  avoid repeated vocabulary scans. The cache is shared across requests.
  `make test ARGS="-q -k cache"` checks that a second generation reuses the
  cache without another trie walk and produces the same result.
- **Test suite.** `make test` runs 12 model-free tests covering the grammar,
  decoder, CLI and bonus behavior; all should pass.

## Example usage

```sh
uv run python -m src \
  --functions_definition data/input/functions_definition.json \
  --input data/input/function_calling_tests.json \
  --output data/output/calls.json
```

For `What is the sum of 2 and 3?`, the output includes:

```json
{
  "prompt": "What is the sum of 2 and 3?",
  "name": "fn_add_numbers",
  "parameters": {"a": 2, "b": 3}
}
```

## Resources

- [JSON specification (RFC 8259)](https://www.rfc-editor.org/rfc/rfc8259)
- [Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B)
- [GPT-2 byte-level tokenizer](https://github.com/openai/gpt-2/blob/master/src/encoder.py)
- [Pydantic documentation](https://docs.pydantic.dev/latest/)

AI tools (Codex and Claude Code) assisted with constrained-decoding code
(`src/`), tests (`tests/`), documentation, build/run configuration and
debugging. The author directed the work, reviewed the implementation and
ran the checks.
