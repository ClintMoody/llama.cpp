# Serving DiffusionGemma with llama-server (fork)

This fork adds a diffusion generation mode to `llama-server` for canvas block-diffusion models
(Google DiffusionGemma 26B-A4B). It serves the standard OpenAI-compatible endpoints
(`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/props`, ...) with streaming, tool
calling, and usage reporting, so agent clients (Hermes Agent, OpenClaw, OpenAI SDKs) work
out of the box.

Base: ggml-org/llama.cpp master + PR #24423 (DiffusionGemma arch + entropy-bound engine,
pinned at c84e85a) + the server integration in this branch. This is a private fork; it is not
intended as an upstream PR (see AGENTS.md upstream policy on AI-assisted contributions).

## Quick start (Apple Silicon)

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j --target llama-server

hf download unsloth/diffusiongemma-26B-A4B-it-GGUF diffusiongemma-26B-A4B-it-Q4_K_M.gguf --local-dir models

./build/bin/llama-server -m models/diffusiongemma-26B-A4B-it-Q4_K_M.gguf \
    -ngl 99 --jinja -c 32768 -b 32768 -ub 32768 --port 8086
```

`--jinja` is required for tool calling (the GGUF ships the Gemma 4 chat template; the PEG_GEMMA4
parser on master handles `<|tool_call>call:NAME{...}` and the `<|channel>thought` reasoning channel).

Note for macOS: if CMake selects an x86_64 `gmake` from an old Intel Homebrew (`/usr/local/bin/gmake`),
ggml's `-mcpu=native` probe breaks under Rosetta. Configure with `-DCMAKE_MAKE_PROGRAM=/usr/bin/make`.

## How it works

- Diffusion-arch GGUFs are detected from metadata before context creation. The server then runs in
  diffusion mode: `n_parallel` is forced to 1, and context shift, prompt caching, cache reuse,
  checkpoints, slot save/restore, speculative decoding, multimodal, and lora are disabled/rejected.
- Generation is block-autoregressive: one 256-token canvas is denoised per `update_slots()` pass
  (entropy-bound sampler, defaults from GGUF metadata), then its finalized tokens are emitted through
  the standard `process_token()` path. Streaming therefore arrives in ~256-token bursts of ordinary
  append-only SSE deltas; uncommitted canvas tokens are never emitted (they can be renoised).
- The whole `[prompt | canvas]` must fit in one ubatch: run with `-ub == -b == -c`.
- Stop conditions: EOG token (finish_reason `stop`, or `tool_calls` when calls were parsed),
  `max_tokens` budget (`length`), block budget exhausted (`length`), repetition-loop trim (`stop`).
- Sampling: the entropy-bound denoiser is the sampler. `temperature`, `top_p`, `top_k`, grammar,
  `json_schema`, and `tool_choice: "required"` are accepted but NOT enforced.
- Cancellation granularity is one block (up to `eb_max_steps` denoising steps, ~30 s worst case).

## Request parameters

`max_tokens` / `max_completion_tokens` set the budget; the block count is derived from it
(`ceil(n/256)`). Without a budget the server runs `--diffusion-blocks` blocks (default 1).

Per-request overrides (extra JSON fields, llama.cpp-style):

```
diffusion.blocks, diffusion.eb_max_steps, diffusion.eb_t_min, diffusion.eb_t_max,
diffusion.eb_entropy_bound, diffusion.eb_stability, diffusion.eb_confidence
```

Server flags: the matching `--diffusion-*` flags are available on `llama-server` (defaults come from
GGUF metadata: 48 steps, t 0.8->0.4, entropy bound 0.1, stability 1, confidence 0.005).

## Memory and context limits (M2 Max 64 GB, Q4_K_M)

| Config | Wired memory | Status |
|---|---|---|
| `-c 8192`  | ~26 GB | comfortable |
| `-c 32768` | ~34 GB idle, ~47 GB peak with a 30K-token prompt | recommended max |
| `-c 65536` | OOMs during prefill of real prompts | not viable on 64 GB |

The dominant per-request cost is the F32 prompt-KV store plus flash-attention compute, both scaling
with prompt length. Every block re-prefills the full prefix, and every request re-prefills the whole
history (no cross-request cache). Measured on M2 Max: ~580 ms per denoising step; one ~256-token
block converges in ~10-30 steps (~30 tok/s effective end-to-end).

## Known model quirks handled by this fork

- After a tool response the model often answers inside an unclosed `<|channel>thought` block; the
  final parse surfaces that text as `content` so clients receive an answer.
- Without grammar enforcement the model occasionally emits malformed channel markers; final-parse
  failures degrade to raw text content instead of an HTTP 500.
- The model is a heavy thinker: reasoning regularly consumes several hundred tokens before content.
  Give agents a generous `max_tokens` (>= 2048; thinking counts against the budget).

## Client configuration

### Hermes Agent (primary)

Create an isolated profile (`hermes profile create dgemma --no-skills`) and write
`~/.hermes/profiles/dgemma/config.yaml`:

```yaml
model:
  context_length: 65536   # Hermes hard-requires >= 64K; server serves -c 32768 (see note)
  max_tokens: 4096        # output cap; Hermes's 65536 default would schedule ~256 blocks/turn
  default: diffusiongemma-26B-A4B-it-Q4_K_M.gguf
  provider: custom
  base_url: http://localhost:8086/v1
  api_key: sk-local
providers:
  custom:
    api: http://localhost:8086/v1
    name: llama.cpp DiffusionGemma
    api_key: sk-local
    models:
      diffusiongemma-26B-A4B-it-Q4_K_M.gguf:
        context_length: 65536
    default_model: diffusiongemma-26B-A4B-it-Q4_K_M.gguf
```

`base_url`/`api_key` must be set at the *model* level (that is the explicit-credentials path this
Hermes version uses for custom endpoints). Run one-shots with the profile wrapper:
`dgemma --cli --yolo -z "..."`. Note on the context declaration: Hermes refuses models under 64K, so
65536 is declared while the server runs `-c 32768`; sessions whose prompts exceed ~30K tokens get a
clean context-size error from the server rather than silent truncation.

### OpenClaw (verified secondary)

`~/.openclaw/openclaw.json` or an isolated `--profile`: custom provider,
`api: "openai-completions"`, `contextWindow: 32768`, `maxTokens: 4096`, `timeoutSeconds: 600`, and
`agents.defaults.experimental.localModelLean: true` (its full coding tool catalog is a ~15K-token
system prompt, which crowds a 32K window).
