# Gemini (Google AI Studio)

Adapter: `harness.adapters.gemini.GeminiAdapter` (official `google-genai` Python SDK, 3.x, Gemini
API). Phase 2.

## Setup

Create an API key in Google AI Studio, then set (env or `.env`):

```bash
HARNESS_PROVIDER=gemini
HARNESS_MODEL=gemini-3.8-flash        # the default model of the adapter
GEMINI_API_KEY=...                    # or HARNESS_GEMINI_API_KEY; never logged
```

```bash
just dev-cli run "list the files here"
uv run harness-eval --agent harness
```

`GEMINI_API_KEY` is only sent to Gemini. `HARNESS_API_KEY`, if set, wins for any provider.

## Configuration (`GeminiConfig`)

| Field | Default | Notes |
|---|---|---|
| `model` | `gemini-3.8-flash` | Any Gemini model id |
| `api_key` | `GEMINI_API_KEY` env | |
| `base_url` | SDK default | For proxies or tests |
| `max_output_tokens` | 64000 | Per call; the model caps it (65,536 for Flash) |
| `idle_timeout_s` | 120 | Max silence between bytes before a call fails (retryable) |
| `timeout_s` | 600 | Connect/write/pool timeout |
| `max_retries` | 2 | SDK retries on 408/429/5xx |

## Capabilities and cost

Known models (`gemini/models.py`) declare 1M context, native and parallel tool calls, vision and
implicit prompt caching. Cost uses the list prices in that table; thinking tokens bill as output.
Unknown model ids get conservative capabilities and `cost_usd=None` (cost limits not enforced).

Launch prices for `gemini-3.8-flash` ($0.75 / $3.75 / $0.075 per MTok) double on 2027-01-01.

## How Gemini maps to canonical types

- **Thought signatures** are kept as `ReasoningPart(source="gemini")` right before the part they
  sign and replayed on that part ([ADR 0004](../adr/0004-reasoning-parts-and-cassettes.md)).
  Dropping them makes Gemini 3 models reject or degrade multi-turn tool use.
- **Call ids**: if the API sends none, the adapter makes a deterministic one (`harness_gemini_…`)
  and never sends it back to the API.
- **Tool results** are sent as `function_response` with `{"output": …}` or `{"error": …}`; the
  function name is taken from the matching call in history.
- **Usage**: `input_tokens` excludes cache reads (as for Anthropic); `output_tokens` includes
  thinking tokens.
- A prompt blocked by safety filters returns an empty message with `stop_reason=content_filter`.

## Contract cassettes

Recorded against `gemini-3.8-flash`:

```bash
set -a; . ./.env; set +a
HARNESS_RECORD=1 uv run pytest packages/adapters/tests/contract -k gemini
```
