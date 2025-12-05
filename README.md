# Generic Prompt Optimizer (DSPy)

Optimize any text-to-text prompt (not just terminal commands) with DSPy's teleprompters (GEPA/MIPRO/Bootstrap). Bring your own prompt and eval pairs and let the script tune for accuracy.

## Setup

1. Install dependencies using `uv`:

```bash
# Install uv if you haven't already
curl -LsSf https://astral.sh/uv/install.sh | sh

# Sync dependencies (creates virtual environment and installs packages)
uv sync

# Or install in development mode
uv pip install -e .
```

2. Set API keys and models (pick your providers):

```bash
# Main model (used for inference/optimization)
export MAIN_MODEL="anthropic/claude-3.5-haiku"   # default; any dspy-supported model
export ANTHROPIC_API_KEY=...                    # or OPENAI_API_KEY if using openai/*

# Feedback/reflection model (used by GEPA; optional but recommended)
export FEEDBACK_MODEL="openai/gpt-4.1-mini"     # default; set matching API key
export OPENAI_API_KEY=...                       # or ANTHROPIC_API_KEY if using anthropic/*

# Optional OpenAI-compatible base URL (for custom endpoints)
export OPENAI_BASE_URL="https://api.openai.com/v1"
```

Or create a `.env` file:

```bash
# For OpenAI
echo "OPENAI_API_KEY=your-api-key-here" > .env
echo "OPENAI_BASE_URL=https://api.openai.com/v1" >> .env  # Optional

# Or for Anthropic
echo "ANTHROPIC_API_KEY=your-api-key-here" > .env
```

**Note:** The project supports both OpenAI and Anthropic models:
- **OpenAI**: Main model `openai/gpt-5` (configurable via `OPENAI_MODEL`)
- **Anthropic**: Main model `anthropic/claude-3.5-haiku` (configurable via `ANTHROPIC_MODEL`)
- Reflection models are used for GEPA optimization and can be configured separately

## Usage

1) Author your prompt and tests

- `prompt.txt`: the seed prompt you want to optimize.
- `tests.json`: eval pairs shaped like `[{ "input": "...", "output": "..." }, ...]`.
- Optional: change field names via `INPUT_KEY`/`OUTPUT_KEY` env vars (defaults: `input`/`output`).
- Optional: choose metric via `METRIC` env (`exact` | `command`). `command` keeps the command-aware matcher.

2) Run optimization

```bash
uv run python optimize.py
```

- Uses GEPA when available (with feedback model), falls back to MIPRO then BootstrapFewShot.
- Splits tests 80/20 for train/dev.
- Saves the optimized prompt to `prompt-opt.txt` and a diff to `prompt_comparison.txt`.

### 2. Outputs

- Optimized prompt is saved to `prompt-opt.txt`
- Comparison file (original vs optimized) saved to `prompt_comparison.txt`

## Files

- `prompt.txt`: seed prompt to optimize
- `prompt-opt.txt`: optimized prompt saved after running `optimize.py`
- `prompt_comparison.txt`: side-by-side comparison
- `tests.json`: test dataset (default keys `input`/`output`)
- `optimize.py`: optimization driver (GEPA/MIPRO/Bootstrap)

## Notes

- GEPA benefits from a stronger `FEEDBACK_MODEL`; if missing, it will still attempt and fall back gracefully.
- For command-generation tasks, set `METRIC=command` to keep the quote-aware exactness check; otherwise `exact` does strict string match.
- If you use custom OpenAI-compatible endpoints, set `OPENAI_BASE_URL` (also propagates to LiteLLM env var for compatibility).
