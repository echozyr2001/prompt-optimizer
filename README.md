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

# Optional base URLs (for custom endpoints)
export OPENAI_BASE_URL="https://api.openai.com/v1"      # Default: https://api.openai.com/v1
export ANTHROPIC_BASE_URL="https://api.anthropic.com"   # Default: https://api.anthropic.com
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

### Basic Usage

1) Author your prompt and tests

- `prompt.txt`: the seed prompt you want to optimize.
- `tests.json`: eval pairs shaped like `[{ "input": "...", "output": "..." }, ...]`.

2) Run optimization

```bash
uv run python optimize.py
```

- Uses GEPA when available (with feedback model), falls back to MIPRO then BootstrapFewShot.
- Splits tests 80/20 for train/dev.
- Saves the optimized prompt to `prompt-opt.txt` and a diff to `prompt_comparison.txt`.

### Advanced Configuration

#### Different Output Formats

**1. Plain Text Output (default)**
- Use `METRIC=exact` for exact string matching
- Use `METRIC=command` for command-aware matching (handles quote variations)

```bash
export METRIC=exact
# or
export METRIC=command
uv run python optimize.py
```

**2. JSON Output Format**

For prompts that return JSON, use `METRIC=json`:

```bash
export METRIC=json
export JSON_EXTRACT_KEY="skill"  # Optional: compare only this field from JSON
uv run python optimize.py
```

**Example for JSON output:**

If your `tests.json` has separate fields like:
```json
[
  {"intent": "write commit message", "skill": "commit_message"},
  {"intent": "list files", "skill": "shell_command"}
]
```

You can set:
```bash
export INPUT_KEY="intent"
export OUTPUT_KEY="response"  # Will auto-build JSON from "skill" field
export METRIC=json
export JSON_EXTRACT_KEY="skill"  # Compare only the "skill" field
uv run python optimize.py
```

Or if your `tests.json` already has JSON strings:
```json
[
  {
    "intent": "write commit message",
    "response": "{\"skill\": \"commit_message\", \"confidence\": 0.95}"
  }
]
```

Then just set:
```bash
export INPUT_KEY="intent"
export OUTPUT_KEY="response"
export METRIC=json
export JSON_EXTRACT_KEY="skill"  # Compare only the "skill" field
uv run python optimize.py
```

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
- For JSON output, set `METRIC=json` and optionally `JSON_EXTRACT_KEY` to compare only specific fields.
- If you use custom OpenAI-compatible endpoints, set `OPENAI_BASE_URL` (also propagates to LiteLLM env var for compatibility).
- The script automatically handles double-prefix model names (e.g., `anthropic/anthropic/claude-3.5-haiku`) if required by your DSPy setup.

## Examples

### Example 1: Command Generation (Default)

**prompt.txt**: Instructions for generating shell commands
**tests.json**: 
```json
[{"input": "list files", "output": "ls -l"}]
```

```bash
uv run python optimize.py
```

### Example 2: Skill Routing (JSON Output)

**Using the convenience script (recommended):**
```bash
./optimize_skill_router.sh
```

**Manual configuration:**
```bash
# Copy files
cp skill_router_prompt.txt prompt.txt
cp skill_routing_tests.json tests.json

# Run optimization
export METRIC=json
export JSON_EXTRACT_KEY="skill"
uv run python optimize.py

# Rename outputs
mv prompt-opt.txt skill_router_prompt_opt.txt
mv prompt_comparison.txt skill_router_prompt_comparison.txt
```

**Note**: Test data must use `input` and `output` fields. The `skill_routing_tests.json` file is already in the correct format with `input` and `output` fields.

For more details on skill router optimization, see `SKILL_ROUTER_OPTIMIZATION.md`.
