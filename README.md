# Prompt Optimizer using DSPy GEPA

This project uses DSPy's GEPA (Generative Prompt Augmentation) algorithm to optimize the command generation prompt in `prompt.txt`.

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

2. Set your API key:

**For OpenAI (GPT-5):**
```bash
export OPENAI_API_KEY='your-api-key-here'

# Optional: Set custom base URL (for custom endpoints)
export OPENAI_BASE_URL='https://api.openai.com/v1'  # or your custom endpoint

# Optional: Set model name (default: openai/gpt-5)
export OPENAI_MODEL='openai/gpt-5'

# Optional: Set reflection model (default: openai/gpt-5)
export OPENAI_REFLECTION_MODEL='openai/gpt-5'
```

**For Anthropic (Claude):**
```bash
export ANTHROPIC_API_KEY='your-api-key-here'

# Optional: Set model name (default: anthropic/claude-3.5-haiku)
export ANTHROPIC_MODEL='anthropic/claude-3.5-haiku'

# Optional: Set reflection model (default: anthropic/claude-3.7-sonnet)
export ANTHROPIC_REFLECTION_MODEL='anthropic/claude-3.7-sonnet'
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

### 1. Optimize the Prompt

Run the optimization script to optimize the prompt using GEPA:

```bash
uv run python optimize.py
```

This will:
- Load the original prompt from `prompt.txt`
- Load test cases from `tests.json`
- Use GEPA to optimize the prompt
- Save the optimized program to `optimized_program.json`
- Show accuracy on the development set

### 2. Outputs

- Optimized prompt is saved to `prompt-opt.txt`
- Comparison file (original vs optimized) saved to `prompt_comparison.txt`

## Test Cases

The project includes an expanded test set in `tests.json` covering:
- Basic commands (echo, ls, pwd, ps, df)
- File operations (find, grep, cat, wc, mkdir, rm, cp, mv)
- System commands (lsof for port checking)
- Quoting and pattern matching (single/double quotes, filenames with spaces/special chars)
- Environment variables and command substitution

You can add more test cases by editing `tests.json`.

## Files

- `prompt.txt`: Original prompt to be optimized
- `prompt-opt.txt`: Optimized prompt saved after running `optimize.py`
- `prompt_comparison.txt`: Original vs optimized prompt comparison
- `tests.json`: Test dataset (input/output pairs)
- `optimize.py`: Main optimization script using DSPy GEPA

## How GEPA Works

GEPA (Generative Prompt Augmentation) is a DSPy optimization algorithm that:
1. Uses the training set to generate examples
2. Selects the best examples to include in the prompt
3. Iteratively improves the prompt based on validation performance
4. Uses a reflection mechanism with a more powerful model to learn from mistakes

The optimized prompt will have better few-shot examples selected automatically from your training data.

## Extended Test Cases

The project includes 20 test cases (extended from your 5 original tests):
- Basic commands (echo, ls, pwd, ps, df)
- File operations (find, grep, cat, wc, mkdir, rm, cp, mv)
- System commands (lsof for port checking)
- Quoting and pattern matching
- Environment variables

You can add more test cases by editing `tests.json`.
