#!/usr/bin/env python3
"""
Generic prompt optimizer using DSPy teleprompters (GEPA/MIPRO/Bootstrap).

Workflow:
- Put your seed prompt in prompt.txt
- Put eval cases in tests.json as [{"input": "...", "output": "..."}]
- Set MAIN_MODEL and FEEDBACK_MODEL (or rely on defaults)
- Run: uv run python optimize.py
"""

import json
import os
import re
from typing import Dict, List, Optional

import dspy

# Try different import paths for GEPA
GEPA = None
try:
    from dspy.teleprompt import GEPA
    print("Imported GEPA from dspy.teleprompt")
except ImportError:
    try:
        from gepa import GEPA
        print("Imported GEPA from gepa package")
    except ImportError:
        try:
            from dspy.teleprompt import GEPAEvaluator as GEPA
            print("Imported GEPAEvaluator as GEPA")
        except ImportError:
            print("Warning: GEPA not found, will use fallback optimizer")
            GEPA = None

# Fixed field names: input and output (no configuration needed)
INPUT_KEY = "input"
OUTPUT_KEY = "output"
DEFAULT_MAIN_MODEL = os.getenv("MAIN_MODEL") or os.getenv("ANTHROPIC_MODEL", "anthropic/claude-3.5-haiku")
DEFAULT_FEEDBACK_MODEL = (
    os.getenv("FEEDBACK_MODEL")
    or os.getenv("OPENAI_REFLECTION_MODEL")
    or os.getenv("ANTHROPIC_REFLECTION_MODEL")
    or "openai/gpt-4o-mini"
)
# Fixed field names: input and output (no configuration needed)
INPUT_KEY = "input"
OUTPUT_KEY = "output"

DEFAULT_METRIC = os.getenv("METRIC", "exact")  # choices: exact, command, json
# For JSON metric: JSON_EXTRACT_KEY specifies which field to extract for comparison (e.g., "skill")
DEFAULT_JSON_EXTRACT_KEY = os.getenv("JSON_EXTRACT_KEY", "")

def load_prompt(path: str = "prompt.txt") -> str:
    """Load the seed prompt users want to optimize."""
    with open(path, "r", encoding="utf-8") as f:
        return f.read().strip()


def load_test_dataset(file_path: str = "tests.json") -> List[Dict]:
    """Load eval cases. Requires 'input' and 'output' fields."""
    with open(file_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    missing = [i for i, ex in enumerate(raw) if INPUT_KEY not in ex or OUTPUT_KEY not in ex]
    if missing:
        raise ValueError(f"Missing required keys '{INPUT_KEY}'/'{OUTPUT_KEY}' in rows: {missing}")
    return raw


def build_signature(prompt_text: str):
    """
    Build a DSPy signature wired to the user prompt.
    DSPy will treat the prompt as instructions for the ChainOfThought.
    Uses fixed field names: 'input' and 'output'.
    """

    class GenericSignature(dspy.Signature):
        __doc__ = prompt_text
        input: str = dspy.InputField(desc="User provided input")
        output: str = dspy.OutputField(desc="Target output")

    return GenericSignature


class GenericModule(dspy.Module):
    """Wrap ChainOfThought with fixed input/output field names."""

    def __init__(self, signature):
        super().__init__()
        self.generate = dspy.ChainOfThought(signature)

    def forward(self, input: str):
        return self.generate(input=input)

def evaluate_command(gold: str, pred: str) -> float:
    """
    Command-aware matcher (kept for backward compatibility).
    Returns 1.0 if exact/normalized match, else 0.0.
    """
    gold_normalized = gold.strip()
    pred_normalized = pred.strip()
    if gold_normalized == pred_normalized:
        return 1.0

    gold_clean = " ".join(gold_normalized.split())
    pred_clean = " ".join(pred_normalized.split())
    if gold_clean == pred_clean:
        return 1.0

    gold_parts = gold_clean.split()
    pred_parts = pred_clean.split()
    if len(gold_parts) != len(pred_parts):
        return 0.0

    for g, p in zip(gold_parts, pred_parts):
        g_unquoted = g.strip("'\"")
        p_unquoted = p.strip("'\"")
        if g_unquoted != p_unquoted:
            if "$" not in g and "$" not in p and g_unquoted == p_unquoted:
                continue
            return 0.0
    return 1.0


def extract_json_from_text(text: str) -> Optional[Dict]:
    """
    Extract JSON object from text, handling code fences and extra text.
    """
    # Remove code fences if present
    cleaned = text.strip()
    cleaned = re.sub(r'^```(?:json)?\s*', '', cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r'\s*```\s*$', '', cleaned)
    cleaned = cleaned.strip()

    # Find JSON object boundaries
    start = cleaned.find("{")
    end = cleaned.rfind("}")

    if start == -1 or end == -1 or end <= start:
        return None

    json_str = cleaned[start:end + 1]

    # Try to parse JSON
    try:
        return json.loads(json_str)
    except json.JSONDecodeError:
        return None


def evaluate_json(gold: str, pred: str, extract_key: str = "") -> float:
    """
    Evaluate JSON output format.
    If extract_key is specified, compares only that field from the JSON.
    Otherwise, does exact JSON comparison.
    """
    # Parse gold JSON
    gold_parsed = json.loads(gold) if isinstance(gold, str) else gold
    
    # Parse predicted JSON (may be embedded in text)
    if isinstance(pred, str):
        pred_parsed = extract_json_from_text(pred)
        if pred_parsed is None:
            # Try parsing as direct JSON
            try:
                pred_parsed = json.loads(pred)
            except json.JSONDecodeError:
                return 0.0
    else:
        pred_parsed = pred
    
    # If extract_key is specified, compare only that field
    if extract_key:
        gold_value = gold_parsed.get(extract_key, "")
        pred_value = pred_parsed.get(extract_key, "")
        # Convert to string for comparison (handles both string and other types)
        return float(str(gold_value).strip().lower() == str(pred_value).strip().lower())
    
    # Otherwise, do exact JSON comparison (normalized)
    return float(json.dumps(gold_parsed, sort_keys=True) == json.dumps(pred_parsed, sort_keys=True))


def evaluate_exact(gold: str, pred: str) -> float:
    return float(gold.strip() == pred.strip())


def make_metric(metric_type: str = DEFAULT_METRIC, json_extract_key: str = DEFAULT_JSON_EXTRACT_KEY):
    """Build GEPA-compatible metric callable. Uses fixed 'output' field name."""

    def metric(gold, pred, trace=None, pred_name=None, pred_trace=None):
        gold_text = getattr(gold, OUTPUT_KEY)
        pred_text = getattr(pred, OUTPUT_KEY)
        if metric_type == "command":
            return evaluate_command(gold_text, pred_text)
        elif metric_type == "json":
            return evaluate_json(gold_text, pred_text, json_extract_key)
        return evaluate_exact(gold_text, pred_text)

    return metric


def resolve_api_key(model: str) -> Optional[str]:
    """Pick the right key based on provider prefix."""
    if model.startswith("anthropic/"):
        return os.getenv("ANTHROPIC_API_KEY")
    if model.startswith("openai/"):
        return os.getenv("OPENAI_API_KEY")
    # Fallback
    return os.getenv("OPENAI_API_KEY") or os.getenv("ANTHROPIC_API_KEY")


def configure_api_base_urls():
    """Configure base URLs for OpenAI and Anthropic APIs."""
    # OpenAI base URL (default: https://api.openai.com/v1)
    openai_base_url = os.getenv("OPENAI_BASE_URL") or os.getenv("BASE_URL")
    if openai_base_url:
        # Ensure OpenAI base URL has /v1 suffix if not present
        if not openai_base_url.endswith("/v1") and not openai_base_url.endswith("/v1/"):
            if openai_base_url.endswith("/"):
                openai_base_url = openai_base_url.rstrip("/") + "/v1"
            else:
                openai_base_url = openai_base_url + "/v1"
        os.environ["OPENAI_API_BASE"] = openai_base_url
        os.environ["LITELLM_API_BASE"] = openai_base_url
        print(f"Using custom OpenAI base URL: {openai_base_url}")
    
    # Anthropic base URL (default: https://api.anthropic.com)
    # Note: Anthropic API doesn't use /v1 suffix
    anthropic_base_url = os.getenv("ANTHROPIC_BASE_URL")
    if anthropic_base_url:
        # Remove /v1 suffix if present (Anthropic doesn't use it)
        if anthropic_base_url.endswith("/v1") or anthropic_base_url.endswith("/v1/"):
            anthropic_base_url = anthropic_base_url.rstrip("/v1").rstrip("/")
        os.environ["ANTHROPIC_API_BASE"] = anthropic_base_url
        # Also set for LiteLLM if it's the same as OpenAI base URL
        if not openai_base_url:
            os.environ["LITELLM_API_BASE"] = anthropic_base_url
        print(f"Using custom Anthropic base URL: {anthropic_base_url}")

def main():
    configure_api_base_urls()

    # Main LM - re-read from environment to get user's override
    # Note: Some DSPy setups require double prefix (e.g., 'anthropic/anthropic/claude-3.5-haiku')
    # because DSPy automatically strips one prefix, so we preserve the user's exact format
    main_model = os.getenv("MAIN_MODEL") or os.getenv("ANTHROPIC_MODEL") or DEFAULT_MAIN_MODEL
    main_key = resolve_api_key(main_model)
    if not main_key:
        print(f"Error: API key missing for main model '{main_model}'")
        print("Please set ANTHROPIC_API_KEY or OPENAI_API_KEY environment variable")
        return
    print(f"Using main model: {main_model}")
    dspy.configure(lm=dspy.LM(main_model, api_key=main_key))

    # Feedback / reflection LM (required for GEPA)
    # Note: Some DSPy setups require double prefix format - preserve user's exact format
    feedback_model = (
        os.getenv("FEEDBACK_MODEL")
        or os.getenv("OPENAI_REFLECTION_MODEL")
        or os.getenv("ANTHROPIC_REFLECTION_MODEL")
        or DEFAULT_FEEDBACK_MODEL
    )
    print(f"\nFeedback model from env: {os.getenv('FEEDBACK_MODEL')}")
    print(f"Feedback model resolved: {feedback_model}")
    feedback_key = resolve_api_key(feedback_model)
    print(f"Feedback API key found: {bool(feedback_key)}")
    
    if not feedback_key:
        print(f"\n❌ ERROR: Feedback model '{feedback_model}' missing API key!")
        if feedback_model.startswith("openai/"):
            print("   Please set OPENAI_API_KEY environment variable")
            print(f"   Example: export OPENAI_API_KEY='your-key-here'")
        elif feedback_model.startswith("anthropic/"):
            print("   Please set ANTHROPIC_API_KEY environment variable")
            print(f"   Example: export ANTHROPIC_API_KEY='your-key-here'")
        else:
            print("   Please set OPENAI_API_KEY or ANTHROPIC_API_KEY environment variable")
        print("\n   GEPA requires a reflection model to work properly.")
        print("   Please set the appropriate API key and try again.")
        return
    
    print(f"✓ Using feedback model: {feedback_model}")
    reflection_lm = dspy.LM(feedback_model, api_key=feedback_key)

    # Load data
    print("Loading test dataset...")
    test_data = load_test_dataset()
    print(f"Loaded {len(test_data)} test cases")

    # Get metric configuration
    metric_type = os.getenv("METRIC", DEFAULT_METRIC)
    json_extract_key = os.getenv("JSON_EXTRACT_KEY", DEFAULT_JSON_EXTRACT_KEY)

    # Build DSPy program
    prompt_text = load_prompt()
    signature = build_signature(prompt_text)
    program = GenericModule(signature)

    # Convert to examples
    examples = []
    for item in test_data:
        input_value = item[INPUT_KEY]
        output_value = item[OUTPUT_KEY]
        
        example = dspy.Example(**{INPUT_KEY: input_value, OUTPUT_KEY: output_value}).with_inputs(INPUT_KEY)
        examples.append(example)

    train_size = int(len(examples) * 0.8) or len(examples)
    trainset = examples[:train_size]
    devset = examples[train_size:] or examples

    print(f"Training set: {len(trainset)} examples")
    print(f"Development set: {len(devset)} examples")

    # Display metric configuration
    if metric_type == "json" and json_extract_key:
        print(f"Using JSON metric, extracting field: '{json_extract_key}'")
    elif metric_type == "json":
        print("Using JSON metric (full JSON comparison)")
    elif metric_type == "command":
        print("Using command-aware metric")
    else:
        print("Using exact string matching metric")
    
    metric = make_metric(metric_type, json_extract_key)
    eval_metric = metric

    print("\n" + "=" * 60)
    print("Starting optimization...")
    print("=" * 60)
    optimized_program = None

    # Try GEPA first (only if we have a reflection_lm)
    if GEPA is not None and reflection_lm is not None:
        try:
            gepa = GEPA(metric=metric, reflection_lm=reflection_lm, auto="light")
            try:
                optimized_program = gepa.compile(student=program, trainset=trainset, valset=devset)
            except TypeError:
                optimized_program = gepa.compile(student=program, trainset=trainset)
            print("\n✓ Successfully used GEPA optimizer")
        except (TypeError, AttributeError, AssertionError) as e:
            print(f"\nGEPA failed: {e}")
            print("Falling back to other optimizers...")
    elif GEPA is not None:
        print("\nGEPA requires a reflection model. Skipping GEPA and using other optimizers...")

    # Fallback to MIPRO or BootstrapFewShot
    if optimized_program is None:
        try:
            from dspy.teleprompt import MIPRO
            optimizer = MIPRO(metric=metric, num_threads=1)
            optimized_program = optimizer.compile(student=program, trainset=trainset, valset=devset)
            print("\n✓ Using MIPRO optimizer")
        except Exception as e:
            print(f"\nMIPRO failed: {e}")
            from dspy.teleprompt import BootstrapFewShot
            optimizer = BootstrapFewShot(metric=metric)
            optimized_program = optimizer.compile(student=program, trainset=trainset)
            print("\n✓ Using BootstrapFewShot optimizer")

    print("\n" + "=" * 60)
    print("Testing optimized program on development set...")
    print("=" * 60)

    correct = 0
    total = len(devset)

    for example in devset:
        user_input = getattr(example, INPUT_KEY)
        result = optimized_program(input=user_input)
        predicted = getattr(result, OUTPUT_KEY)
        expected = getattr(example, OUTPUT_KEY)

        match = eval_metric(example, result) > 0
        if match:
            correct += 1

        status = "✓" if match else "✗"
        print(f"{status} Input: {user_input}")
        print(f"  Expected: {expected}")
        print(f"  Got:      {predicted}")
        print()

    accuracy = correct / total if total > 0 else 0
    print(f"Accuracy: {correct}/{total} ({accuracy*100:.1f}%)")

    print("\nOptimization complete!")
    try:
        optimized_prompt = None
        if hasattr(optimized_program, "generate"):
            gen = optimized_program.generate
            if hasattr(gen, "predict"):
                pred = gen.predict
                for attr_name in ["instructions", "_instructions", "template"]:
                    if hasattr(pred, attr_name):
                        attr = getattr(pred, attr_name)
                        if isinstance(attr, str) and len(attr) > 50:
                            optimized_prompt = attr
                            break
                        elif hasattr(attr, "instructions"):
                            optimized_prompt = attr.instructions
                            break
                if not optimized_prompt and hasattr(pred, "signature"):
                    sig = pred.signature
                    for attr_name in ["instructions", "_instructions"]:
                        if hasattr(sig, attr_name):
                            attr = getattr(sig, attr_name)
                            if isinstance(attr, str) and len(attr) > 50:
                                optimized_prompt = attr
                                break

        if optimized_prompt:
            with open("prompt-opt.txt", "w", encoding="utf-8") as f:
                f.write(optimized_prompt)
            print(f"\n✓ Saved optimized prompt to prompt-opt.txt ({len(optimized_prompt)} chars)")

            original_prompt = prompt_text
            with open("prompt_comparison.txt", "w", encoding="utf-8") as f:
                f.write("=" * 80 + "\n")
                f.write("ORIGINAL PROMPT\n")
                f.write("=" * 80 + "\n\n")
                f.write(original_prompt)
                f.write("\n\n" + "=" * 80 + "\n")
                f.write("OPTIMIZED PROMPT (by GEPA)\n")
                f.write("=" * 80 + "\n\n")
                f.write(optimized_prompt)
            print("✓ Saved comparison to prompt_comparison.txt")
        else:
            print("\n⚠ Could not extract instructions from optimized signature")
            print("  You can inspect optimized_program.generate.predict manually.")
    except Exception as e:
        import traceback

        print(f"\n⚠ Error saving optimized prompt: {e}")
        traceback.print_exc()
        print("  The optimized program is still available in memory.")

if __name__ == "__main__":
    main()

