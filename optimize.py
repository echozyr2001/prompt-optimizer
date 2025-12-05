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

DEFAULT_INPUT_KEY = os.getenv("INPUT_KEY", "input")
DEFAULT_OUTPUT_KEY = os.getenv("OUTPUT_KEY", "output")
DEFAULT_MAIN_MODEL = os.getenv("MAIN_MODEL") or os.getenv("ANTHROPIC_MODEL", "anthropic/claude-3.5-haiku")
DEFAULT_FEEDBACK_MODEL = (
    os.getenv("FEEDBACK_MODEL")
    or os.getenv("OPENAI_REFLECTION_MODEL")
    or os.getenv("ANTHROPIC_REFLECTION_MODEL")
    or "openai/gpt-4.1-mini"
)
DEFAULT_METRIC = os.getenv("METRIC", "exact")  # choices: exact, command

def load_prompt(path: str = "prompt.txt") -> str:
    """Load the seed prompt users want to optimize."""
    with open(path, "r", encoding="utf-8") as f:
        return f.read().strip()


def load_test_dataset(
    file_path: str = "tests.json", input_key: str = DEFAULT_INPUT_KEY, output_key: str = DEFAULT_OUTPUT_KEY
) -> List[Dict]:
    """Load eval cases."""
    with open(file_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    missing = [i for i, ex in enumerate(raw) if input_key not in ex or output_key not in ex]
    if missing:
        raise ValueError(f"Missing required keys '{input_key}'/'{output_key}' in rows: {missing}")
    return raw


def build_signature(prompt_text: str, input_key: str, output_key: str):
    """
    Build a dynamic DSPy signature wired to the user prompt.
    DSPy will treat the prompt as instructions for the ChainOfThought.
    """

    class GenericSignature(dspy.Signature):
        __doc__ = prompt_text
        locals()[input_key]: str = dspy.InputField(desc=f"User provided {input_key}")
        locals()[output_key]: str = dspy.OutputField(desc=f"Target {output_key}")

    return GenericSignature


class GenericModule(dspy.Module):
    """Wrap ChainOfThought with dynamic input/output keys."""

    def __init__(self, signature, input_key: str):
        super().__init__()
        self.input_key = input_key
        self.generate = dspy.ChainOfThought(signature)

    def forward(self, **kwargs):
        if self.input_key not in kwargs:
            raise ValueError(f"Expected input key '{self.input_key}'")
        return self.generate(**{self.input_key: kwargs[self.input_key]})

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


def evaluate_exact(gold: str, pred: str) -> float:
    return float(gold.strip() == pred.strip())


def make_metric(output_key: str, metric_type: str = DEFAULT_METRIC):
    """Build GEPA-compatible metric callable."""

    def metric(gold, pred, trace=None, pred_name=None, pred_trace=None):
        gold_text = getattr(gold, output_key)
        pred_text = getattr(pred, output_key)
        if metric_type == "command":
            return evaluate_command(gold_text, pred_text)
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


def configure_openai_base_url():
    base_url = os.getenv("OPENAI_BASE_URL") or os.getenv("BASE_URL")
    if base_url:
        os.environ["OPENAI_API_BASE"] = base_url
        os.environ["LITELLM_API_BASE"] = base_url
        print(f"Using custom OpenAI base URL: {base_url}")

def main():
    configure_openai_base_url()

    # Main LM
    main_model = DEFAULT_MAIN_MODEL
    main_key = resolve_api_key(main_model)
    if not main_key:
        print(f"Error: API key missing for main model '{main_model}'")
        return
    print(f"Using main model: {main_model}")
    dspy.configure(lm=dspy.LM(main_model, api_key=main_key))

    # Feedback / reflection LM (optional but recommended for GEPA)
    feedback_model = DEFAULT_FEEDBACK_MODEL
    feedback_key = resolve_api_key(feedback_model)
    reflection_lm = None
    if feedback_key:
        print(f"Using feedback model: {feedback_model}")
        reflection_lm = dspy.LM(feedback_model, api_key=feedback_key)
    else:
        print(f"Warning: feedback model '{feedback_model}' missing API key, GEPA will still try without.")

    # Load data
    print("Loading test dataset...")
    test_data = load_test_dataset(input_key=DEFAULT_INPUT_KEY, output_key=DEFAULT_OUTPUT_KEY)
    print(f"Loaded {len(test_data)} test cases")

    # Build DSPy program
    prompt_text = load_prompt()
    signature = build_signature(prompt_text, DEFAULT_INPUT_KEY, DEFAULT_OUTPUT_KEY)
    program = GenericModule(signature, input_key=DEFAULT_INPUT_KEY)

    # Convert to examples
    examples = [
        dspy.Example(**{DEFAULT_INPUT_KEY: item[DEFAULT_INPUT_KEY], DEFAULT_OUTPUT_KEY: item[DEFAULT_OUTPUT_KEY]}).with_inputs(
            DEFAULT_INPUT_KEY
        )
        for item in test_data
    ]

    train_size = int(len(examples) * 0.8) or len(examples)
    trainset = examples[:train_size]
    devset = examples[train_size:] or examples

    print(f"Training set: {len(trainset)} examples")
    print(f"Development set: {len(devset)} examples")

    metric = make_metric(DEFAULT_OUTPUT_KEY, DEFAULT_METRIC)
    eval_metric = metric

    print("\nStarting optimization...")
    optimized_program = None

    if GEPA is not None:
        try:
            gepa = GEPA(metric=metric, reflection_lm=reflection_lm, auto="light")
            try:
                optimized_program = gepa.compile(student=program, trainset=trainset, valset=devset)
            except TypeError:
                optimized_program = gepa.compile(student=program, trainset=trainset)
            print("Successfully used GEPA optimizer")
        except (TypeError, AttributeError) as e:
            print(f"GEPA API issue: {e}")

    if optimized_program is None:
        try:
            from dspy.teleprompt import MIPRO

            optimizer = MIPRO(metric=metric, num_threads=1)
            optimized_program = optimizer.compile(student=program, trainset=trainset, valset=devset)
            print("Using MIPRO optimizer")
        except Exception as e:
            print(f"MIPRO failed: {e}")
            from dspy.teleprompt import BootstrapFewShot

            optimizer = BootstrapFewShot(metric=metric)
            optimized_program = optimizer.compile(student=program, trainset=trainset)
            print("Using BootstrapFewShot optimizer")

    print("\n" + "=" * 60)
    print("Testing optimized program on development set...")
    print("=" * 60)

    correct = 0
    total = len(devset)

    for example in devset:
        inputs = example.inputs() if hasattr(example, "inputs") else {DEFAULT_INPUT_KEY: getattr(example, DEFAULT_INPUT_KEY)}
        result = optimized_program(**inputs)
        predicted = getattr(result, DEFAULT_OUTPUT_KEY)
        expected = getattr(example, DEFAULT_OUTPUT_KEY)
        user_input = inputs.get(DEFAULT_INPUT_KEY)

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

