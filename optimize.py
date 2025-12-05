#!/usr/bin/env python3
"""
Optimize the command generation prompt using DSPy GEPA algorithm.
"""

import json
import os
import dspy
from typing import List, Dict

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

# Load the original prompt
def load_original_prompt() -> str:
    """Load the original prompt from prompt.txt"""
    with open("prompt.txt", "r") as f:
        return f.read().strip()

# Define the signature for command generation
class CommandGeneration(dspy.Signature):
    """Convert natural language user intent into a terminal command."""
    
    user_intent: str = dspy.InputField(desc="Natural language description of what command to generate")
    command: str = dspy.OutputField(desc="The executable terminal command (single line, no markdown)")

# Define the module
class CommandGenerator(dspy.Module):
    """A module that generates terminal commands from natural language."""
    
    def __init__(self):
        super().__init__()
        self.generate = dspy.ChainOfThought(CommandGeneration)
    
    def forward(self, user_intent: str = None, input: str = None):
        # Support both 'user_intent' and 'input' parameter names for compatibility
        intent = user_intent or input
        if intent is None:
            raise ValueError("Either 'user_intent' or 'input' must be provided")
        return self.generate(user_intent=intent)

# Load test dataset
def load_test_dataset(file_path: str = "tests.json") -> List[Dict]:
    """Load test cases from JSON file"""
    with open(file_path, "r") as f:
        return json.load(f)

# Create evaluation metric
def evaluate_command(gold: str, pred: str) -> float:
    """
    Evaluate if the generated command matches the expected command.
    Returns 1.0 if match (exact or functionally equivalent), 0.0 otherwise.
    """
    # Normalize: strip whitespace
    gold_normalized = gold.strip()
    pred_normalized = pred.strip()
    
    # Exact match
    if gold_normalized == pred_normalized:
        return 1.0
    
    # Check for functional equivalence
    # Remove extra whitespace and compare
    gold_clean = ' '.join(gold_normalized.split())
    pred_clean = ' '.join(pred_normalized.split())
    if gold_clean == pred_clean:
        return 1.0
    
    # Check if quotes are functionally equivalent
    # Single quotes and double quotes are equivalent for literal strings without variables
    # But we need to be careful - double quotes allow variable expansion
    import re
    
    # Extract the base command and arguments
    gold_parts = gold_clean.split()
    pred_parts = pred_clean.split()
    
    if len(gold_parts) != len(pred_parts):
        return 0.0
    
    # Compare each part, allowing quote equivalence for literals
    for g, p in zip(gold_parts, pred_parts):
        # Remove quotes for comparison
        g_unquoted = g.strip("'\"")
        p_unquoted = p.strip("'\"")
        
        if g_unquoted != p_unquoted:
            # Check if it's just a quote difference and no variables involved
            if '$' not in g and '$' not in p:
                # For literals, single vs double quotes are equivalent
                if g_unquoted == p_unquoted:
                    continue
            return 0.0
    
    return 1.0

# Create metric function for GEPA
# GEPA requires metric to accept 5 arguments: (gold, pred, trace, pred_name, pred_trace)
def command_metric(gold, pred, trace=None, pred_name=None, pred_trace=None):
    """
    Metric function for evaluating command generation.
    GEPA can accept either a number (0-1) or a dict with 'score' and 'feedback'.
    Let's try returning just the score first, and if needed, return dict.
    """
    score = evaluate_command(gold.output, pred.command)
    # Try returning just the score (float) first
    # If GEPA needs dict, we can change this
    return score

def main():
    # Main model: Anthropic Claude 3.5 Haiku (required)
    anthropic_key = os.getenv("ANTHROPIC_API_KEY")
    if not anthropic_key:
        print("Error: ANTHROPIC_API_KEY environment variable not set")
        print("Please set it with: export ANTHROPIC_API_KEY='your-key-here'")
        return
    
    # Optional: OpenAI key for reflection model (GPT-5)
    openai_key = os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL") or os.getenv("BASE_URL")
    
    # Configure main LM (Anthropic)
    main_model = os.getenv("ANTHROPIC_MODEL", "anthropic/claude-3.5-haiku")
    print(f"Using Anthropic main model: {main_model}")
    lm = dspy.LM(main_model, api_key=anthropic_key)
    dspy.configure(lm=lm)
    
    # Load test dataset
    print("Loading test dataset...")
    test_data = load_test_dataset()
    print(f"Loaded {len(test_data)} test cases")
    
    # Convert to DSPy examples
    # Use 'user_intent' to match the forward method parameter
    examples = [
        dspy.Example(user_intent=item["input"], output=item["output"]).with_inputs("user_intent")
        for item in test_data
    ]
    
    # Split into train and dev sets
    train_size = int(len(examples) * 0.8)
    trainset = examples[:train_size]
    devset = examples[train_size:]
    
    print(f"Training set: {len(trainset)} examples")
    print(f"Development set: {len(devset)} examples")
    
    # Initialize the module
    print("\nInitializing command generator module...")
    program = CommandGenerator()
    
    # Load original prompt
    original_prompt = load_original_prompt()
    print(f"\nOriginal prompt length: {len(original_prompt)} characters")
    
    # Set the prompt in the LM
    # We'll optimize the prompt using GEPA
    print("\nStarting GEPA optimization...")
    
    # Create metric function
    metric = command_metric
    
    # Try to use GEPA optimizer
    # GEPA may have different API, so we'll try multiple approaches
    if GEPA is not None:
        try:
            # Try GEPA with reflection LM (more powerful model for reflection)
            # Reflection uses OpenAI GPT-5 if OPENAI_API_KEY is set, otherwise fallback to Anthropic Sonnet
            if openai_key:
                reflection_model = os.getenv("OPENAI_REFLECTION_MODEL", "openai/gpt-5")
                print(f"Using OpenAI reflection model: {reflection_model}")
                if base_url:
                    print(f"Using custom base URL for reflection: {base_url}")
                    os.environ["OPENAI_API_BASE"] = base_url
                    os.environ["LITELLM_API_BASE"] = base_url
                reflection_lm = dspy.LM(reflection_model, api_key=openai_key)
            else:
                reflection_model = os.getenv("ANTHROPIC_REFLECTION_MODEL", "anthropic/claude-3.7-sonnet")
                print(f"Using Anthropic reflection model: {reflection_model}")
                reflection_lm = dspy.LM(reflection_model, api_key=anthropic_key)
            # GEPA requires one of: max_metric_calls, max_full_evals, or auto
            gepa = GEPA(
                metric=metric,
                reflection_lm=reflection_lm,
                auto="light",  # Use auto mode for optimization
            )
            # GEPA compile can take both trainset and valset
            # Providing valset helps with generalization
            try:
                optimized_program = gepa.compile(
                    student=program,
                    trainset=trainset,
                    valset=devset,
                )
            except TypeError:
                # If valset not supported, use only trainset
                optimized_program = gepa.compile(
                    student=program,
                    trainset=trainset,
                )
            print("Successfully used GEPA optimizer")
        except (TypeError, AttributeError) as e:
            # Fallback to MIPRO or other optimizer if GEPA API is different
            print(f"GEPA API issue: {e}")
            print("Trying alternative optimizer...")
            try:
                from dspy.teleprompt import MIPRO
                optimizer = MIPRO(metric=metric, num_threads=1)
                optimized_program = optimizer.compile(
                    student=program,
                    trainset=trainset,
                    valset=devset,
                )
                print("Using MIPRO optimizer")
            except Exception as e2:
                print(f"Alternative optimizer also failed: {e2}")
                print("Using BootstrapFewShot as fallback...")
                from dspy.teleprompt import BootstrapFewShot
                # BootstrapFewShot only takes trainset, not valset
                optimizer = BootstrapFewShot(metric=metric)
                optimized_program = optimizer.compile(
                    student=program,
                    trainset=trainset,
                )
                print("Using BootstrapFewShot optimizer")
    else:
        # GEPA not available, use alternative
        print("GEPA not available, using MIPRO optimizer...")
        try:
            from dspy.teleprompt import MIPRO
            optimizer = MIPRO(metric=metric, num_threads=1)
            optimized_program = optimizer.compile(
                student=program,
                trainset=trainset,
                valset=devset,
            )
            print("Using MIPRO optimizer")
        except Exception as e:
            print(f"MIPRO also failed: {e}")
            print("Using BootstrapFewShot as fallback...")
            from dspy.teleprompt import BootstrapFewShot
            # BootstrapFewShot only takes trainset, not valset
            optimizer = BootstrapFewShot(metric=metric)
            optimized_program = optimizer.compile(
                student=program,
                trainset=trainset,
            )
            print("Using BootstrapFewShot optimizer")
    
    # Test the optimized program
    print("\n" + "="*60)
    print("Testing optimized program on development set...")
    print("="*60)
    
    correct = 0
    total = len(devset)
    
    for example in devset:
        # Use example.inputs() to get the input dictionary, or access user_intent directly
        inputs = example.inputs() if hasattr(example, 'inputs') else {'user_intent': example.user_intent}
        result = optimized_program(**inputs)
        predicted = result.command
        expected = example.output
        user_intent = inputs.get("user_intent")
        
        # Use evaluate_command directly for testing
        match = evaluate_command(expected, predicted) > 0
        if match:
            correct += 1
        
        status = "✓" if match else "✗"
        print(f"{status} Input: {user_intent}")
        print(f"  Expected: {expected}")
        print(f"  Got:      {predicted}")
        print()
    
    accuracy = correct / total if total > 0 else 0
    print(f"Accuracy: {correct}/{total} ({accuracy*100:.1f}%)")
    
    # Save optimized prompt
    print("\nOptimization complete!")
    try:
        optimized_prompt = None
        
        # Try multiple ways to extract the optimized prompt
        if hasattr(optimized_program, 'generate'):
            gen = optimized_program.generate
            if hasattr(gen, 'predict'):
                pred = gen.predict
                # Try different attribute names
                for attr_name in ['instructions', '_instructions', 'template']:
                    if hasattr(pred, attr_name):
                        attr = getattr(pred, attr_name)
                        if isinstance(attr, str) and len(attr) > 100:  # Reasonable prompt length
                            optimized_prompt = attr
                            break
                        elif hasattr(attr, 'instructions'):
                            optimized_prompt = attr.instructions
                            break
                
                # If still not found, try signature attribute
                if not optimized_prompt and hasattr(pred, 'signature'):
                    sig = pred.signature
                    for attr_name in ['instructions', '_instructions']:
                        if hasattr(sig, attr_name):
                            attr = getattr(sig, attr_name)
                            if isinstance(attr, str) and len(attr) > 100:
                                optimized_prompt = attr
                                break
        
        if optimized_prompt:
            # Save to file (per request: prompt-opt.txt)
            with open("prompt-opt.txt", "w", encoding="utf-8") as f:
                f.write(optimized_prompt)
            print(f"\n✓ Saved optimized prompt to prompt-opt.txt")
            print(f"  Prompt length: {len(optimized_prompt)} characters")
            
            # Also save a comparison file
            original_prompt = load_original_prompt()
            with open("prompt_comparison.txt", "w", encoding="utf-8") as f:
                f.write("=" * 80 + "\n")
                f.write("ORIGINAL PROMPT\n")
                f.write("=" * 80 + "\n\n")
                f.write(original_prompt)
                f.write("\n\n" + "=" * 80 + "\n")
                f.write("OPTIMIZED PROMPT (by GEPA)\n")
                f.write("=" * 80 + "\n\n")
                f.write(optimized_prompt)
            print(f"✓ Saved comparison to prompt_comparison.txt")
        else:
            print("\n⚠ Could not extract instructions from optimized signature")
            print("  The optimized program structure may have changed.")
            print("  You can manually inspect optimized_program.generate.predict to find the prompt.")
    except Exception as e:
        import traceback
        print(f"\n⚠ Error saving optimized prompt: {e}")
        traceback.print_exc()
        print("  The optimized program is still available in memory.")

if __name__ == "__main__":
    main()

