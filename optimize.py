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
    Returns 1.0 if exact match, 0.0 otherwise.
    """
    # Normalize: strip whitespace and compare
    gold_normalized = gold.strip()
    pred_normalized = pred.strip()
    
    if gold_normalized == pred_normalized:
        return 1.0
    return 0.0

# Create metric function for GEPA
# GEPA requires metric to accept 5 arguments: (gold, pred, trace, pred_name, pred_trace)
def command_metric(gold, pred, trace=None, pred_name=None, pred_trace=None):
    """
    Metric function for evaluating command generation.
    GEPA requires this to return a dict with 'score' and optionally 'feedback'.
    """
    score = evaluate_command(gold.output, pred.command)
    feedback = "命令正确" if score > 0 else f"命令错误。期望：{gold.output}，实际：{pred.command}"
    return {"score": score, "feedback": feedback}

def main():
    # Check for OpenAI API key
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("Error: OPENAI_API_KEY environment variable not set")
        print("Please set it with: export OPENAI_API_KEY='your-key-here'")
        return
    
    # Initialize DSPy with OpenAI
    # DSPy 3.0 uses dspy.LM instead of dspy.OpenAI
    lm = dspy.LM("openai/gpt-4o-mini", api_key=api_key)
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
            reflection_lm = dspy.LM("openai/gpt-4o", api_key=api_key)
            # GEPA requires one of: max_metric_calls, max_full_evals, or auto
            gepa = GEPA(
                metric=metric,
                reflection_lm=reflection_lm,
                auto="light",  # Use auto mode for optimization
            )
            # GEPA compile typically only takes trainset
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
        result = optimized_program(user_intent=example.input)
        predicted = result.command
        expected = example.output
        
        # Use evaluate_command directly for testing
        match = evaluate_command(expected, predicted) > 0
        if match:
            correct += 1
        
        status = "✓" if match else "✗"
        print(f"{status} Input: {example.input}")
        print(f"  Expected: {expected}")
        print(f"  Got:      {predicted}")
        print()
    
    accuracy = correct / total if total > 0 else 0
    print(f"Accuracy: {correct}/{total} ({accuracy*100:.1f}%)")
    
    # Save optimized prompt
    # The optimized prompt is embedded in the optimized_program
    # We can extract it from the LM's history or save the program state
    print("\nOptimization complete!")
    print("\nTo use the optimized program, save it and load it in your application.")
    
    # Save the optimized program
    # DSPy programs can be saved using pickle or json
    import pickle
    with open("optimized_program.pkl", "wb") as f:
        pickle.dump(optimized_program, f)
    print("Saved optimized program to optimized_program.pkl")

if __name__ == "__main__":
    main()

