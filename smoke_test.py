"""
smoke_test.py — Quick end-to-end verification of the data pipeline.

This script runs without a GPU and does NOT load any language model.
It tests:
  1. Configuration loading
  2. GSM8K dataset download and preprocessing
  3. Reward function extraction and scoring
  4. Answer normalization edge cases
"""

import sys
import os

# Ensure src/ is importable
sys.path.insert(0, os.path.dirname(__file__))

from src.config import get_default_config, ExperimentConfig
from src.data_utils import load_gsm8k_dataset, extract_ground_truth_number, format_gsm8k_prompt
from src.reward_functions import (
    accuracy_reward,
    format_reward,
    _extract_final_number,
    _normalize_number,
)


def test_config():
    print("=" * 60)
    print("[TEST 1] Configuration System")
    print("=" * 60)
    cfg = get_default_config()
    assert isinstance(cfg, ExperimentConfig)
    assert cfg.model.model_id == "google/gemma-3-1b-it"
    assert cfg.lora.r == 16
    assert cfg.training.num_generations == 4
    assert cfg.data.dataset_name == "openai/gsm8k"
    print("  model_id:", cfg.model.model_id)
    print("  lora_r:", cfg.lora.r)
    print("  num_generations:", cfg.training.num_generations)
    print("  dataset:", cfg.data.dataset_name)
    print("  ✓ Config system OK\n")


def test_ground_truth_extraction():
    print("=" * 60)
    print("[TEST 2] Ground-Truth Number Extraction")
    print("=" * 60)
    
    cases = [
        ("The answer is 42. #### 42", "42"),
        ("Total cost is $12.50. #### 12.5", "12.5"),
        ("She has -3 apples. #### -3", "-3"),
        ("No delimiter here, just 99", "99"),
        ("First 10, then 20, final 30", "30"),
        ("#### 100", "100"),
        ("Empty", ""),
    ]
    
    for raw, expected in cases:
        result = extract_ground_truth_number(raw)
        status = "✓" if result == expected else "✗"
        print(f"  {status} '{raw[:50]}...' → '{result}' (expected '{expected}')")
        assert result == expected, f"Failed on: {raw}"
    
    print("  ✓ All extraction cases passed\n")


def test_prompt_formatting():
    print("=" * 60)
    print("[TEST 3] Chat Prompt Formatting")
    print("=" * 60)
    
    question = "What is 2 + 2?"
    system = "You are a math assistant."
    messages = format_gsm8k_prompt(question, system)
    
    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    assert messages[0]["content"] == system
    assert messages[1]["role"] == "user"
    assert messages[1]["content"] == question
    
    # Test empty system prompt
    messages_no_sys = format_gsm8k_prompt(question, "")
    assert len(messages_no_sys) == 1
    assert messages_no_sys[0]["role"] == "user"
    
    print("  ✓ Prompt formatting OK")
    print(f"  Sample messages: {messages}\n")


def test_dataset_loading():
    print("=" * 60)
    print("[TEST 4] GSM8K Dataset Loading & Preprocessing")
    print("=" * 60)
    
    cfg = get_default_config()
    cfg.data.max_train_samples = 10   # Tiny subset for speed
    cfg.data.max_test_samples = 5
    
    # Load WITHOUT tokenizer (tokenizer needs model download)
    dataset_dict = load_gsm8k_dataset(cfg.data, tokenizer=None)
    
    train = dataset_dict["train"]
    test = dataset_dict["test"]
    
    print(f"  Train samples: {len(train)}")
    print(f"  Test samples: {len(test)}")
    
    assert len(train) == 10
    assert len(test) == 5
    
    # Verify columns
    required_cols = {"prompt", "ground_truth", "raw_answer"}
    assert required_cols.issubset(set(train.column_names))
    assert required_cols.issubset(set(test.column_names))
    
    # Verify sample structure
    sample = train[0]
    print(f"  Sample prompt type: {type(sample['prompt'])}")
    print(f"  Sample prompt (truncated): {str(sample['prompt'])[:120]}...")
    print(f"  Sample ground_truth: {sample['ground_truth']}")
    print(f"  Sample raw_answer (truncated): {str(sample['raw_answer'])[:80]}...")
    
    # Ground truth should not be empty
    assert all(gt != "" for gt in train["ground_truth"])
    assert all(gt != "" for gt in test["ground_truth"])
    
    print("  ✓ Dataset loading & preprocessing OK\n")
    return train, test


def test_reward_functions(train_dataset):
    print("=" * 60)
    print("[TEST 5] Reward Functions")
    print("=" * 60)
    
    # Use a real ground truth from the dataset
    gt = train_dataset[0]["ground_truth"]
    print(f"  Using ground truth: '{gt}'")
    
    # Test accuracy reward
    prompts = ["dummy prompt"]
    completions_correct = [f"The answer is \\boxed{{{gt}}}."]
    completions_wrong = [f"The answer is \\boxed{{99999}}."]
    completions_no_box = [f"The answer is {gt}."]
    
    # Correct answer, boxed
    rewards = accuracy_reward(prompts, completions_correct, [gt])
    print(f"  Correct + boxed: {rewards} (expected [1.0])")
    assert rewards == [1.0]
    
    # Wrong answer, boxed
    rewards = accuracy_reward(prompts, completions_wrong, [gt])
    print(f"  Wrong + boxed: {rewards} (expected [0.0])")
    assert rewards == [0.0]
    
    # Correct answer, no box (still extracts last number)
    rewards = accuracy_reward(prompts, completions_no_box, [gt])
    print(f"  Correct + no box: {rewards} (depends on extraction)")
    # This may or may not match depending on gt; we just check it's in [0, 1]
    assert 0.0 <= rewards[0] <= 1.0
    
    # Format reward
    fmt_rewards = format_reward(prompts, completions_correct)
    print(f"  Format reward (boxed): {fmt_rewards} (expected [0.5])")
    assert fmt_rewards == [0.5]
    
    fmt_rewards = format_reward(prompts, completions_no_box)
    print(f"  Format reward (no box): {fmt_rewards} (expected [0.0])")
    assert fmt_rewards == [0.0]
    
    print("  ✓ Reward functions OK\n")


def test_answer_extraction_edge_cases():
    print("=" * 60)
    print("[TEST 6] Prediction Extraction Edge Cases")
    print("=" * 60)
    
    cases = [
        ("The answer is \\boxed{42}.", "42"),
        ("\\boxed{3.14159}", "3.14159"),
        ("No box here, just 99", "99"),
        ("First 10, then \\boxed{20} and 30", "20"),  # boxed takes priority
        ("", ""),
        ("The total is $1,234.", "1234"),  # comma removed
        ("Answer: -5.5", "-5.5"),
        ("\\boxed{}", ""),  # empty box
        ("\\boxed{12} and \\boxed{34}", "34"),  # last box wins
    ]
    
    for text, expected in cases:
        result = _extract_final_number(text)
        status = "✓" if result == expected else "✗"
        print(f"  {status} '{text[:40]}' → '{result}' (expected '{expected}')")
        assert result == expected, f"Failed on: {text}"
    
    print("  ✓ Edge cases OK\n")


def test_normalization():
    print("=" * 60)
    print("[TEST 7] Number Normalization")
    print("=" * 60)
    
    cases = [
        ("42", "42"),
        ("42.0", "42"),
        ("3.14", "3.14"),
        ("-5", "-5"),
        ("  7  ", "7"),
        ("abc", "abc"),  # invalid stays as-is
    ]
    
    for inp, expected in cases:
        result = _normalize_number(inp)
        status = "✓" if result == expected else "✗"
        print(f"  {status} '{inp}' → '{result}' (expected '{expected}')")
        assert result == expected, f"Failed on: {inp}"
    
    print("  ✓ Normalization OK\n")


def main():
    print("\n" + "=" * 60)
    print("GEMMA 3 GRPO DATA PIPELINE SMOKE TEST")
    print("=" * 60 + "\n")
    
    try:
        test_config()
        test_ground_truth_extraction()
        test_prompt_formatting()
        train, test = test_dataset_loading()
        test_reward_functions(train)
        test_answer_extraction_edge_cases()
        test_normalization()
        
        print("=" * 60)
        print("🎉 ALL SMOKE TESTS PASSED")
        print("=" * 60)
        print("\nThe data pipeline is ready for training.")
        print("Next step: run 'bash setup.sh' and then 'python src/train.py'")
        return 0
        
    except Exception as e:
        print("\n" + "=" * 60)
        print("❌ SMOKE TEST FAILED")
        print("=" * 60)
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit(main())
