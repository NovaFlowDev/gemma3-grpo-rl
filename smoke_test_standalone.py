"""
smoke_test_standalone.py — Standalone smoke test without Hugging Face datasets download.

This tests all preprocessing and reward logic locally using synthetic GSM8K-like data,
so it works even in environments without the 'datasets' library or internet access.
"""

import sys
import os

# Ensure src/ is importable
sys.path.insert(0, os.path.dirname(__file__))

from src.config import get_default_config, ExperimentConfig
from src.data_utils import (
    extract_ground_truth_number,
    format_gsm8k_prompt,
)
from src.reward_functions import (
    accuracy_reward,
    format_reward,
    _extract_final_number,
    _normalize_number,
)


# Synthetic GSM8K examples for testing
SYNTHETIC_DATA = [
    {
        "question": "Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her friends every day with four. She sells the remainder at the farmers' market daily for $2 per fresh duck egg. How much in dollars does she make every day at the farmers' market?",
        "answer": "Janet sells 16 - 3 - 4 = 9 eggs per day. At $2 per egg, she makes 9 * 2 = $18 per day. #### 18",
        "expected_gt": "18",
    },
    {
        "question": "A robe takes 2 bolts of blue fiber and half that much white fiber. How many bolts in all does it take?",
        "answer": "It takes 2 / 2 = 1 bolt of white fiber. So in total it takes 2 + 1 = 3 bolts. #### 3",
        "expected_gt": "3",
    },
    {
        "question": "What is 2 + 2?",
        "answer": "2 + 2 = 4. #### 4",
        "expected_gt": "4",
    },
    {
        "question": "A number with no delimiter.",
        "answer": "Just 42.",
        "expected_gt": "42",
    },
]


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
    
    # Test with synthetic dataset
    for item in SYNTHETIC_DATA:
        result = extract_ground_truth_number(item["answer"])
        assert result == item["expected_gt"], f"Failed on synthetic: {item['answer']}"
        print(f"  ✓ Synthetic: '{item['answer'][:50]}...' → '{result}'")
    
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


def test_synthetic_dataset_preprocessing():
    print("=" * 60)
    print("[TEST 4] Synthetic Dataset Preprocessing Pipeline")
    print("=" * 60)
    
    cfg = get_default_config()
    system = cfg.data.system_prompt
    
    processed = []
    for item in SYNTHETIC_DATA:
        gt = extract_ground_truth_number(item["answer"])
        messages = format_gsm8k_prompt(item["question"], system)
        processed.append({
            "prompt": messages,
            "ground_truth": gt,
            "raw_answer": item["answer"],
        })
        print(f"  Q: {item['question'][:60]}...")
        print(f"  GT: {gt} | Messages: {len(messages)} item(s)")
    
    # All ground truths should be non-empty
    assert all(p["ground_truth"] != "" for p in processed)
    print("  ✓ All synthetic samples have valid ground truth\n")
    return processed


def test_reward_functions(processed_dataset):
    print("=" * 60)
    print("[TEST 5] Reward Functions")
    print("=" * 60)
    
    # Use first sample
    sample = processed_dataset[0]
    gt = sample["ground_truth"]
    print(f"  Ground truth: '{gt}'")
    
    prompts = [sample["prompt"]]
    
    # Correct answer, boxed
    completions_correct = [f"The answer is \\boxed{{{gt}}}."]
    rewards = accuracy_reward(prompts, completions_correct, [gt])
    print(f"  Correct + boxed: {rewards} (expected [1.0])")
    assert rewards == [1.0]
    
    # Wrong answer, boxed
    completions_wrong = [f"The answer is \\boxed{{99999}}."]
    rewards = accuracy_reward(prompts, completions_wrong, [gt])
    print(f"  Wrong + boxed: {rewards} (expected [0.0])")
    assert rewards == [0.0]
    
    # Correct answer, no box (relies on last number extraction)
    completions_no_box = [f"The answer is {gt}."]
    rewards = accuracy_reward(prompts, completions_no_box, [gt])
    print(f"  Correct + no box: {rewards} (should be 1.0 if extraction works)")
    assert rewards == [1.0]
    
    # Format reward
    fmt_rewards = format_reward(prompts, completions_correct)
    print(f"  Format reward (boxed): {fmt_rewards} (expected [0.5])")
    assert fmt_rewards == [0.5]
    
    fmt_rewards = format_reward(prompts, completions_no_box)
    print(f"  Format reward (no box): {fmt_rewards} (expected [0.0])")
    assert fmt_rewards == [0.0]
    
    # Combined
    total_rewards = [a + f for a, f in zip(
        accuracy_reward(prompts, completions_correct, [gt]),
        format_reward(prompts, completions_correct)
    )]
    print(f"  Combined reward (correct+boxed): {total_rewards} (expected [1.5])")
    assert total_rewards == [1.5]
    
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


def test_chat_template_compatibility():
    print("=" * 60)
    print("[TEST 8] Chat Template Structure (Gemma 3 compatible)")
    print("=" * 60)
    
    # Gemma 3 expects messages with role and content keys
    system = "You are a helpful assistant."
    question = "Solve: 5 * 6 = ?"
    messages = format_gsm8k_prompt(question, system)
    
    # Verify structure
    for msg in messages:
        assert "role" in msg, "Missing 'role' key"
        assert "content" in msg, "Missing 'content' key"
        assert msg["role"] in ["system", "user", "assistant"]
        assert isinstance(msg["content"], str)
    
    # Verify order: system first, then user
    if len(messages) == 2:
        assert messages[0]["role"] == "system"
        assert messages[1]["role"] == "user"
    elif len(messages) == 1:
        assert messages[0]["role"] == "user"
    
    print(f"  Messages: {messages}")
    print("  ✓ Chat template structure OK\n")


def test_batch_processing():
    print("=" * 60)
    print("[TEST 9] Batch Reward Processing")
    print("=" * 60)
    
    # Simulate a batch of 4 completions (as in GRPO with G=4)
    prompts = ["prompt1", "prompt2", "prompt3", "prompt4"]
    completions = [
        "\\boxed{10}",
        "The answer is 10",  # no box, correct number
        "\\boxed{20}",  # wrong
        "Some random text",  # no number
    ]
    gts = ["10", "10", "10", "10"]
    
    acc_rewards = accuracy_reward(prompts, completions, gts)
    fmt_rewards = format_reward(prompts, completions)
    
    print(f"  Completions: {completions}")
    print(f"  Accuracy rewards: {acc_rewards}")
    print(f"  Format rewards:   {fmt_rewards}")
    
    expected_acc = [1.0, 1.0, 0.0, 0.0]
    expected_fmt = [0.5, 0.0, 0.5, 0.0]
    
    assert acc_rewards == expected_acc, f"Accuracy mismatch: {acc_rewards}"
    assert fmt_rewards == expected_fmt, f"Format mismatch: {fmt_rewards}"
    
    # Verify GRPO advantage calculation logic manually
    rewards = [a + f for a, f in zip(acc_rewards, fmt_rewards)]
    mean_r = sum(rewards) / len(rewards)
    std_r = (sum((r - mean_r)**2 for r in rewards) / len(rewards)) ** 0.5
    advantages = [(r - mean_r) / (std_r + 1e-6) for r in rewards]
    
    print(f"  Total rewards:    {rewards}")
    print(f"  Mean reward:      {mean_r:.4f}")
    print(f"  Std reward:       {std_r:.4f}")
    print(f"  Advantages:       {[f'{a:.3f}' for a in advantages]}")
    print("  ✓ Batch processing and advantage logic OK\n")


def main():
    print("\n" + "=" * 60)
    print("GEMMA 3 GRPO DATA PIPELINE SMOKE TEST (Standalone)")
    print("=" * 60 + "\n")
    
    try:
        test_config()
        test_ground_truth_extraction()
        test_prompt_formatting()
        processed = test_synthetic_dataset_preprocessing()
        test_reward_functions(processed)
        test_answer_extraction_edge_cases()
        test_normalization()
        test_chat_template_compatibility()
        test_batch_processing()
        
        print("=" * 60)
        print("🎉 ALL SMOKE TESTS PASSED")
        print("=" * 60)
        print("\nThe data pipeline is ready for training.")
        print("Key findings:")
        print("  - Config system loads correctly")
        print("  - Ground truth extraction handles #### delimiter and fallback")
        print("  - Prompt formatting produces Gemma 3-compatible chat messages")
        print("  - Reward functions correctly score accuracy and format")
        print("  - Batch processing works for GRPO group size G=4")
        print("  - Edge cases (empty, commas, negatives, decimals) handled")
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
