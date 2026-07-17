#!/bin/bash
# run_experiment.sh — Full reproduction pipeline from baseline to plots.
# Run this after setup.sh and huggingface-cli login.

set -e

echo "========================================"
echo "Gemma 3 GRPO Full Reproduction Pipeline"
echo "========================================"

# 0. Activate environment
source venv/bin/activate

# 1. Baseline inference (pre-training)
echo "[1/5] Running baseline inference..."
python src/inference.py \
  --model_id google/gemma-3-1b-it \
  --num_samples 50 \
  --output_file outputs/pre_training_samples.json

# 2. GRPO Training
echo "[2/5] Starting GRPO training (this may take 30–60 minutes)..."
python src/train.py \
  --model_id google/gemma-3-1b-it \
  --output_dir outputs/checkpoints \
  --logging_dir outputs/logs \
  --num_train_epochs 1 \
  --max_steps 300 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 4 \
  --num_generations 4 \
  --max_prompt_length 512 \
  --max_completion_length 256 \
  --temperature 0.9 \
  --learning_rate 5e-6 \
  --beta 0.04 \
  --seed 42 \
  --logging_steps 10 \
  --save_steps 100 \
  --gradient_checkpointing \
  --bf16 \
  --lora_r 16 \
  --lora_alpha 32 \
  --use_4bit \
  --max_train_samples 1000 \
  --max_test_samples 200

# 3. Post-training evaluation
echo "[3/5] Evaluating trained model..."
python src/evaluate.py \
  --model_path outputs/checkpoints/final \
  --base_model_id google/gemma-3-1b-it \
  --num_samples 200 \
  --output_file outputs/post_eval.json

# 4. Post-training inference (qualitative inspection)
echo "[4/5] Generating post-training samples..."
python src/inference.py \
  --model_id google/gemma-3-1b-it \
  --adapter_path outputs/checkpoints/final \
  --num_samples 50 \
  --output_file outputs/post_training_samples.json

# 5. Plot metrics
echo "[5/5] Generating figures..."
python src/plot_metrics.py \
  --logdir outputs/logs \
  --outdir report/figures

echo "========================================"
echo "Pipeline complete!"
echo "  Baseline samples: outputs/pre_training_samples.json"
echo "  Post-training eval: outputs/post_eval.json"
echo "  Post-training samples: outputs/post_training_samples.json"
echo "  Figures: report/figures/"
echo "========================================"
