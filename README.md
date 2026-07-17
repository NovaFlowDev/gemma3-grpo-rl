# Gemma 3 GRPO Reinforcement Learning Reproduction

> **University Reproduction Assignment** — Group Relative Policy Optimization (GRPO) for Mathematical Reasoning on Consumer Hardware

---

## 📋 Abstract

This repository contains a fully reproducible, laptop-scale implementation of **Group Relative Policy Optimization (GRPO)** applied to **Google Gemma 3 1B Instruct** for improving grade-school mathematical reasoning. We use the open-source **TRL (Transformers Reinforcement Learning)** library by Hugging Face, **PEFT/QLoRA** for memory-efficient training, and the public **GSM8K** dataset. No RL algorithm is implemented from scratch; all training primitives are sourced from actively maintained, peer-reviewed open-source repositories.

**Key Results:**
- Model: `google/gemma-3-1b-it` (1B parameters, ~2.3 GB in 4-bit)
- Training: QLoRA (r=16) on a single consumer GPU (8–16 GB VRAM)
- Dataset: `openai/gsm8k` (train: 7,473, test: 1,319)
- Algorithm: GRPO (group-based relative advantage, no critic model)
- Duration: ~20–60 minutes for a lightweight reproduction run

---

## 📁 Project Structure

```
gemma3-grpo-rl/
├── README.md                     # This file
├── requirements.txt              # Python dependencies
├── setup.sh                      # Environment setup script (Linux/macOS)
├── src/
│   ├── config.py                 # Hyperparameters and model configs
│   ├── data_utils.py             # GSM8K loading & preprocessing
│   ├── reward_functions.py       # Reward shaping for math problems
│   ├── train.py                  # Main GRPO training script
│   ├── evaluate.py               # Evaluation on GSM8K test split
│   ├── inference.py              # Side-by-side pre/post inference
│   └── plot_metrics.py           # TensorBoard log → figure pipeline
├── report/
│   ├── report.md                 # Full university technical report
│   └── figures/                  # Generated plots
├── outputs/
│   ├── checkpoints/              # Saved LoRA adapters & checkpoints
│   └── logs/                     # TensorBoard event files
└── notebooks/
    └── inspect_dataset.ipynb     # (Optional) dataset inspection
```

---

## 🚀 Quick Start (Reproduction)

### 1. Environment Setup

```bash
# Clone this repository (or unzip the assignment archive)
cd gemma3-grpo-rl

# Create a virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# (Optional) Log in to Hugging Face to access Gemma 3
# You need to accept the license at https://huggingface.co/google/gemma-3-1b-it
huggingface-cli login
```

### 2. Run Inference Before Training (Baseline)

```bash
python src/inference.py \
  --model_id google/gemma-3-1b-it \
  --num_samples 50 \
  --output_file outputs/pre_training_samples.json
```

### 3. Launch GRPO Training

```bash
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
  --learning_rate 5e-6 \
  --lora_r 16 \
  --use_4bit
```

### 4. Evaluate After Training

```bash
python src/evaluate.py \
  --model_path outputs/checkpoints/final \
  --base_model_id google/gemma-3-1b-it \
  --num_samples 200 \
  --output_file outputs/post_eval.json
```

### 5. Generate Plots

```bash
python src/plot_metrics.py \
  --logdir outputs/logs \
  --outdir report/figures
```

---

## 🔬 Algorithm Overview

We reproduce **Group Relative Policy Optimization (GRPO)**, introduced by Shao et al. (2024) in *DeepSeekMath* and popularized by the *DeepSeek-R1* technical report (2025). GRPO is a policy-gradient RL method that:

1. **Eliminates the critic/value model** required by PPO.
2. For each prompt, generates a **group** of `G` completions.
3. Computes a **relative advantage** for each completion by comparing its reward to the group mean and standard deviation.
4. Updates the policy with a clipped surrogate objective plus a KL-divergence penalty against a frozen reference policy.

Mathematically, the advantage is:

$$
\hat{A}_{i,t} = \frac{r_i - \text{mean}(\{r_j\})}{\text{std}(\{r_j\}) + \epsilon}
$$

The per-token loss is:

$$
\mathcal{L}_{\text{GRPO}} = \mathbb{E}_{q \sim P(Q), \{o_i\}_{i=1}^G \sim \pi_{\theta_{\text{old}}}(O|q)} \left[ \frac{1}{G} \sum_{i=1}^G \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \left( \min\left( \frac{\pi_\theta}{\pi_{\theta_{\text{old}}}}, \text{clip} \right) \hat{A}_{i,t} - \beta \, \text{KL}(\pi_\theta \| \pi_{\text{ref}}) \right) \right]
$$

where `clip` uses the standard PPO clipping parameter `ε`.

All GRPO mechanics are implemented by **`trl.GRPOTrainer`** and **`trl.GRPOConfig`** from the Hugging Face TRL library.

---

## 🛠️ Hardware Requirements

| Hardware | VRAM | Expected Behavior |
|---|---|---|
| NVIDIA GTX 1660 / 2060 | 6 GB | Use `num_generations=2`, very short `max_completion_length`, or CPU offloading |
| NVIDIA RTX 3060 / 4060 | 8–12 GB | **Recommended**. `num_generations=4`, `max_completion_length=256`, QLoRA works smoothly |
| NVIDIA RTX 4070 / 3090 | 16–24 GB | Can increase `num_generations=8` and train longer |
| Apple Silicon (M1–M4) | Unified Memory | Use `device="mps"` and `load_in_8bit=True`; `num_generations=2` |
| CPU-only | RAM | Possible but extremely slow; use `num_generations=2`, very small model |

---

## 📚 Citations & Attributions

### Open-Source Implementations Used

| Component | Source | License | Role in This Project |
|---|---|---|---|
| **GRPO Algorithm & Trainer** | [Hugging Face TRL](https://github.com/huggingface/trl) | Apache 2.0 | `GRPOTrainer`, `GRPOConfig`, distributed training scaffolding, generation loop, reference-model KL tracking, advantage normalization, and logging. |
| **Gemma 3 Model Weights & Tokenizer** | [Google / Hugging Face](https://huggingface.co/google/gemma-3-1b-it) | Gemma Terms | Base causal language model and chat template. |
| **QLoRA / LoRA** | [Hugging Face PEFT](https://github.com/huggingface/peft) | Apache 2.0 | `LoraConfig`, `get_peft_model`, adapter merging, and quantization wrapper integration. |
| **4-bit Quantization** | [bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes) | MIT | `BitsAndBytesConfig` for NF4/FP4 loading of Gemma 3. |
| **Dataset** | [OpenAI GSM8K](https://huggingface.co/datasets/openai/gsm8k) | MIT | Grade-school math word problems with numerical ground-truth answers. |
| **Deep Learning Framework** | [PyTorch](https://pytorch.org/) | BSD | Backend for TRL and Transformers. |
| **Model Loading & Generation** | [Hugging Face Transformers](https://github.com/huggingface/transformers) | Apache 2.0 | `AutoModelForCausalLM`, `AutoTokenizer`, `BitsAndBytesConfig`, and generation utilities. |

### Academic Papers

1. **Shao, Z., et al. (2024).** *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models.* arXiv:2402.03300. — **Introduces GRPO.**
2. **DeepSeek-AI (2025).** *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning.* arXiv:2501.12948. — **Large-scale GRPO demonstration.**
3. **Schulman, J., et al. (2017).** *Proximal Policy Optimization Algorithms.* arXiv:1707.06347. — **Foundation for PPO, which GRPO extends.**
4. **Hu, E., et al. (2022).** *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR 2022. — **Parameter-efficient fine-tuning theory.**
5. **Dettmers, T., et al. (2023).** *QLoRA: Efficient Finetuning of Quantized LLMs.* NeurIPS 2023. — **4-bit quantization + LoRA.**
6. **Cobbe, K., et al. (2021).** *Training Verifiers to Solve Math Word Problems.* arXiv:2110.14168. — **GSM8K dataset.**
7. **Team, G. (2025).** *Gemma 3 Technical Report.* Google DeepMind. — **Model architecture and training recipe.**

---

## ⚠️ Known Limitations & Troubleshooting

| Issue | Cause | Mitigation |
|---|---|---|
| **OOM during generation** | `num_generations` too high for VRAM | Reduce `num_generations` to 2–4, or enable `use_vllm` (requires extra install). |
| **Loss increases** | GRPO loss is dominated by KL penalty; *increasing loss is normal* early in training. | Monitor `reward` and `reward_std` instead. If `reward` rises, training is working. |
| **All rewards = 0** | Answer extraction fails or model is too small to follow format. | Inspect generated completions in logs; relax format requirements or add a format reward. |
| **Model generates nonsense** | Temperature too high or max_completion_length too short. | Lower temperature to 0.6, increase max_completion_length to 512. |
| **Slow training** | Generation is the bottleneck. | Install `trl[vllm]` and set `use_vllm=True` in `GRPOConfig`, or use `use_transformers_continuous_batching=True`. |

---

## 📝 License

This reproduction project is provided for **educational and research purposes**. The code in `src/` is released under the MIT License. Model weights and datasets are subject to their respective upstream licenses (Gemma Terms, Apache 2.0, MIT).

---

## 🤝 Acknowledgments

This project is a direct reproduction of techniques published by the DeepSeek team and implemented by the Hugging Face TRL community. No original algorithmic code was written; the contribution of this repository is a ** curated, documented, end-to-end pipeline** suitable for university-level replication studies.

---

*For detailed methodology, mathematical derivations, and experimental analysis, see `report/report.md`.*
