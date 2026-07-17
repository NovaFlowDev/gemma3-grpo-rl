#!/bin/bash
# setup.sh — Environment bootstrap for Gemma 3 GRPO reproduction
# Tested on Ubuntu 22.04 / macOS 14 / WSL2

set -e

echo "=== Gemma 3 GRPO Reproduction Setup ==="

# Detect Python version
PYTHON_VERSION=$(python3 --version 2>/dev/null || python --version 2>/dev/null)
echo "Detected Python: $PYTHON_VERSION"

# Create virtual environment if it doesn't exist
if [ ! -d "venv" ]; then
    echo "Creating virtual environment 'venv'..."
    python3 -m venv venv || python -m venv venv
fi

# Activate
source venv/bin/activate

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip setuptools wheel

# Install PyTorch with appropriate index
# (User should edit the next line if they need CUDA 12.4 vs 12.1 vs CPU)
echo "Installing PyTorch (CUDA 12.4 build by default)..."
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

# Install remaining requirements
echo "Installing project requirements..."
pip install -r requirements.txt

# Optional: install vLLM for faster GRPO generation
# echo "Installing vLLM (optional, requires CUDA)..."
# pip install trl[vllm]

# Optional: install math-verify for strict reward checking
# pip install math-verify

# Verify key imports
echo "Verifying imports..."
python -c "import torch; print('PyTorch version:', torch.__version__)"
python -c "import transformers; print('Transformers version:', transformers.__version__)"
python -c "import trl; print('TRL version:', trl.__version__)"
python -c "from trl import GRPOTrainer, GRPOConfig; print('GRPOTrainer available: OK')"

echo ""
echo "=== Setup Complete ==="
echo "Activate the environment with: source venv/bin/activate"
echo "Then run training with: python src/train.py ..."
