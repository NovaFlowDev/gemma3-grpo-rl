@echo off
REM setup.bat — Environment bootstrap for Gemma 3 GRPO reproduction (Windows)
REM Tested on Windows 11 + Python 3.11

echo === Gemma 3 GRPO Reproduction Setup ===

REM Create virtual environment
if not exist venv (
    echo Creating virtual environment 'venv'...
    python -m venv venv
)

REM Activate
call venv\Scripts\activate.bat

REM Upgrade pip
echo Upgrading pip...
pip install --upgrade pip setuptools wheel

REM Install PyTorch (CUDA 12.4 by default; edit if you need CPU or CUDA 11.8)
echo Installing PyTorch (CUDA 12.4 build)...
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

REM Install project requirements
echo Installing project requirements...
pip install -r requirements.txt

REM Verify imports
echo Verifying imports...
python -c "import torch; print('PyTorch version:', torch.__version__)"
python -c "import transformers; print('Transformers version:', transformers.__version__)"
python -c "import trl; print('TRL version:', trl.__version__)"
python -c "from trl import GRPOTrainer, GRPOConfig; print('GRPOTrainer available: OK')"

echo.
echo === Setup Complete ===
echo Activate the environment with: venv\Scripts\activate.bat
echo Then run training with: python src\train.py ...
