#!/bin/bash
# Setup script for vast.ai - Run this after SSHing into the machine

set -e  # Exit on error

echo "=== RF-DERT Finetuning Setup for Vast.ai ==="

# Install system dependencies
echo "[1/5] Updating system packages..."
apt update && apt upgrade -y

# Install Python development tools
echo "[2/5] Installing build tools..."
apt install -y build-essential python3.12 python3.12-venv python3.12-dev git wget

# Create workspace
echo "[3/5] Setting up workspace..."
mkdir -p /workspace
cd /workspace

# Create virtual environment
echo "[4/5] Creating Python virtual environment..."
python3.12 -m venv venv
source venv/bin/activate

# Upgrade pip and install torch with CUDA support
echo "[5/5] Installing PyTorch and dependencies..."
pip install --upgrade pip setuptools wheel

# Install PyTorch with CUDA 11.8 support (adjust if needed)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Install project dependencies
if [ -f "rf-dert-finetuning/requirements.txt" ]; then
    pip install -r rf-dert-finetuning/requirements.txt
else
    echo "Warning: requirements.txt not found, installing minimum packages..."
    pip install rfdetr tensorboard
fi

echo ""
echo "=== Setup Complete! ==="
echo ""
echo "Next steps:"
echo "1. cd /workspace/rf-dert-finetuning"
echo "2. source /workspace/venv/bin/activate"
echo "3. python rf_dert_train.py  (to train)"
echo "4. python model_infernce.py  (to run inference)"
echo ""
