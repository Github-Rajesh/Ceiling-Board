#!/bin/bash
# Training runner script for vast.ai
# Run with: screen -S training -d -m ./run_training.sh

cd /workspace/rf-dert-finetuning

# Activate environment
source /workspace/venv/bin/activate

# Print system info
echo "=== System Information ==="
echo "Date: $(date)"
nvidia-smi
echo ""

# Run training with output to log file
echo "=== Starting Training ==="
python rf_dert_train.py 2>&1 | tee training_$(date +%Y%m%d_%H%M%S).log

echo ""
echo "=== Training Complete ==="
echo "Checkpoint saved to: ./output/checkpoint.pth"
echo "Download results and remember to terminate your instance!"
