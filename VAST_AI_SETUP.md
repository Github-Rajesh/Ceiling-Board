# Vast.ai Setup Guide for RF-DERT Finetuning

## Overview
This guide explains how to train and run inference on your RF-DERT ceiling board detection model using **vast.ai**, a GPU rental marketplace offering cost-effective GPU instances.

---

## 1. Prepare Your Codebase for Vast.ai

### 1.1 Create a Requirements File
First, create a `requirements.txt` file for easy installation:

```bash
pip freeze > requirements.txt
```

Or manually create one with core dependencies:

```txt
rfdetr>=1.3.0
torch>=2.0.0
torchvision>=0.15.0
tensorboard>=2.11.0
numpy
pillow
matplotlib
```

### 1.2 Package Your Code
Create a `.tar.gz` file of your entire project:

```powershell
# On Windows PowerShell:
tar -czf rf-dert-finetuning.tar.gz `
  -Path crop_entities.py, model_infernce.py, pred.py, `
  pyproject.toml, README.md, rf_dert_train.py, `
  annotations, utils, dataset
```

OR compress manually:
- Use 7-Zip or WinRAR to create `.tar.gz` or `.zip`
- Include: all `.py` files, `pyproject.toml`, `annotations/`, `utils/`, `dataset/`, `docs/`

---

## 2. Set Up Vast.ai Account

1. **Sign up** at [vast.ai](https://vast.ai)
2. **Add payment method** (credit card, crypto, or prepaid account)
3. **Create/upload SSH key**:
   - In vast.ai dashboard: Settings → SSH Keys
   - Generate a new key pair or upload existing one
   - Download the private key (keep it safe)
4. **Set API key** (optional, for programmatic access)

---

## 3. Launch a GPU Instance on Vast.ai

### 3.1 Choose Instance Specifications

**For Training (recommended specs):**
- **GPU**: RTX 4090 / A100 / RTX 6000 Ada (required for batch_size=4)
- **VRAM**: ≥24GB (your batch_size=4 with image_size=1280 × 4 images needs ~20GB)
- **CPU**: ≥8 cores
- **RAM**: ≥32GB
- **Storage**: ≥100GB SSD (for dataset + model + outputs)
- **Network**: Unmetered preferred

**For Inference Only (lower cost):**
- **GPU**: RTX 4070 / RTX 3090 / A6000 (≥24GB VRAM)
- **CPU**: ≥4 cores
- **RAM**: ≥16GB
- **Storage**: ≥50GB

### 3.2 Launch Instance

1. Go to vast.ai → **Browse** → Filter by:
   - GPU type (select from above)
   - Min VRAM, CPU cores, RAM, Disk
   - Price tolerance (sort by $/hr)

2. Click **RENT** on a machine

3. **Create Instance**:
   - Image: Select **PyTorch** (ubuntu-based, comes with CUDA)
   - SSH Key: Select your key from dropdown
   - Launch

4. Note the **SSH connection details** shown (e.g., `ssh -i key.pem root@123.45.67.89 -p 22`)

---

## 4. Connect & Set Up Environment

### 4.1 SSH into Machine

```bash
# On Windows PowerShell (with PuTTY or native SSH):
ssh -i C:\path\to\private_key root@YOUR_VAST_IP -p YOUR_PORT

# Or use PuTTY GUI and convert .pem key to .ppk format
```

### 4.2 Initial Setup

Once connected via SSH:

```bash
# Update system
apt update && apt upgrade -y

# Install Python 3.12 (if needed)
apt install -y python3.12 python3.12-venv python3-pip git

# Create virtual environment
python3.12 -m venv /workspace/venv
source /workspace/venv/bin/activate

# Install core dependencies
pip install --upgrade pip setuptools wheel
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install rfdetr tensorboard
```

---

## 5. Transfer Your Data & Code

### Option A: Upload via SCP (Recommended for first transfer)

**From Windows PowerShell (using Git Bash or WSL):**

```bash
# Transfer compressed project
scp -i C:\path\to\key.pem -r -P YOUR_PORT rf-dert-finetuning.tar.gz root@YOUR_VAST_IP:/workspace/

# SSH in and extract
ssh -i C:\path\to\key.pem root@YOUR_VAST_IP -p YOUR_PORT

# Inside SSH session:
cd /workspace
tar -xzf rf-dert-finetuning.tar.gz
cd rf-dert-finetuning
```

### Option B: Clone from GitHub (Fastest)

If you push your code to GitHub:

```bash
# SSH into machine
cd /workspace
git clone https://github.com/yourusername/rf-dert-finetuning.git
cd rf-dert-finetuning
```

### Option C: Download Dataset via rsync

For large datasets:

```bash
# From vast.ai machine back to local:
rsync -avz -e "ssh -i key.pem -p PORT" root@IP:/workspace/rf-dert-finetuning/output/ ./local_output/
```

---

## 6. Run Training on Vast.ai

### 6.1 Start Training Session

```bash
# Navigate to project
cd /workspace/rf-dert-finetuning
source /workspace/venv/bin/activate

# Run training
python rf_dert_train.py
```

### 6.2 Monitor with TensorBoard (Optional)

In another SSH terminal:

```bash
# Start TensorBoard
tensorboard --logdir=./output/logs --host=0.0.0.0 --port=6006

# Forward port to local machine from your Windows terminal:
# ssh -i key.pem -L 6006:localhost:6006 root@IP -p PORT
# Then visit: http://localhost:6006
```

### 6.3 Run Training in Background (using `screen` or `nohup`)

```bash
# Option 1: Using screen (recommended)
screen -S training
python rf_dert_train.py
# Press Ctrl+A then D to detach

# Reattach later:
# screen -r training

# Option 2: Using nohup
nohup python rf_dert_train.py > training.log 2>&1 &

# Check logs:
tail -f training.log
```

### 6.4 Resume Training from Checkpoint

Edit `rf_dert_train.py` and uncomment:

```python
model.train(
    dataset_dir="./dataset/",
    epochs=100,
    batch_size=4,
    grad_accum_steps=4,
    lr=1e-4,
    output_dir="./output/",
    device="cuda",
    tensorboard=True,
    image_size=1280,
    resume="./output/checkpoint.pth"  # ← Uncomment this
)
```

Then run:

```bash
python rf_dert_train.py
```

---

## 7. Run Inference on Vast.ai

### 7.1 Single Image Inference

```bash
source /workspace/venv/bin/activate
cd /workspace/rf-dert-finetuning

# Run inference
python model_infernce.py
```

### 7.2 Batch Visualization

```bash
python pred.py
```

### 7.3 Extract Entities

```bash
python crop_entities.py
```

---

## 8. Download Results

### 8.1 Download Checkpoints & Outputs

```bash
# From your local Windows machine (PowerShell):
$IP = "YOUR_VAST_IP"
$PORT = "YOUR_PORT"

# Download output directory
scp -i C:\path\to\key.pem -r -P $PORT root@$IP`:/workspace/rf-dert-finetuning/output ./results/

# Download specific file
scp -i C:\path\to\key.pem -P $PORT root@$IP`:/workspace/rf-dert-finetuning/output/checkpoint.pth ./checkpoint.pth
```

---

## 9. Cost Optimization Tips

### Save Money:

1. **Spot Instances**: Vast.ai offers cheaper "interruptible" instances (can be shut down)
   - Good for training with checkpoints for resuming
   - Not recommended for long inference jobs

2. **Cheaper GPUs**: 
   - RTX 4070 (~$0.25/hr) vs RTX 4090 (~$0.40/hr)
   - Still sufficient for batch_size=4 with 1280×1280 images

3. **Reduce Epochs**: 
   - Start with 20 epochs to test pipeline before full 100-epoch run
   - Modify `epochs=20` in `rf_dert_train.py`

4. **Batch Size Reduction** (if VRAM limited):
   ```python
   batch_size=2,
   grad_accum_steps=8,  # Increase to maintain effective batch
   ```

5. **Stop Unused Instances**: Always terminate machines when done
   - Vast.ai dashboard → Instance → Destroy (to avoid charges)

---

## 10. Troubleshooting

### Issue: Out of Memory (OOM)
```bash
# Reduce batch size in rf_dert_train.py:
batch_size=2,
grad_accum_steps=8,

# Or reduce image size:
image_size=1024,  # Instead of 1280
```

### Issue: Slow Data Transfer
- Use `.tar.gz` compression instead of individual files
- Consider using `rsync` for resumable transfers
- Transfer dataset in smaller chunks

### Issue: SSH Connection Drops
```bash
# Add keep-alive in SSH config
ssh -i key.pem -o ServerAliveInterval=60 root@IP -p PORT
```

### Issue: Can't Find Checkpoint
```bash
# Verify file exists:
ls -la ./output/checkpoint.pth

# If missing, check training logs:
cat training.log | grep "checkpoint"
```

### Issue: CUDA Out of Memory During Inference
```bash
# Clear GPU cache in Python:
import torch
torch.cuda.empty_cache()
```

---

## 11. Quick Command Reference

```bash
# Setup
ssh -i key.pem root@IP -p PORT
cd /workspace/rf-dert-finetuning
source /workspace/venv/bin/activate

# Training
python rf_dert_train.py

# Inference
python model_infernce.py

# Visualize
python pred.py

# Extract entities
python crop_entities.py

# Monitor
tensorboard --logdir=./output/logs --host=0.0.0.0 --port=6006

# Download results
scp -i key.pem -r -P PORT root@IP:/workspace/rf-dert-finetuning/output ./results/

# Stop instance
# Go to vast.ai dashboard and click Destroy
```

---

## 12. Advanced: Automation with Scripts

### 12.1 Create Training Script on Vast.ai

Create `/workspace/run_training.sh`:

```bash
#!/bin/bash
cd /workspace/rf-dert-finetuning
source /workspace/venv/bin/activate
python rf_dert_train.py 2>&1 | tee training.log
echo "Training complete!"
```

Make executable and run:

```bash
chmod +x /workspace/run_training.sh
screen -S training -d -m /workspace/run_training.sh
```

### 12.2 Automated Transfer Script

On your local machine, create `sync_vast.ps1`:

```powershell
$IP = "YOUR_VAST_IP"
$PORT = "YOUR_PORT"
$KEY = "C:\path\to\key.pem"

# Download latest output
scp -i $KEY -r -P $PORT root@${IP}:/workspace/rf-dert-finetuning/output ./results/

Write-Host "Sync complete!"
```

---

## Next Steps

1. ✅ Prepare code and data locally
2. ✅ Create vast.ai account and add payment
3. ✅ Launch GPU instance
4. ✅ Transfer project files and dataset
5. ✅ Run training or inference
6. ✅ Download results
7. ✅ Terminate instance (to stop charges)

Good luck with your RF-DERT training!
