# Vast.ai Quick Reference Cheat Sheet

## SSH Connection
```powershell
ssh -i C:\path\to\key.pem root@YOUR_VAST_IP -p YOUR_PORT
```

## Initial Setup (One-time)
```bash
cd /workspace
git clone https://github.com/yourusername/rf-dert-finetuning.git
cd rf-dert-finetuning
bash setup_vastai.sh
```

## Training
```bash
cd /workspace/rf-dert-finetuning
source /workspace/venv/bin/activate
python rf_dert_train.py

# Or in background:
screen -S training
python rf_dert_train.py
# [Ctrl+A] then D to detach
# screen -r training    (to reattach)
```

## Inference
```bash
source /workspace/venv/bin/activate
python model_infernce.py
python pred.py
python crop_entities.py
```

## Monitor GPU Usage
```bash
nvidia-smi
# or watch it continuously:
watch -n 1 nvidia-smi
```

## Monitor Training with TensorBoard
```bash
tensorboard --logdir=./output/logs --host=0.0.0.0 --port=6006
# Forward port: ssh -i key.pem -L 6006:localhost:6006 root@IP -p PORT
# Visit: http://localhost:6006
```

## Resume Training from Checkpoint
Edit `rf_dert_train.py` and uncomment `resume="./output/checkpoint.pth"`, then:
```bash
python rf_dert_train.py
```

## File Transfer (from Windows PowerShell)

### Upload files to vast.ai
```powershell
scp -i C:\path\to\key.pem -r -P $PORT local\path\file root@$IP:/workspace/
```

### Download results from vast.ai
```powershell
$IP = "YOUR_VAST_IP"
$PORT = "YOUR_PORT"
scp -i C:\path\to\key.pem -r -P $PORT root@$IP:/workspace/rf-dert-finetuning/output ./results/
```

## Reduce Memory Usage
If OOM errors occur, edit `rf_dert_train.py`:
```python
batch_size=2,            # Reduce from 4
grad_accum_steps=8,      # Increase to keep effective batch size
image_size=1024,         # Reduce from 1280
```

## Check Logs
```bash
tail -f training.log
tail -f training_20251234_120000.log
```

## Stop Training
```bash
# If running in foreground:
# [Ctrl+C]

# If running in screen:
# screen -r training
# [Ctrl+C]
```

## Always Terminate Instance When Done!
- Go to vast.ai dashboard
- Click "Destroy" on your instance
- This stops all charges
