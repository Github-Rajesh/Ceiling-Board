# Using Annotations Folder on Vast.ai

Your code is now on GitHub, but the large `annotations/` folder is excluded via `.gitignore`. Here are **5 methods** to get your annotation data to vast.ai for training.

---

## Method 1: Direct SCP Transfer (Recommended for < 50GB)

**From Windows PowerShell:**

```powershell
$IP = "YOUR_VAST_IP"
$PORT = "YOUR_PORT"
$KEY = "C:\path\to\private_key.pem"

# Transfer annotations folder to vast.ai
scp -i $KEY -r -P $PORT "C:\Users\shraj\OneDrive\Desktop\Code\Ceiling board\rf-dert-finetuning\annotations" root@${IP}:/workspace/rf-dert-finetuning/

# Verify transfer completed
ssh -i $KEY -p $PORT root@$IP "ls -lah /workspace/rf-dert-finetuning/annotations/"
```

**On vast.ai machine (after transfer):**

```bash
# Extract COCO dataset
cd /workspace/rf-dert-finetuning
python utils/convert_batch_yolo_to_coco.py --source ./annotations --output ./dataset

# Start training
python rf_dert_train.py
```

**Pros:** Simple, no compression overhead  
**Cons:** Slow for very large files, can timeout on unstable connections

---

## Method 2: Compress Before Transfer (Best for Large Files)

**On Windows:**

```powershell
# Compress annotations folder (use 7-Zip or WinRAR)
# Right-click annotations/ → 7-Zip → Add to archive → annotations.7z
# Or use PowerShell:
cd "C:\Users\shraj\OneDrive\Desktop\Code\Ceiling board\rf-dert-finetuning"
tar -czf annotations.tar.gz annotations/
```

**Transfer to vast.ai:**

```powershell
$IP = "YOUR_VAST_IP"
$PORT = "YOUR_PORT"
$KEY = "C:\path\to\private_key.pem"

scp -i $KEY -P $PORT `
  "C:\Users\shraj\OneDrive\Desktop\Code\Ceiling board\rf-dert-finetuning\annotations.tar.gz" `
  root@${IP}:/workspace/rf-dert-finetuning/
```

**On vast.ai machine:**

```bash
cd /workspace/rf-dert-finetuning

# Extract
tar -xzf annotations.tar.gz

# Verify
ls -la annotations/

# Convert to COCO format
python utils/convert_batch_yolo_to_coco.py --source ./annotations --output ./dataset

# Start training
python rf_dert_train.py
```

**Pros:** 50-70% smaller files, faster transfer  
**Cons:** Need compression/decompression time

---

## Method 3: Use rsync for Resumable Transfer (Recommended for >50GB)

**On Windows PowerShell (or use WSL/Git Bash):**

```bash
# One-time setup (Windows only):
# Install rsync: choco install rsync
# Or use WSL: wsl rsync ...

rsync -avz -e "ssh -i /c/path/to/key.pem -p PORT" \
  "C:\Users\shraj\OneDrive\Desktop\Code\Ceiling board\rf-dert-finetuning\annotations" \
  root@YOUR_VAST_IP:/workspace/rf-dert-finetuning/ \
  --progress
```

**Benefits:**
- Automatically resumes if connection drops
- Shows progress percentage
- Only transfers changed files on re-run

**On vast.ai, after transfer completes:**

```bash
cd /workspace/rf-dert-finetuning
python utils/convert_batch_yolo_to_coco.py
python rf_dert_train.py
```

---

## Method 4: Mount Annotations as Separate Dataset (For Very Large Folders)

If your annotations folder is **extremely large** (>100GB), consider uploading it separately to cloud storage first:

### Option A: AWS S3

```bash
# On vast.ai machine
aws s3 sync s3://your-bucket/annotations ./annotations --region us-east-1

# Or use gsutil for Google Cloud
gsutil -m cp -r gs://your-bucket/annotations .

# Then convert
python utils/convert_batch_yolo_to_coco.py
```

### Option B: Download from Cloud

```bash
# On vast.ai machine
wget -r --no-parent https://example.com/annotations/
unzip -r annotations.zip
python utils/convert_batch_yolo_to_coco.py
```

---

## Method 5: Pre-convert Locally, Transfer Dataset Folder (Fastest)

Do all conversions on your local machine, then transfer the much smaller `dataset/` folder:

**On Windows:**

```powershell
# Run conversion locally (if you have CUDA-capable GPU)
cd "C:\Users\shraj\OneDrive\Desktop\Code\Ceiling board\rf-dert-finetuning"
python utils/convert_batch_yolo_to_coco.py

# Compress dataset (already processed)
tar -czf dataset.tar.gz dataset/

# Transfer to vast.ai
$IP = "YOUR_VAST_IP"
$PORT = "YOUR_PORT"
$KEY = "C:\path\to\key.pem"

scp -i $KEY -P $PORT ".\dataset.tar.gz" root@${IP}:/workspace/rf-dert-finetuning/
```

**On vast.ai machine:**

```bash
cd /workspace/rf-dert-finetuning
tar -xzf dataset.tar.gz

# Ready to train!
python rf_dert_train.py
```

**Pros:** Already converted, no processing needed on vast.ai, saves compute time  
**Cons:** Requires local GPU to convert quickly

---

## Quick Reference Checklist

### ✅ Fastest Flow (for you)

```bash
# 1. On Windows, compress annotations
tar -czf annotations.tar.gz annotations/

# 2. Transfer via SCP
scp -i key.pem -P PORT annotations.tar.gz root@IP:/workspace/rf-dert-finetuning/

# 3. On vast.ai, extract and convert
ssh -i key.pem -p PORT root@IP
cd /workspace/rf-dert-finetuning
tar -xzf annotations.tar.gz
python utils/convert_batch_yolo_to_coco.py
python rf_dert_train.py
```

### Full Setup Script on Vast.ai

Create a one-liner setup that assumes annotations are already transferred:

```bash
cd /workspace && \
git clone https://github.com/Github-Rajesh/Ceiling-Board.git rf-dert-finetuning && \
cd rf-dert-finetuning && \
bash setup_vastai.sh && \
tar -xzf ../annotations.tar.gz 2>/dev/null || echo "Annotations already extracted" && \
python utils/convert_batch_yolo_to_coco.py && \
python rf_dert_train.py
```

---

## Troubleshooting

### Transfer Interrupted?
Use rsync to resume:
```bash
rsync -avz --progress -e "ssh -i key.pem -p PORT" annotations/ root@IP:/workspace/rf-dert-finetuning/annotations/
```

### Not Enough Storage on Vast.ai?
- Check available space: `df -h`
- Choose instance with ≥150GB SSD
- Delete annotations after conversion: `rm -rf annotations/`

### Dataset Folder Not Found After Conversion?
```bash
# Verify conversion worked
ls -la dataset/train/ dataset/val/ dataset/test/

# Check for errors
cat training.log | grep -i error
```

### Too Many Files Causing Transfer Issues?
Increase SSH timeouts:
```powershell
scp -i key.pem -o ConnectTimeout=60 -o BatchMode=yes -r -P PORT annotations root@IP:/workspace/rf-dert-finetuning/
```

---

## Recommended: Use Method 2 (Compress) + Method 1 (SCP)

This balances speed, simplicity, and reliability:

1. **Compress locally** (5 min): `tar -czf annotations.tar.gz annotations/`
2. **Transfer** (varies): `scp annotations.tar.gz`
3. **Extract on vast.ai** (2 min): `tar -xzf annotations.tar.gz`
4. **Convert & Train** (varies): `python utils/convert_batch_yolo_to_coco.py && python rf_dert_train.py`

Good luck with training on vast.ai! 🚀
