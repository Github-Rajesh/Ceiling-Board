#!/bin/bash
# One-line setup script for vast.ai
# Usage: curl https://your-raw-url/setup.sh | bash
# Or: wget https://your-raw-url/setup.sh -O - | bash

cd /tmp
git clone https://github.com/yourusername/rf-dert-finetuning.git
cd rf-dert-finetuning
bash setup_vastai.sh
