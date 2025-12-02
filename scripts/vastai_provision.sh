#!/bin/bash
# Vast.ai Instance Provisioning Script
# For A100/H100/H200 GPU training

set -e

echo "============================================"
echo "Vast.ai LoRA Training Environment Setup"
echo "============================================"

# Detect instance type
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
GPU_MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader | head -1)
echo "GPU: $GPU_NAME ($GPU_MEM)"

# Set working directory
WORKSPACE="/workspace"
cd "$WORKSPACE"

echo ""
echo "Installing system dependencies..."
echo "============================================"

apt-get update -qq
apt-get install -y -qq git wget curl htop tmux

echo ""
echo "Setting up Python environment..."
echo "============================================"

# Use system Python with venv
python3 -m venv venv
source venv/bin/activate

pip install --upgrade pip wheel setuptools

echo ""
echo "Installing PyTorch..."
echo "============================================"

# Check existing PyTorch or install
if python -c "import torch" 2>/dev/null; then
    TORCH_VERSION=$(python -c "import torch; print(torch.__version__)")
    echo "PyTorch already installed: $TORCH_VERSION"
else
    # Install PyTorch with CUDA 12.1 (common on Vast.ai)
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
fi

# Verify
python -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}, Device: {torch.cuda.get_device_name(0)}')"

echo ""
echo "Cloning sd-scripts..."
echo "============================================"

cd "$WORKSPACE"
if [ ! -d "sd-scripts" ]; then
    git clone https://github.com/kohya-ss/sd-scripts.git
fi
cd sd-scripts

echo ""
echo "Installing dependencies..."
echo "============================================"

pip install -r requirements.txt
pip install -e .

# Additional dependencies
pip install transformers accelerate safetensors
pip install sentencepiece protobuf
pip install bitsandbytes
pip install prodigyopt
pip install xformers  # Usually available on datacenter GPUs

# Caption generation
pip install open_clip_torch
pip install salesforce-lavis
pip install timm ftfy regex

echo ""
echo "Creating directory structure..."
echo "============================================"

mkdir -p "$WORKSPACE/models"
mkdir -p "$WORKSPACE/dataset"
mkdir -p "$WORKSPACE/output"
mkdir -p "$WORKSPACE/configs"

echo ""
echo "Setting up environment activation..."
echo "============================================"

cat > "$WORKSPACE/activate.sh" << 'EOF'
#!/bin/bash
source /workspace/venv/bin/activate
cd /workspace/sd-scripts

# Memory optimizations
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_LAUNCH_BLOCKING=0

echo "Environment activated!"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
EOF

chmod +x "$WORKSPACE/activate.sh"

echo ""
echo "Creating quick-start training script..."
echo "============================================"

cat > "$WORKSPACE/train.sh" << 'EOF'
#!/bin/bash
source /workspace/activate.sh

CONFIG=${1:-"/workspace/configs/flux_face_lora.yaml"}

echo "Starting training with config: $CONFIG"
echo "============================================"

python flux_train_network.py --config "$CONFIG"
EOF

chmod +x "$WORKSPACE/train.sh"

echo ""
echo "============================================"
echo "Vast.ai Provisioning Complete!"
echo "============================================"
echo ""
echo "Instance Info:"
echo "  GPU: $GPU_NAME"
echo "  Memory: $GPU_MEM"
echo ""
echo "Quick Start:"
echo "  1. Upload models to /workspace/models/"
echo "  2. Upload dataset to /workspace/dataset/"
echo "  3. Upload config to /workspace/configs/"
echo "  4. Run: ./train.sh /workspace/configs/your_config.yaml"
echo ""
echo "Or manually:"
echo "  source /workspace/activate.sh"
echo "  python flux_train_network.py --config your_config.yaml"
echo ""

# Create model download helper
cat > "$WORKSPACE/download_models.sh" << 'DLEOF'
#!/bin/bash
# Model download helper - fill in your HuggingFace token

HF_TOKEN="${HF_TOKEN:-your_token_here}"

cd /workspace/models

echo "Downloading FLUX models..."
echo "Note: You need HF access to black-forest-labs/FLUX.1-dev"

# Using huggingface-cli
pip install -q huggingface_hub

python << PYEOF
from huggingface_hub import hf_hub_download, login
import os

token = os.environ.get('HF_TOKEN', 'your_token_here')
if token != 'your_token_here':
    login(token=token)

# Download FLUX.1-dev files
models = [
    ("black-forest-labs/FLUX.1-dev", "flux1-dev.safetensors"),
    ("black-forest-labs/FLUX.1-dev", "ae.safetensors"),
    ("comfyanonymous/flux_text_encoders", "clip_l.safetensors"),
    ("comfyanonymous/flux_text_encoders", "t5xxl_fp16.safetensors"),
]

for repo, filename in models:
    print(f"Downloading {filename}...")
    try:
        hf_hub_download(repo_id=repo, filename=filename, local_dir=".")
        print(f"  ✓ {filename}")
    except Exception as e:
        print(f"  ✗ Failed: {e}")
PYEOF

echo "Download complete!"
ls -la /workspace/models/
DLEOF

chmod +x "$WORKSPACE/download_models.sh"

echo "Model download helper created: /workspace/download_models.sh"
echo "Run with: HF_TOKEN=your_token ./download_models.sh"
echo ""
