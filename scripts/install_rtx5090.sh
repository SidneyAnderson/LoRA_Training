#!/bin/bash
# RTX 5090 LoRA Training Environment Setup
# Requires CUDA 12.8+ for sm_120 architecture

set -e

echo "============================================"
echo "RTX 5090 LoRA Training Environment Setup"
echo "============================================"

# Check for NVIDIA driver
if ! command -v nvidia-smi &> /dev/null; then
    echo "ERROR: NVIDIA driver not found. Please install NVIDIA drivers first."
    exit 1
fi

# Check GPU
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
echo "Detected GPU: $GPU_NAME"

# Check CUDA version
CUDA_VERSION=$(nvidia-smi | grep "CUDA Version" | awk '{print $9}')
echo "CUDA Version: $CUDA_VERSION"

# Warn if CUDA < 12.8 for RTX 5090
if [[ "$GPU_NAME" == *"5090"* ]]; then
    CUDA_MAJOR=$(echo $CUDA_VERSION | cut -d. -f1)
    CUDA_MINOR=$(echo $CUDA_VERSION | cut -d. -f2)
    if [[ $CUDA_MAJOR -lt 12 ]] || [[ $CUDA_MAJOR -eq 12 && $CUDA_MINOR -lt 8 ]]; then
        echo "WARNING: RTX 5090 requires CUDA 12.8+. Current: $CUDA_VERSION"
        echo "Some features may not work correctly."
    fi
fi

# Create working directory
INSTALL_DIR="$HOME/lora-training"
mkdir -p "$INSTALL_DIR"
cd "$INSTALL_DIR"

echo ""
echo "Setting up Python environment..."
echo "============================================"

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Upgrade pip
pip install --upgrade pip wheel setuptools

echo ""
echo "Installing PyTorch with CUDA 12.8..."
echo "============================================"

# Install PyTorch with CUDA 12.8 (for RTX 5090)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

# Verify PyTorch CUDA
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'Device: {torch.cuda.get_device_name(0)}')"

echo ""
echo "Cloning sd-scripts (Kohya)..."
echo "============================================"

# Clone Kohya's sd-scripts
if [ ! -d "sd-scripts" ]; then
    git clone https://github.com/kohya-ss/sd-scripts.git
fi
cd sd-scripts

echo ""
echo "Installing sd-scripts dependencies..."
echo "============================================"

pip install -r requirements.txt
pip install -e .

# Install additional dependencies for FLUX
pip install transformers accelerate safetensors
pip install sentencepiece protobuf
pip install bitsandbytes  # For 8-bit optimizers

# Install Prodigy optimizer
pip install prodigyopt

echo ""
echo "Installing caption generation dependencies..."
echo "============================================"

pip install open_clip_torch
pip install salesforce-lavis  # For BLIP-2
pip install timm  # For Florence-2
pip install ftfy regex

echo ""
echo "Creating directory structure..."
echo "============================================"

mkdir -p "$INSTALL_DIR/models"
mkdir -p "$INSTALL_DIR/dataset"
mkdir -p "$INSTALL_DIR/output"
mkdir -p "$INSTALL_DIR/configs"

echo ""
echo "Creating activation script..."
echo "============================================"

cat > "$HOME/activate_lora_training.sh" << 'EOF'
#!/bin/bash
export INSTALL_DIR="$HOME/lora-training"
source "$INSTALL_DIR/venv/bin/activate"
cd "$INSTALL_DIR/sd-scripts"

# CUDA optimizations for RTX 5090
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_LAUNCH_BLOCKING=0

echo "LoRA training environment activated!"
echo "Working directory: $(pwd)"
echo "Python: $(which python)"
echo "PyTorch CUDA: $(python -c 'import torch; print(torch.cuda.is_available())')"
EOF

chmod +x "$HOME/activate_lora_training.sh"

echo ""
echo "============================================"
echo "Installation Complete!"
echo "============================================"
echo ""
echo "Next steps:"
echo "1. Download FLUX models to: $INSTALL_DIR/models/"
echo "   - flux1-dev.safetensors"
echo "   - ae.safetensors"
echo "   - clip_l.safetensors"
echo "   - t5xxl_fp16.safetensors"
echo ""
echo "2. Prepare your dataset in: $INSTALL_DIR/dataset/"
echo ""
echo "3. Activate environment:"
echo "   source ~/activate_lora_training.sh"
echo ""
echo "4. Run training:"
echo "   python flux_train_network.py --config your_config.yaml"
echo ""
