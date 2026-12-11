#!/usr/bin/env bash
# setup_server.sh — create project folder + conda env for Tigrinya CPT
# Run once on the server: bash /workspace/sft_data/scripts/setup_server.sh
set -euo pipefail

PROJECT_DIR="/workspace/atsbaha_tigrinya"
ENV_NAME="ti_llm"
PYTHON_VER="3.11"
CONDA="/opt/conda/bin/conda"

# ── 1. Project folder ────────────────────────────────────────────────────────
echo "=== Creating project folder: $PROJECT_DIR ==="
mkdir -p "$PROJECT_DIR"/{models,data/{native,translated},checkpoints/{cpt_v1,sft_v1},scripts,logs,outputs,eval}
echo "Folder structure:"
find "$PROJECT_DIR" -maxdepth 2 -type d | sort

# ── 2. Conda environment ─────────────────────────────────────────────────────
echo ""
echo "=== Creating conda env: $ENV_NAME (Python $PYTHON_VER) ==="
"$CONDA" create -n "$ENV_NAME" python="$PYTHON_VER" -y

# ── 3. Detect CUDA ───────────────────────────────────────────────────────────
echo ""
echo "=== Detecting CUDA version ==="
CUDA_VER=$(nvidia-smi | grep -oP "CUDA Version: \K[0-9]+\.[0-9]+" | head -1)
echo "nvidia-smi reports CUDA $CUDA_VER"
CUDA_MAJOR=$(echo "$CUDA_VER" | cut -d. -f1)
if   [ "$CUDA_MAJOR" -ge 12 ]; then TORCH_IDX="cu121"
elif [ "$CUDA_MAJOR" -eq 11 ]; then TORCH_IDX="cu118"
else echo "Unknown CUDA major $CUDA_MAJOR — defaulting to cu121"; TORCH_IDX="cu121"
fi
TORCH_URL="https://download.pytorch.org/whl/$TORCH_IDX"
echo "Using torch index: $TORCH_URL"

# ── 4. Install PyTorch ───────────────────────────────────────────────────────
echo ""
echo "=== Installing PyTorch (CUDA $TORCH_IDX) ==="
"$CONDA" run -n "$ENV_NAME" pip install \
    torch torchvision torchaudio \
    --index-url "$TORCH_URL"

# ── 5. Install HuggingFace stack ─────────────────────────────────────────────
echo ""
echo "=== Installing HuggingFace packages ==="
"$CONDA" run -n "$ENV_NAME" pip install \
    "transformers>=4.52" \
    "peft>=0.14" \
    "accelerate>=0.33" \
    "bitsandbytes>=0.43" \
    datasets \
    huggingface_hub \
    sentencepiece \
    tqdm \
    scipy

# ── 6. Verify ────────────────────────────────────────────────────────────────
echo ""
echo "=== Verification ==="
"$CONDA" run -n "$ENV_NAME" python - <<'PYEOF'
import torch, transformers, peft, bitsandbytes
print(f"torch        : {torch.__version__}")
print(f"CUDA avail   : {torch.cuda.is_available()}")
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f"GPU          : {p.name}")
    print(f"VRAM         : {p.total_memory / 1e9:.1f} GB")
print(f"transformers : {transformers.__version__}")
print(f"peft         : {peft.__version__}")
print(f"bitsandbytes : {bitsandbytes.__version__}")
PYEOF

echo ""
echo "=== Setup complete ==="
echo "  Project dir  : $PROJECT_DIR"
echo "  Conda env    : $ENV_NAME"
echo "  To activate  : conda activate $ENV_NAME"
echo "  Or run via   : $CONDA run -n $ENV_NAME python scripts/run_cpt.py --diagnostic ..."
