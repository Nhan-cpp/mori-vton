#!/usr/bin/env bash
# Cài đặt môi trường GPU Linux CUDA (BF16) cho MORI VTON (FASHN VTON 1.5 parser-free + LoRA training).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
VENV_DIR="${VENV_DIR:-$HOME/.venvs/mori-vton-gpu}"
WEIGHTS_DIR="${WEIGHTS_DIR:-$HOME/mori-weights}"
CUDA_TAG="${CUDA_TAG:-cu124}"
TORCH_VERSION="${TORCH_VERSION:-2.6.0}"
TORCHVISION_VERSION="${TORCHVISION_VERSION:-0.21.0}"
PARSER_FREE="${PARSER_FREE:-1}"
SKIP_WEIGHTS="${SKIP_WEIGHTS:-0}"

FASHN_REPO="https://github.com/fashn-AI/fashn-vton-1.5"
FASHN_REV="7c0f10af3f91ad4048fe9729c470a13ef905d25a"
FASHN_SRC="$VENV_DIR/fashn-src"
PATCH_FILE="$REPO_ROOT/patches/fashn-vton-parser-free.patch"

echo "[1/6] Kiểm tra GPU NVIDIA..."
if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "CẢNH BÁO: Không tìm thấy nvidia-smi. Tiếp tục cài đặt nhưng cần GPU NVIDIA hỗ trợ BF16 để train." >&2
else
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
fi

echo "[2/6] Tạo virtualenv tại $VENV_DIR..."
if [[ ! -x "$VENV_DIR/bin/python" ]]; then
    "$PYTHON_BIN" -m venv "$VENV_DIR"
fi
VENV_PY="$VENV_DIR/bin/python"
"$VENV_PY" -m pip install --upgrade pip setuptools wheel

echo "[3/6] Cài đặt PyTorch CUDA ($CUDA_TAG)..."
if ! "$VENV_PY" -c "import torch; assert torch.version.cuda is not None" >/dev/null 2>&1; then
    "$VENV_PY" -m pip install \
        --index-url "https://download.pytorch.org/whl/${CUDA_TAG}" \
        "torch==${TORCH_VERSION}" "torchvision==${TORCHVISION_VERSION}"
fi
"$VENV_PY" -c "import torch; print('PyTorch:', torch.__version__, 'CUDA:', torch.version.cuda, 'BF16:', torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False)"

echo "[4/6] Clone FASHN VTON 1.5 ở commit ghim $FASHN_REV..."
if [[ ! -d "$FASHN_SRC/.git" ]]; then
    git init "$FASHN_SRC"
fi
if ! git -C "$FASHN_SRC" rev-parse --verify HEAD >/dev/null 2>&1; then
    git -C "$FASHN_SRC" fetch --depth 1 "$FASHN_REPO" "$FASHN_REV"
    git -C "$FASHN_SRC" -c core.autocrlf=false checkout --detach FETCH_HEAD
fi
ACTUAL_REV="$(git -C "$FASHN_SRC" rev-parse HEAD)"
if [[ "$ACTUAL_REV" != "$FASHN_REV" ]]; then
    echo "LỖI: FASHN source ở $ACTUAL_REV, yêu cầu $FASHN_REV. Hãy dùng VENV_DIR mới." >&2
    exit 1
fi

if [[ "$PARSER_FREE" == "1" ]]; then
    echo "[4b/6] Áp dụng bản vá parser-free..."
    NORMALIZED_PATCH="$FASHN_SRC/.git/mori-vton.patch"
    tr -d '\r' < "$PATCH_FILE" > "$NORMALIZED_PATCH"
    if ! git -C "$FASHN_SRC" apply --reverse --check "$NORMALIZED_PATCH" >/dev/null 2>&1; then
        git -C "$FASHN_SRC" apply "$NORMALIZED_PATCH"
    fi
fi

echo "[5/6] Cài đặt fashn-vton, requirements-train.txt và gói mori-vton..."
"$VENV_PY" -m pip install "$FASHN_SRC"
"$VENV_PY" -m pip install -r "$REPO_ROOT/requirements-train.txt"
"$VENV_PY" -m pip install -e "$REPO_ROOT" --no-deps

# Bảo đảm PyTorch vẫn là bản CUDA sau khi cài phụ thuộc
"$VENV_PY" -c "import torch; assert torch.version.cuda is not None, 'PyTorch bị ghi đè sang CPU!'"
if [[ "$PARSER_FREE" == "1" ]]; then
    "$VENV_PY" -c "from importlib.metadata import version; from importlib.util import find_spec; assert version('fashn-vton') == '1.5.0+mori.1'; assert find_spec('fashn_human_parser') is None"
fi

echo "[6/6] Tải trọng số về $WEIGHTS_DIR..."
if [[ "$SKIP_WEIGHTS" != "1" ]]; then
    mkdir -p "$WEIGHTS_DIR"
    DL_ARGS=("$FASHN_SRC/scripts/download_weights.py" "--weights-dir" "$WEIGHTS_DIR")
    if [[ "$PARSER_FREE" == "1" ]]; then
        DL_ARGS+=("--skip-human-parser")
    fi
    "$VENV_PY" "${DL_ARGS[@]}"
fi

echo "=== Kiểm tra môi trường GPU hoàn tất ==="
"$VENV_PY" -c "
import accelerate, peft, safetensors, torch, fashn_vton, mori_vton
print('fashn_vton:', fashn_vton.__version__)
print('mori_vton:', mori_vton.__version__)
print('torch:', torch.__version__, 'cuda_available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('gpu:', torch.cuda.get_device_name(0), 'bf16_supported:', torch.cuda.is_bf16_supported())
print('accelerate:', accelerate.__version__, 'peft:', peft.__version__, 'safetensors:', safetensors.__version__)
"
