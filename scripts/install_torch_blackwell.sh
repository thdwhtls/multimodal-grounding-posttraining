#!/usr/bin/env bash
set -euo pipefail

# 用于 NVIDIA Blackwell 架构显卡（RTX 50 系列，如 RTX 5090 / 5090 D，计算能力 sm_120）。
#
# 现象：装了 requirements.txt 里固定的 torch==2.4.1 后，跑模型报
#   RuntimeError: CUDA error: no kernel image is available for execution on the device
# 原因：torch==2.4.1 官方 wheel 只编译到 sm_90 的 CUDA kernel，
#      不包含 sm_120（Blackwell）的 kernel，属于 PyTorch 版本过旧，不是代码逻辑问题。
#
# 修复：卸载当前 torch/torchvision，安装官方 cu128（CUDA 12.8）通道的新版 wheel。
# 参考 https://pytorch.org/get-started/locally/ 选择你驱动对应的 CUDA 版本；
# 如果 cu128 stable 还没有你需要的版本，可以改用 nightly 索引（脚本里已给出两种命令，按需取消注释）。

PYPI_MIRROR=${PYPI_MIRROR:-https://pypi.tuna.tsinghua.edu.cn/simple}
TRUSTED_HOST=${TRUSTED_HOST:-pypi.tuna.tsinghua.edu.cn}

echo "[1/3] 卸载当前不兼容的 torch/torchvision ..."
python -m pip uninstall -y torch torchvision

echo "[2/3] 安装 CUDA 12.8 (cu128) 版本的 torch/torchvision（支持 Blackwell sm_120） ..."
python -m pip install torch torchvision \
  --index-url https://download.pytorch.org/whl/cu128

# 如果上面 stable 索引里没有你需要的版本组合，改用 nightly：
# python -m pip install --pre torch torchvision \
#   --index-url https://download.pytorch.org/whl/nightly/cu128

echo "[3/3] 重新安装其余依赖（显式跳过 requirements.txt 里锁死的 torch/torchvision，避免覆盖刚装好的 cu128 版本） ..."
# 注意：不要用 `pip install -r requirements.txt`，requirements.txt 固定了 torch==2.4.1（cu121 上限 sm_90），
# 会把上一步装好的 cu128 版本覆盖回去，导致修复失效。这里只装 torch/torchvision 之外的依赖。
python -m pip install \
  transformers==4.45.2 datasets==2.21.0 "Pillow>=10.0.0,<12" "numpy>=1.24.0,<3" \
  "tqdm>=4.66.0" "PyYAML>=6.0.0" "matplotlib>=3.8.0" "opencv-python>=4.8.0" \
  -i "$PYPI_MIRROR" \
  --trusted-host "$TRUSTED_HOST" \
  --timeout 120 --retries 10


echo "验证："
python -c "import torch; print('torch', torch.__version__); print('cuda available:', torch.cuda.is_available()); print('device cap:', torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None)"
