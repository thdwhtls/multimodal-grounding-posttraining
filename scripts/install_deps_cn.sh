#!/usr/bin/env bash
set -euo pipefail

# 国内网络推荐：清华 PyPI 镜像。
# 如果你已经有正在下载的慢速 pip 进程，先 Ctrl+C 终止，再运行本脚本。

PYPI_MIRROR=${PYPI_MIRROR:-https://pypi.tuna.tsinghua.edu.cn/simple}
TRUSTED_HOST=${TRUSTED_HOST:-pypi.tuna.tsinghua.edu.cn}

python -m pip install --upgrade pip \
  -i "$PYPI_MIRROR" \
  --trusted-host "$TRUSTED_HOST"

python -m pip install -r requirements.txt \
  -i "$PYPI_MIRROR" \
  --trusted-host "$TRUSTED_HOST" \
  --timeout 120 \
  --retries 10

echo "Dependencies installed via $PYPI_MIRROR"