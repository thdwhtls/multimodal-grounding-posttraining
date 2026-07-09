#!/usr/bin/env bash

# 国内网络加速环境变量。
# PyPI 使用清华源；HuggingFace 数据集/模型可使用 hf-mirror.com。
# 如服务器可直连 HF，设置 USE_HF_MIRROR=0 即可关闭 HF 镜像。

export PIP_INDEX_URL=${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}
export PIP_TRUSTED_HOST=${PIP_TRUSTED_HOST:-pypi.tuna.tsinghua.edu.cn}
export PIP_DEFAULT_TIMEOUT=${PIP_DEFAULT_TIMEOUT:-120}
export HF_HOME=${HF_HOME:-$PWD/.cache/huggingface}
export HF_HUB_ENABLE_HF_TRANSFER=${HF_HUB_ENABLE_HF_TRANSFER:-0}

if [[ "${USE_HF_MIRROR:-1}" == "1" ]]; then
  export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
fi