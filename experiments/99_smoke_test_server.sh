#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source "experiments/env_cn.sh"

# ---------------------------------------------------------------------------
# 服务器端端到端烟雾测试（Qwen2-VL 不参与，仅测 GroundingDINO + CLIP 管线）。
#
# 用法：
#   bash experiments/99_smoke_test_server.sh
#   LIMIT=20 bash experiments/99_smoke_test_server.sh   # 改小样本数
#
# 目的：用很小的样本数（默认 8 条）跑通 00->01->02(全部模式)->03->04，
# 每一步都做基本断言（文件存在、行数>0、必需字段齐全），
# 快速暴露环境/依赖/模型加载问题，再放心跑 100~500 条正式 subset。
# ---------------------------------------------------------------------------

LIMIT=${LIMIT:-8}
SMOKE_DIR="data/outputs/_smoke"
SUBSET="data/processed/refcoco_subset_smoke.jsonl"
mkdir -p "$SMOKE_DIR"

log() { echo -e "\n\033[1;36m[SMOKE] $*\033[0m"; }
fail() { echo -e "\033[1;31m[SMOKE FAIL] $*\033[0m" >&2; exit 1; }

assert_jsonl_nonempty() {
  local path="$1"
  [[ -s "$path" ]] || fail "$path 不存在或为空"
  local n
  n=$(python -c "
import json
n = 0
with open('$path', encoding='utf-8') as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        json.loads(line)
        n += 1
print(n)
")
  [[ "$n" -gt 0 ]] || fail "$path 没有有效 jsonl 行"
  echo "  -> $path: $n 行 OK"
}

assert_fields_present() {
  # $1=path  $2...=必需字段名
  local path="$1"; shift
  python -c "
import json, sys
required = sys.argv[1:]
with open('$path', encoding='utf-8') as f:
    row = json.loads(f.readline())
missing = [k for k in required if k not in row]
if missing:
    print(f'{missing} 缺失于 {row.keys()}')
    sys.exit(1)
" "$@" || fail "$path 缺少必需字段: $*"
  echo "  -> $path 字段检查 OK: $*"
}

log "环境检查：Python / torch / CUDA / transformers 版本"
python -c "
import sys
print('python:', sys.version.split()[0])
try:
    import torch
    print('torch:', torch.__version__)
    print('cuda available:', torch.cuda.is_available())
    if torch.cuda.is_available():
        print('device:', torch.cuda.get_device_name(0))
        print('device capability:', torch.cuda.get_device_capability(0))
        free, total = torch.cuda.mem_get_info()
        print(f'GPU mem free/total (GB): {free/1e9:.1f}/{total/1e9:.1f}')
except Exception as e:
    print('[WARN] torch import 失败:', e)
try:
    import transformers
    print('transformers:', transformers.__version__)
except Exception as e:
    print('[WARN] transformers import 失败:', e)
"

log "Step 0/5: 准备极小 subset（LIMIT=$LIMIT）"
python -m scripts.prepare_refcoco_subset \
  --config configs/default.yaml \
  --limit "$LIMIT" \
  --output "$SUBSET"
assert_jsonl_nonempty "$SUBSET"
assert_fields_present "$SUBSET" id image_path expression gt_bbox_xyxy width height split

log "Step 1/5: GroundingDINO baseline (full expression)"
BASELINE_OUT="$SMOKE_DIR/baseline_full_expr_predictions.jsonl"
python -m scripts.run_grounding_baseline \
  --config configs/default.yaml \
  --input "$SUBSET" \
  --output "$BASELINE_OUT"
assert_jsonl_nonempty "$BASELINE_OUT"
assert_fields_present "$BASELINE_OUT" pred_bbox_xyxy iou "correct@0.5" method candidate_recall@5

log "Step 2/5: CLIP rerank — 默认 (head_noun + combined, w_spatial=0)"
RERANK_DEFAULT="$SMOKE_DIR/rerank_default.jsonl"
python -m scripts.run_clip_rerank \
  --config configs/default.yaml \
  --input "$SUBSET" \
  --output "$RERANK_DEFAULT"
assert_jsonl_nonempty "$RERANK_DEFAULT"
assert_fields_present "$RERANK_DEFAULT" pred_bbox_xyxy iou method extracted_head_noun candidate_recall@5 weights

log "Step 2b/5: CLIP rerank — candidate_source=union, rerank_mode=all（含消融）"
RERANK_ALL="$SMOKE_DIR/rerank_union_all.jsonl"
python -m scripts.run_clip_rerank \
  --config configs/default.yaml \
  --input "$SUBSET" \
  --output "$RERANK_ALL" \
  --candidate_source union \
  --rerank_mode all
assert_jsonl_nonempty "$RERANK_ALL"
python -c "
import json
methods = set()
with open('$RERANK_ALL', encoding='utf-8') as f:
    for line in f:
        methods.add(json.loads(line)['method'])
print('  -> methods found:', sorted(methods))
assert len(methods) >= 4, f'期望至少4种消融方法，实际={methods}'
"

log "Step 2c/5: CLIP rerank — --gated 保守回退模式"
RERANK_GATED="$SMOKE_DIR/rerank_gated.jsonl"
python -m scripts.run_clip_rerank \
  --config configs/default.yaml \
  --input "$SUBSET" \
  --output "$RERANK_GATED" \
  --gated
assert_jsonl_nonempty "$RERANK_GATED"
assert_fields_present "$RERANK_GATED" gate_margin gate_used_rerank baseline_top1_iou rerank_top1_iou
[[ -s "${RERANK_GATED%.jsonl}_gated_summary.json" ]] || fail "gated summary json 未生成"
echo "  -> gated summary:"; cat "${RERANK_GATED%.jsonl}_gated_summary.json"

log "Step 2d/5: CLIP rerank — --grid_search（小网格，快速）"
RERANK_GRID="$SMOKE_DIR/rerank_grid.jsonl"
python -m scripts.run_clip_rerank \
  --config configs/default.yaml \
  --input "$SUBSET" \
  --output "$RERANK_GRID" \
  --grid_search \
  --w_detector_list 0.4 \
  --w_clip_list 0.5 0.7 \
  --w_spatial_list 0.0 0.1
assert_jsonl_nonempty "$RERANK_GRID"

log "Step 3/5: 汇总评估表 + breakdown"
python -m scripts.evaluate_grounding \
  --predictions "$BASELINE_OUT" "$RERANK_DEFAULT" "$RERANK_ALL"
python -m scripts.analyze_breakdown \
  --predictions "$RERANK_DEFAULT" \
  --output "$SMOKE_DIR/breakdown.json"
# 注意：breakdown.json 是 pretty-printed 多行 JSON（不是 jsonl），不能用
# assert_jsonl_nonempty（逐行 json.loads 会在第一行 "{" 处失败），只做存在性校验。
[[ -s "$SMOKE_DIR/breakdown.json" ]] || fail "breakdown.json 未生成"
python -c "import json; json.load(open('$SMOKE_DIR/breakdown.json', encoding='utf-8'))" || fail "breakdown.json 不是合法 JSON"
echo "  -> $SMOKE_DIR/breakdown.json 合法 JSON OK"


log "Step 4/5: 可视化样例（少量）"
VIS_DIR="$SMOKE_DIR/vis"
python -m scripts.visualize_predictions \
  --predictions "$RERANK_DEFAULT" \
  --output_dir "$VIS_DIR" \
  --num 4
n_imgs=$(find "$VIS_DIR" -type f \( -name '*.png' -o -name '*.jpg' \) 2>/dev/null | wc -l | tr -d ' ')
[[ "$n_imgs" -gt 0 ]] || fail "$VIS_DIR 下没有生成可视化图片"
echo "  -> $VIS_DIR 下生成 $n_imgs 张图片"

log "Step 5/5: 空检测 / 越界 bbox 安全性回归检查"
python -c "
from src.utils import clip_bbox_xyxy
from src.metrics import bbox_iou_xyxy, candidate_recall
# 越界 bbox 必须被 clip 到图像范围内，不抛异常
assert clip_bbox_xyxy([-10, -10, 9999, 9999], 640, 480) == [0.0, 0.0, 640.0, 480.0]
assert clip_bbox_xyxy(None, 640, 480) is None
# 空候选列表不应 crash
assert candidate_recall([], [0, 0, 10, 10]) == 0.0
assert bbox_iou_xyxy(None, [0,0,1,1]) == 0.0
print('  -> 安全性检查全部通过')
"

echo -e "\n\033[1;32m[SMOKE] 全部步骤通过。中间产物保存在 $SMOKE_DIR，可直接删除。\033[0m"
echo "确认无误后，可运行正式流程（LIMIT=100~500）："
echo "  bash experiments/00_prepare_subset.sh"
echo "  bash experiments/01_run_baseline.sh"
echo "  bash experiments/02_run_rerank.sh"
echo "  bash experiments/03_eval.sh"
echo "  bash experiments/04_visualize_examples.sh"
