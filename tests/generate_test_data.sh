#!/usr/bin/env bash
# 重新生成 ml4t/third-edition-test-data 中的 CI 测试数据集。
#
# 请从本仓库的根目录（~/ml4t/public）运行。三个步骤可以分开执行，
# 每一步也都可以单独重跑，很少需要重跑整个流程。
# 通常是因为某个数据集未通过模式校验才需要重跑。这时，
# 只需用 --dataset 运行步骤 1，再针对受影响的案例研究运行步骤 2。
#
#   步骤 1  create_test_data.py          对生产数据进行子采样 -> data/
#   步骤 2  generate_intermediates.py    运行流水线各阶段       -> intermediates/
#   步骤 3  sample_registry_for_tests.py 将生产注册表中的部分记录复制到
#                                        intermediates/<cs>/run_log/registry.db（该案例的注册库文件）
#
# 步骤 3 必不可少，但此前本脚本和
# test-data 的 README 都遗漏了这一步。有几个后期阶段的笔记本（us_firm_characteristics/08a_ipca
# 和 08_latent_factors，以及各案例研究的 model_analysis 和 strategy_analysis 阶段
# 所用的笔记本）只支持回放：它们拒绝执行拟合，只读取已登记的
# 结果。跳过步骤 3，它们就会因缓存未命中而运行失败，报错看起来像是
# 代码缺陷，而不像是缺少测试数据。
#
# 此脚本的旧版本引用了 ~/ml4t/third-edition 和
# ~/ml4t/technical_review（两者均不存在），还调用了 scripts/deploy_to_review.py
# （该脚本也不存在）。生成器现已放在公开仓库中，
# 没有可供部署的独立评审仓库。
#
# 生产数据的根目录原为 ~/ml4t/code/data，该仓库的删除日期是
# 2026-09-02。现在的根目录是 ~/Dropbox/ml4t/data，其中的数据用作只读输入，可根据
# 供应商文件重建。本仓库中 ~47 MB 的 data/ 只是目录框架，其中包含
# 加载器，不含任何完整数据集。
#
# Usage:
#   bash tests/generate_test_data.sh [TEST_DATA_DIR]  # 可传入测试数据目录
#
# Env:
#   ML4T_SOURCE_DATA   供子采样的生产数据根目录（默认值为 ~/Dropbox/ml4t/data）
#   STEPS              以逗号分隔的 1,2,3 的子集（默认执行全部步骤）
#   CASE_STUDIES       步骤 2 使用的案例研究列表，以空格分隔（默认为全部九个案例研究）
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TEST_DATA_DIR="${1:-$HOME/ml4t/test-data}"
SOURCE_DATA="${ML4T_SOURCE_DATA:-$HOME/Dropbox/ml4t/data}"
STEPS="${STEPS:-1,2,3}"

# 只有步骤 1 读取生产数据。步骤 2 和 3 使用测试数据集和
# 各案例研究的注册表，因此如果一律要求生产数据目录存在，就会妨碍常见的
# 单步重跑。
if [[ ",$STEPS," == *",1,"* && ! -d "$SOURCE_DATA" ]]; then
  echo "ERROR: production data root not found: $SOURCE_DATA" >&2
  echo "Set ML4T_SOURCE_DATA to the directory holding the full datasets." >&2
  exit 1
fi

echo "=== ML4T test-data regeneration ==="
echo "Repo:        $REPO_ROOT"
echo "Source data: $SOURCE_DATA"
echo "Output:      $TEST_DATA_DIR"
echo "Steps:       $STEPS"
echo ""

cd "$REPO_ROOT"

# MPLBACKEND=Agg is needed for headless execution.
#
# 这里没有导出 PLOTLY_RENDERER，但这并不意味着该变量未设置：
# 步骤 2 通过 run_notebook() 运行笔记本，PLOTLY_RENDERER=json
# 由该函数自行设置。这对本脚本是安全的，因为它只写出 parquet 格式的
# 中间结果。执行后的笔记本会保存到 Git 忽略的 _executed_*.ipynb 文件中，
# 随后丢弃。JSON 渲染器违反的那条规则适用于重新执行
# *已提交的*笔记本：该渲染器输出的是一整块 JSON 数据而非 image/png，因此图形
# 在 GitHub 上会显示为原始 JSON。切勿使用本脚本的步骤 2 更新
# 已提交的笔记本。
export MPLBACKEND=Agg

if [[ ",$STEPS," == *",1,"* ]]; then
  echo "=== Step 1: subsample raw data ==="
  # 使用 --clean，以免重建后留下当前规范不会生成的文件。
  # 无论是否使用该选项，清单都会根据规范重写。因此，如果省略该选项，已停用
  # 或已重命名的产物就会失去对应的清单条目，但文件仍留在磁盘上，
  # 下面的 "git add -A" 会让它再次被提交到测试数据集中。
  uv run python tests/create_test_data.py \
      --source "$SOURCE_DATA" \
      --output "$TEST_DATA_DIR/data" \
      --clean
  echo ""
fi

if [[ ",$STEPS," == *",2,"* ]]; then
  echo "=== Step 2: generate pipeline intermediates ==="
  cs_args=()
  if [[ -n "${CASE_STUDIES:-}" ]]; then
    # shellcheck disable=SC2206
    cs_args=(--case-studies ${CASE_STUDIES})
  fi
  ML4T_DATA_PATH="$TEST_DATA_DIR/data" \
  uv run python tests/generate_intermediates.py \
      --output "$TEST_DATA_DIR/intermediates" \
      "${cs_args[@]}"
  echo ""
fi

if [[ ",$STEPS," == *",3,"* ]]; then
  echo "=== Step 3: sample production registries ==="
  # 读取每个案例研究的生产注册表 run_log/registry.db，并将其中一部分记录复制到测试数据集中。
  # 对生产注册表只执行读取操作，绝不向其中写入数据。
  uv run python tests/sample_registry_for_tests.py \
      --output "$TEST_DATA_DIR/intermediates"
  echo ""
fi

echo "=== Done ==="
du -sh "$TEST_DATA_DIR/data" "$TEST_DATA_DIR/intermediates" 2>/dev/null || true
echo ""
echo "Review and commit in the test-data repo:"
echo "  cd $TEST_DATA_DIR && git status && git add -A && git commit"
