# 中文说明
# 随本项目分发的 PatchTST 参考实现。
#
# 来源：https://github.com/yuqinie98/PatchTST（MIT 许可证）
# RevIN 来源：https://github.com/ts-kim/RevIN（MIT 许可证）
#
# 代码照录自论文作者的代码仓库，仅作了以下调整：
#   - 将导入路径改为此子包内的相对导入路径。
#   - 未更改任何功能。
#
# PatchTST 论文：
#   Nie, Nguyen, Sinthong, Kalagnanam (2023), *一条时间序列抵得上 64 个词：使用 Transformer 进行长期预测（A Time Series is Worth 64 Words:
#   Long-term Forecasting with Transformers）*, ICLR 2023.
#
# RevIN 论文：
#   Kim, Kim, Tae, Park, Choi, Choo (2022), *可逆实例归一化：在分布偏移下准确预测时间序列（Reversible Instance Normalization
#   for Accurate Time-Series Forecasting against Distribution Shift）*, ICLR 2022.
"""Vendored PatchTST reference implementation.

Source: https://github.com/yuqinie98/PatchTST (MIT License)
RevIN source: https://github.com/ts-kim/RevIN (MIT License)

Code is preserved verbatim from the paper authors' repositories except for:
  - Import paths rewritten to relative imports within this subpackage.
  - No functional changes.

PatchTST paper:
  Nie, Nguyen, Sinthong, Kalagnanam (2023), *A Time Series is Worth 64 Words:
  Long-term Forecasting with Transformers*, ICLR 2023.

RevIN paper:
  Kim, Kim, Tae, Park, Choi, Choo (2022), *Reversible Instance Normalization
  for Accurate Time-Series Forecasting against Distribution Shift*, ICLR 2022.
"""

from case_studies.config.patchtst._reference.backbone import PatchTST_backbone

__all__ = ["PatchTST_backbone"]
