# 中文说明
# 按各时点的证券身份计算标普 500 成分股收益率，不跨越证券身份边界。
#
# `sp500_equity_option_analytics` 也使用同一套证券身份追溯规则，并将同一组行情数据读入回测价格面板。
# 该规则位于
# `case_studies/utils/sp500_price_lineage.py`，因此只需在一处定义证券身份边界。
"""Point-in-time S&P 500 returns that respect security identity boundaries.

The lineage rule is shared with `sp500_equity_option_analytics`, which reads the
same bars into a backtest price panel; it lives in
`case_studies/utils/sp500_price_lineage.py` so the boundary is defined once.
"""

from __future__ import annotations

from case_studies.utils.sp500_price_lineage import (
    reconcile_underlying_log_returns,
    validate_reconciled_returns,
)

__all__ = ["reconcile_underlying_log_returns", "validate_reconciled_returns"]
