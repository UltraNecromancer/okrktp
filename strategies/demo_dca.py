"""示例: 每月定投 标普500ETF(QDII) + 黄金ETF + 场外基金, 50/30/20.

数据来源(akshare 1.20.65 实测可用):
- 513500 标普500ETF(博时, 场内QDII, CNY)
- 518880 黄金ETF(华安, 场内, CNY)
- 110022 易方达消费行业(场外基金, 按累计净值申赎)

数字货币(如BTC)当前akshare无历史接口, 数据请导出CSV后用
dcalab.data.CSVSource 接入, 见 README.

运行:
  conda run -n quant python scripts/run_backtest.py --strategy strategies/demo_dca.py
"""
from datetime import date

from dcalab.core.asset import cn_etf, offshore_fund
from dcalab.strategy.templates import DCAStrategy

strategy = DCAStrategy(
    assets={
        "513500": cn_etf("513500", "标普500ETF"),
        "518880": cn_etf("518880", "黄金ETF"),
        "110022": offshore_fund("110022", "易方达消费行业"),
    },
    targets={"513500": 0.5, "518880": 0.3, "110022": 0.2},
    amount=10_000.0,                      # 每月定投1万CNY
    start=date(2021, 1, 1),
    end=date(2025, 12, 31),
)
