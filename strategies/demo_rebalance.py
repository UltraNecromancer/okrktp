# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
﻿"""示例: 目标比例组合 + 每月定投 + 季度再平衡.

股50% + 黄金30% + 场外基金20%, 权重偏离超5个百分点才调仓.
再平衡日会接管整个组合(含存量持仓与新入金)调回目标比例.
"""
from datetime import date

from dcalab.core.asset import cn_etf, offshore_fund
from dcalab.strategy.base import FreqSpec
from dcalab.strategy.templates import RebalanceStrategy

strategy = RebalanceStrategy(
    assets={
        "513500": cn_etf("513500", "标普500ETF"),
        "518880": cn_etf("518880", "黄金ETF"),
        "110022": offshore_fund("110022", "易方达消费行业"),
    },
    targets={"513500": 0.5, "518880": 0.3, "110022": 0.2},
    amount=10_000.0,
    start=date(2021, 1, 1),
    end=date(2025, 12, 31),
    invest_freq=FreqSpec("M", 0),
    rebalance_freq=FreqSpec("Q", 0),
    threshold=0.05,
)
