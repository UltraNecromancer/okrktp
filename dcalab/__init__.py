# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
﻿"""dcalab —— 轻量级多资产「分散投资 / 定投」回测框架.

面向低频(日级决策、周/月级调仓)的个人资产配置回测:
标的覆盖 美股 / 港股 / 数字货币 / 黄金 / 场内ETF / 场外基金,
人民币本位记账, 现金流感知的 XIRR/TWR 双口径绩效分析。

典型用法::

    from dcalab.core.asset import us_stock, cn_etf, gold
    from dcalab.strategy.templates import DCAStrategy
    from dcalab.engine.engine import BacktestEngine
    from dcalab.data.akshare_source import AKShareSource

    strategy = DCAStrategy(
        assets={"VOO": us_stock("VOO"), "GOLD": gold()},
        targets={"VOO": 0.6, "GOLD": 0.4},
        amount=10_000, start=date(2020, 1, 1), end=date(2025, 12, 31),
    )
    result = BacktestEngine(source=AKShareSource()).run(strategy=strategy)
"""

__version__ = "0.2.0"
