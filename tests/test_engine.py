# free signals: https://194-242-56-10.sslip.io/m/gh
﻿"""端到端引擎测试: 合成数据, 验证定注入金/成交/估值/缓存."""
from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from dcalab.core.asset import cn_etf
from dcalab.data.cache import PriceCache
from dcalab.engine.engine import BacktestEngine
from dcalab.strategy.base import FreqSpec
from dcalab.strategy.templates import DCAStrategy, RebalanceStrategy
from tests.conftest import StaticSource, business_days


def _flat_source(symbol="510300", price=4.0, start=date(2024, 1, 1), end=date(2024, 12, 31)):
    src = StaticSource()
    days = business_days(start, end)
    src.add_prices(symbol, days, [price] * len(days))
    return src, days


class TestDCAEndToEnd:
    def test_monthly_dca_twelve_months(self, tmp_path):
        """每月首个策略日入金1000, 全年应入金12次, 市值=12*1000(价格不涨)."""
        etf = cn_etf("510300")
        src, days = _flat_source()
        cache = PriceCache(tmp_path / "cache")
        strat = DCAStrategy(
            assets={"510300": etf}, targets={"510300": 1.0},
            amount=1_000.0, start=date(2024, 1, 1), end=date(2024, 12, 31),
        )
        engine = BacktestEngine(source=src, cache=cache, initial_cash=0.0, strategy=strat)
        result = engine.run()

        # 12次入金 + 成交
        assert len(result.cashflows) == 12
        assert result.portfolio.total_deposits == pytest.approx(12_000.0)
        # 价格不涨: 期末市值 ≈ 12000 - 总费用
        final_mv = float(result.equity_curve.iloc[-1])
        assert final_mv < 12_000.0
        assert final_mv > 11_800.0  # 费用万1+万5*12期影响很小
        # 每月都有成交
        assert len(result.trades) == 12

    def test_cache_second_run_no_fetch(self, tmp_path):
        """缓存生效: 第二次运行不再走数据源的fetch."""
        etf = cn_etf("510300")
        src, _ = _flat_source()
        cache = PriceCache(tmp_path / "cache")
        strat = DCAStrategy(
            assets={"510300": etf}, targets={"510300": 1.0},
            amount=500.0, start=date(2024, 1, 1), end=date(2024, 6, 28),
        )
        engine = BacktestEngine(source=src, cache=cache, strategy=strat)
        engine.run()
        n_first = len(src.fetch_calls)
        assert n_first == 1

        # 新数据源实例(模拟重启), 同一缓存; end取周五(数据源最后一交易日), 缓存已完整覆盖
        src2, _ = _flat_source()
        cache2 = PriceCache(tmp_path / "cache")
        strat2 = DCAStrategy(
            assets={"510300": etf}, targets={"510300": 1.0},
            amount=500.0, start=date(2024, 1, 1), end=date(2024, 6, 28),
        )
        engine2 = BacktestEngine(source=src2, cache=cache2, strategy=strat2)
        engine2.run()
        assert len(src2.fetch_calls) == 0  # 全部读缓存, 无增量补拉


class TestRebalanceEndToEnd:
    def test_two_assets_rebalance_quarterly(self, tmp_path):
        """两资产一涨一跌, 季度再平衡应卖出涨的买入跌的.

        每月±5%漂移(保证超配幅度超过整手取整与现金沉淀的影响),
        定投金额每期2万, 保证ETF 100股整手规则下每期都能成交.
        """
        a1 = cn_etf("UP")    # 每月+5%
        a2 = cn_etf("DOWN")  # 每月-5%
        src = StaticSource()
        days = business_days(date(2024, 1, 1), date(2024, 12, 31))
        closes_up, closes_down = [], []
        p_up, p_down = 10.0, 10.0
        last_month = None
        for d in days:
            if last_month is not None and d.month != last_month:
                p_up *= 1.05
                p_down *= 0.95
            last_month = d.month
            closes_up.append(round(p_up, 4))
            closes_down.append(round(p_down, 4))
        src.add_prices("UP", days, closes_up)
        src.add_prices("DOWN", days, closes_down)

        strat = RebalanceStrategy(
            assets={"UP": a1, "DOWN": a2}, targets={"UP": 0.5, "DOWN": 0.5},
            amount=20_000.0, start=date(2024, 1, 1), end=date(2024, 12, 31),
            invest_freq=FreqSpec("M", 0),
            rebalance_freq=FreqSpec("Q", 0),   # 季度再平衡(一年期测试验证Y触发不到)
            threshold=0.01,
        )
        engine = BacktestEngine(source=src, cache=PriceCache(tmp_path / "c"), strategy=strat)
        result = engine.run()

        sells = result.trades[(result.trades["symbol"] == "UP") & (result.trades["side"] == "SELL")]
        buys_down = result.trades[(result.trades["symbol"] == "DOWN")
                                  & (result.trades["side"] == "BUY")]
        # 再平衡的经济效果: 低配DOWN被多买; UP持续上涨超配必被卖出
        assert len(buys_down) > 0
        assert len(sells) > 0
        # 季度再平衡日之后, 权重应从趋势偏离被拉回目标附近
        w = result.weights.iloc[-1]
        assert abs(w.get("UP", 0.0) - 0.5) < 0.1


class TestPriceAlignment:
    def test_calendar_union_cross_market(self):
        """美股日历缺中国节假日: 策略日历按并集, ETF沿最近价."""
        etf = cn_etf("510300")
        usd_days = [
            date(2024, 1, 1), date(2024, 1, 2), date(2024, 1, 3),
        ]
        src = StaticSource()
        # ETF只在1/2、1/3有数据; 1/1休市
        src.add_prices("510300", usd_days[1:], [4.0, 4.1])

        strat = DCAStrategy(
            assets={"510300": etf}, targets={"510300": 1.0},
            amount=1000.0, start=date(2024, 1, 1), end=date(2024, 1, 3),
        )
        engine = BacktestEngine(source=src, strategy=strat)
        result = engine.run()
        # 所有策略日都有估值
        assert not result.equity_curve.isna().any()
        assert len(result.equity_curve) == 2  # 只有ETF自身交易日进入日历


class TestInitialCash:
    def test_initial_cash_recorded_as_flow(self):
        """initial_cash 计入现金流(XIRR口径)."""
        etf = cn_etf("510300")
        src = StaticSource()
        days = business_days(date(2024, 1, 1), date(2024, 3, 31))
        src.add_prices("510300", days, [4.0] * len(days))
        strat = DCAStrategy(
            assets={"510300": etf}, targets={"510300": 1.0},
            amount=0.0, start=date(2024, 1, 1), end=date(2024, 3, 31),
        )
        # amount=0 -> 不自动入金, 但 initial_cash 是启动资金
        strat.monthly_investment = 0.0
        strat.investment_freq = None
        engine = BacktestEngine(source=src, initial_cash=10_000.0, strategy=strat)
        result = engine.run()
        assert result.portfolio.total_deposits == pytest.approx(10_000.0)
