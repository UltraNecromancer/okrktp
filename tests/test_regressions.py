"""回归测试: 2026-11 审查发现的缺陷修复覆盖.

- HK 列名映射("最高"->"high")
- _load_fx 缓存尾部陈旧时增量补拉
- 首个策略日可见预热期 history
- FreqSpec Q/Y 判断与非法单位校验
- _day_after 对 Timestamp 的健壮性
"""
from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from dcalab.core.asset import Currency, us_stock
from dcalab.data.cache import PriceCache
from dcalab.data.source import DataSource
from dcalab.engine.engine import BacktestEngine, _day_after
from dcalab.strategy.base import FreqSpec, day_days
from dcalab.strategy.templates import DCAStrategy
from tests.conftest import StaticSource, business_days


# ---- 1. 港股列名映射 ---------------------------------------------------------

class _FakeAK:
    """模拟东财港股接口的中文列返回."""

    @staticmethod
    def stock_hk_hist_em(symbol, period, start_date, end_date, adjust):
        return pd.DataFrame({
            "日期": ["2024-01-02", "2024-01-03"],
            "开盘": [300.0, 302.0],
            "最高": [305.0, 306.0],
            "最低": [298.0, 301.0],
            "收盘": [302.0, 304.0],
        })


def test_hk_fetch_renames_chinese_columns():
    from dcalab.data.akshare_source import AKShareSource

    src = object.__new__(AKShareSource)  # 跳过 __init__ 的真实 akshare 导入
    src._ak = _FakeAK()

    from dcalab.core.asset import hk_stock
    pf = src.fetch(hk_stock("00700", "腾讯"), date(2024, 1, 1), date(2024, 1, 3))
    assert list(pf.frame.columns) == ["open", "high", "low", "close"]
    assert pf.frame["close"].iloc[0] == pytest.approx(302.0)


# ---- 2. _load_fx 缓存陈旧补拉 ------------------------------------------------

class _SpyFXSource(DataSource):
    name = "spy"

    def __init__(self):
        self.fx_calls: list[tuple[str, date, date]] = []

    def fetch(self, asset, start, end):
        raise RuntimeError("不应触发行情拉取")

    def fetch_fx(self, currency, start, end):
        self.fx_calls.append((currency.value, start, end))
        idx = pd.date_range(start, end, freq="D")
        return pd.DataFrame({"rate": [7.3] * len(idx)}, index=idx)


def test_load_fx_refetches_when_cache_tail_is_stale(tmp_path):
    cache = PriceCache(tmp_path / "cache")
    idx = pd.date_range("2024-01-01", "2024-06-30", freq="D")
    cache.save("fx_USD", "USD", pd.DataFrame({"rate": [7.2] * len(idx)}, index=idx))

    src = _SpyFXSource()
    eng = BacktestEngine(source=src, cache=cache)
    out = eng._load_fx({Currency.USD}, date(2024, 1, 1), date(2024, 12, 31))
    fx = out["USD"]

    # 触发了增量补拉 (tail+1, end]
    assert src.fx_calls, "缓存尾部落后于 end 却未补拉"
    assert src.fx_calls[0][1] == date(2024, 7, 1)
    assert src.fx_calls[0][2] == date(2024, 12, 31)
    # 返回覆盖完整区间
    assert fx.index[0].date() == date(2024, 1, 1)
    assert fx.index[-1].date() == date(2024, 12, 31)
    # 合并后的缓存尾部已更新
    cached = cache.load("fx_USD", "USD")
    assert cached.index[-1].date() == date(2024, 12, 31)


def test_load_fx_hits_cache_when_fresh(tmp_path):
    cache = PriceCache(tmp_path / "cache")
    idx = pd.date_range("2023-01-01", "2024-12-31", freq="D")
    cache.save("fx_USD", "USD", pd.DataFrame({"rate": [7.2] * len(idx)}, index=idx))

    src = _SpyFXSource()
    eng = BacktestEngine(source=src, cache=cache)
    out = eng._load_fx({Currency.USD}, date(2024, 1, 1), date(2024, 12, 31))
    fx = out["USD"]
    assert not src.fx_calls
    assert len(fx) == 366  # 2024闰年


# ---- 3. 首个策略日可见预热 history ------------------------------------------

def test_first_day_history_contains_warmup(tmp_path):
    asset_us = us_stock("105.QQQ", round_lot=0.0001)
    src = StaticSource()
    days = business_days(date(2023, 1, 2), date(2024, 1, 5))
    closes, p = [], 100.0
    for _ in days:
        p *= 1.001
        closes.append(round(p, 4))
    src.add_prices("105.QQQ", days, closes)

    seen: dict[date, int] = {}

    class Probe(DCAStrategy):
        def on_bar(self, ctx):
            seen[ctx.dt] = len(ctx.history)

    strat = Probe(
        assets={"105.QQQ": asset_us}, targets={"105.QQQ": 1.0}, amount=100.0,
        start=date(2024, 1, 2), end=date(2024, 1, 5), freq=day_days(),
    )
    BacktestEngine(source=src, strategy=strat).run()

    # 首个策略日: 应能看到全部预热期(2023全年约260个交易日), 且不含当日
    first = date(2024, 1, 2)
    assert seen[first] > 200
    # 逐日递增
    ordered = sorted(seen)
    for prev, cur in zip(ordered, ordered[1:]):
        assert seen[cur] == seen[prev] + 1


# ---- 4. FreqSpec Q/Y 与非法单位 ---------------------------------------------

def test_freqspec_quarterly():
    f = FreqSpec("Q", 0)
    assert f.is_due(date(2024, 1, 2), [])
    assert f.is_due(date(2024, 4, 1), [date(2024, 3, 28)])
    assert not f.is_due(date(2024, 3, 28), [date(2024, 3, 27)])
    assert not f.is_due(date(2024, 5, 2), [date(2024, 4, 30)])  # 同一季度


def test_freqspec_yearly():
    f = FreqSpec("Y", 0)
    assert f.is_due(date(2024, 1, 2), [])
    assert f.is_due(date(2025, 1, 2), [date(2024, 12, 31)])
    assert not f.is_due(date(2024, 11, 5), [date(2024, 11, 4)])


def test_freqspec_invalid_unit_raises():
    with pytest.raises(ValueError):
        FreqSpec("X", 0)
    with pytest.raises(ValueError):
        FreqSpec("monthly", 0)


# ---- 5. _day_after 健壮性 ----------------------------------------------------

def test_day_after_accepts_date_and_timestamp():
    assert _day_after(date(2024, 1, 1)) == date(2024, 1, 2)
    assert _day_after(pd.Timestamp("2024-01-01")) == date(2024, 1, 2)
