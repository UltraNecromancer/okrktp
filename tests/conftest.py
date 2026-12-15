# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
﻿"""共享测试工具: 合成数据源 + 价格构造."""
from __future__ import annotations

from datetime import date, timedelta

import pandas as pd

from dcalab.core.asset import Asset, AssetType
from dcalab.data.price_frame import PriceFrame
from dcalab.data.source import DataSource


def make_price_frame(symbol: str, dates: list[date], closes: list[float]) -> PriceFrame:
    idx = pd.DatetimeIndex(pd.to_datetime(dates))
    return PriceFrame(symbol, pd.DataFrame({"close": closes}, index=idx), "synthetic")


def business_days(start: date, end: date) -> list[date]:
    days = []
    d = start
    while d <= end:
        if d.weekday() < 5:
            days.append(d)
        d += timedelta(days=1)
    return days


class StaticSource(DataSource):
    """内存合成数据源: 提前放好各symbol的价格与汇率."""

    name = "static"

    def __init__(self, frames: dict[str, PriceFrame] | None = None,
                 fx: dict[str, pd.DataFrame] | None = None) -> None:
        self.frames = frames or {}
        self.fx = fx or {}
        self.fetch_calls: list[str] = []  # 记录调用, 验证缓存生效

    def add_prices(self, symbol: str, dates: list[date], closes: list[float]) -> None:
        self.frames[symbol] = make_price_frame(symbol, dates, closes)

    def fetch(self, asset: Asset, start: date, end: date) -> PriceFrame:
        self.fetch_calls.append(asset.symbol)
        pf = self.frames.get(asset.symbol)
        if pf is None:
            raise RuntimeError(f"静态数据源无 {asset.symbol} 数据")
        return PriceFrame(asset.symbol, pf.frame.loc[pd.Timestamp(start):pd.Timestamp(end)], self.name)

    def fetch_fx(self, currency, start: date, end: date) -> pd.DataFrame:
        df = self.fx.get(currency.value)
        if df is None:
            raise RuntimeError(f"静态数据源无 {currency.value} 汇率")
        return df.loc[pd.Timestamp(start):pd.Timestamp(end)]
