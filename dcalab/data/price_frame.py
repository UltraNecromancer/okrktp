# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""统一的行情数据规范.

数据层所有来源最终都产出 `PriceFrame`:
以日期为索引的 DataFrame, 统一列名 (open, high, low, close),
场外基金的净值也映射到 close 列, 引擎不区分来源.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd

REQUIRED_COLUMNS = ["close"]


@dataclass
class PriceFrame:
    """一个标的在一段日期区间内的日线/净值数据."""

    symbol: str
    frame: pd.DataFrame        # index=DatetimeIndex(升序), columns 至少含 close
    source: str = "unknown"

    def __post_init__(self) -> None:
        if not isinstance(self.frame.index, pd.DatetimeIndex):
            raise ValueError(f"{self.symbol}: index 必须是 DatetimeIndex")
        missing = [c for c in REQUIRED_COLUMNS if c not in self.frame.columns]
        if missing:
            raise ValueError(f"{self.symbol}: 缺少列 {missing}")
        if not self.frame.index.is_monotonic_increasing:
            self.frame = self.frame.sort_index()

    def slice(self, start: date, end: date) -> pd.DataFrame:
        return self.frame.loc[pd.Timestamp(start):pd.Timestamp(end)]

    def last_price_on_or_before(self, day: date) -> float | None:
        """该日或之前的最近收盘价(停牌/休市沿用最近价)."""
        ts = pd.Timestamp(day)
        sub = self.frame.loc[:ts, "close"]
        if len(sub) == 0:
            return None
        return float(sub.iloc[-1])
