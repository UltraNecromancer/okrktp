# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
﻿"""多市场交易日历与价格对齐.

问题: 港美股/ETF/A股日历不同, crypto 7×24, 场外基金按净值日.
解法: 策略日历 = 所有标的交易日 *并集*; 每个策略日, 各标的价格按
as-of 规则取"当日或之前最近一个收盘价"(休市沿用最近价).
"""
from __future__ import annotations

from datetime import date

import pandas as pd

from dcalab.data.price_frame import PriceFrame


def union_calendar(frames: dict[str, PriceFrame], start: date, end: date) -> pd.DatetimeIndex:
    """所有标的有效交易日并集, 截断到 [start, end]."""
    index = pd.DatetimeIndex([])
    for pf in frames.values():
        index = index.union(pf.frame.index)
    return index[index >= pd.Timestamp(start)].intersection(
        index[index <= pd.Timestamp(end)]
    )


def aligned_close_series(frames: dict[str, PriceFrame], calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """构造 symbol x date 的收盘价矩阵: 按日历 as-of forward-fill.

    每个标的只在其自身交易日"刷新"价格, 其余日期沿用最近价;
    日历之前的早期历史价格若某标的尚无数据则为 NaN(策略初始期不估值该标的).
    """
    if not frames:
        return pd.DataFrame(index=calendar)
    closes = {sym: pf.frame["close"] for sym, pf in frames.items()}
    wide = pd.DataFrame(closes)
    # reindex + ffill: 把每列扩展到策略日历并前向填充
    wide = wide.reindex(wide.index.union(calendar)).sort_index()
    wide = wide.ffill()
    wide = wide.loc[calendar]
    return wide


def aligned_fx_series(fx_frames: dict[str, pd.DataFrame], calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """汇率矩阵(币种->CNY), 同样 as-of 前向填充; CNY 恒为 1.0."""
    rates = {"CNY": pd.Series(1.0, index=calendar)}
    for cur, df in fx_frames.items():
        if len(df) == 0:
            continue
        rates[cur] = df["rate"]
    wide = pd.DataFrame(rates).reindex(wide_index_union(rates, calendar)).sort_index()
    wide["CNY"] = 1.0
    wide = wide.ffill().loc[calendar]
    return wide


def wide_index_union(rates: dict[str, pd.Series], calendar: pd.DatetimeIndex) -> pd.DatetimeIndex:
    index = calendar
    for s in rates.values():
        index = index.union(s.index)
    return index
