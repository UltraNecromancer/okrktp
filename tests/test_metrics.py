# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
﻿"""指标验证: 用手工可核算的已知值."""
from __future__ import annotations

from datetime import date

import pandas as pd

from dcalab.analytics.metrics import (
    annualized_return_twr,
    daily_twr_returns,
    max_drawdown,
    sharpe_ratio,
    xirr,
)


def test_xirr_single_flow_one_year():
    # 投入100, 一年后价值110 => XIRR = 10%
    r = xirr([(date(2024, 1, 1), 100.0)], 110.0, date(2025, 1, 1))
    # 2024为闰年366天, "一年"后复利口径略低于10%属正常, 放宽到0.05%
    assert r is not None and abs(r - 0.10) < 5e-4


def test_xirr_two_flows():
    # 2024-01-01投100, 2025-01-01再投100, 2026-01-01市值231
    # 每笔各赚10%: 100*1.1 + 100*1.1*?... 直接算: 满足 r=10%:
    # -100 - 100/1.1^1 + 231/1.1^2 = -100 - 90.909 + 190.909 = 0
    r = xirr([(date(2024, 1, 1), 100.0), (date(2025, 1, 1), 100.0)], 231.0, date(2026, 1, 1))
    assert r is not None and abs(r - 0.10) < 1e-3


def test_xirr_loss():
    r = xirr([(date(2024, 1, 1), 100.0)], 80.0, date(2025, 1, 1))
    assert r is not None and r < 0


def test_max_drawdown_simple():
    idx = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"])
    eq = pd.Series([100.0, 120.0, 90.0, 110.0], index=idx)
    mdd, trough, peak = max_drawdown(eq)
    # 从120跌到90: -25%
    assert abs(mdd - (-0.25)) < 1e-9
    assert peak == date(2024, 1, 2)
    assert trough == date(2024, 1, 3)


def test_max_drawdown_no_drawdown():
    idx = pd.to_datetime(["2024-01-01", "2024-01-02"])
    eq = pd.Series([100.0, 101.0], index=idx)
    mdd, _, _ = max_drawdown(eq)
    assert mdd == 0.0


def test_twr_removes_cashflow_effect():
    # 第1天市值100; 第2天入金50后市值165 -> 真实收益 (165-50)/100-1 = 15%
    idx = pd.to_datetime(["2024-01-01", "2024-01-02"])
    eq = pd.Series([100.0, 165.0], index=idx)
    flows = pd.DataFrame({"date": [date(2024, 1, 2)], "amount": [50.0]})
    r = daily_twr_returns(eq, flows)
    assert abs(r.iloc[-1] - 0.15) < 1e-9


def test_annualized_return_twr_one_year():
    idx = pd.to_datetime(["2024-01-01", "2025-01-01"])
    r = pd.Series([0.0, 0.10], index=idx)
    # 总收益10%, 期间366天(闰年), 年化≈10%(365/366外推, 略低)
    ann = annualized_return_twr(r)
    assert abs(ann - 0.10) < 5e-4


def test_sharpe_zero_vol():
    idx = pd.to_datetime(["2024-01-01", "2024-01-02"])
    r = pd.Series([0.01, 0.01], index=idx)
    assert sharpe_ratio(r) == 0.0  # 波动率为0无法定义, 返回0
