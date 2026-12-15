# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
﻿"""策略基类: 子类实现 on_bar / cashflow_on 等钩子."""
from __future__ import annotations

from datetime import date
from typing import TYPE_CHECKING

from dcalab.core.asset import Asset

if TYPE_CHECKING:  # 仅类型标注, 避免与engine的循环导入
    from dcalab.engine.engine import BacktestEngine

MONTH_DAYS = 0  # 哨兵: 每月首个策略日


def month_days(day: int = 0) -> "FreqSpec":
    """每月第 day 个日历日(0=每月第一个策略日)."""
    return FreqSpec("M", day)


def week_days() -> "FreqSpec":
    return FreqSpec("W", 0)


def day_days() -> "FreqSpec":
    """每个策略日(=每个交易日)触发, 用于每日定投."""
    return FreqSpec("D", 0)


class FreqSpec:
    """简易频率: D=每个策略日, W=每周首个策略日, M=每月首个,
    Q=每季首个, Y=每年首个(均基于已见过的策略日序列判断)."""

    _UNITS = {"D", "W", "M", "Q", "Y"}

    def __init__(self, unit: str, day: int) -> None:
        if unit not in self._UNITS:
            raise ValueError(f"非法频率单位: {unit!r}, 可选 {sorted(self._UNITS)}")
        self.unit = unit
        self.day = day

    def is_due(self, today: date, history_dates: list[date]) -> bool:
        """判断今天是否为周期内第一个策略日(基于已见过的策略日序列)."""
        prev = history_dates[-1] if history_dates else None
        if self.unit == "D":
            return prev is None or prev != today
        if self.unit == "W":
            if prev is None:
                return True
            return prev.isocalendar()[:2] != today.isocalendar()[:2]
        if self.unit == "M":
            return prev is None or (prev.year, prev.month) != (today.year, today.month)
        if self.unit == "Q":
            return prev is None or (prev.year, (prev.month - 1) // 3) != (today.year, (today.month - 1) // 3)
        if self.unit == "Y":
            return prev is None or prev.year != today.year
        return False


class Strategy:
    """策略基类.

    子类需要:
    - 在 __init__ 里定义 self.universe: dict[symbol, Asset]
    - 实现 on_bar(ctx) 决策; 通过 ctx.buy/ctx.sell 下单

    可选:
    - cashflow_on(dt): 返回当日入金(>0)/出金(<0), CNY. 定投策略配合
      investment_freq 使用更简单: 定义 monthly_investment, 引擎每月首日自动入金.
    """

    start: date
    end: date
    lookback_days: int = 365        # 预热数据天数(供策略窗口使用)

    def __init__(self) -> None:
        self.universe: dict[str, Asset] = {}
        self._engine: BacktestEngine | None = None
        self._seen_dates: list[date] = []

    def bind(self, engine: BacktestEngine) -> None:
        self._engine = engine

    # ---- 钩子 ----------------------------------------------------------------

    def on_start(self) -> None:  # pragma: no cover
        """回测开始前调用(一次性)."""

    def on_bar(self, ctx) -> None:  # pragma: no cover
        """每个策略日调用; ctx 见 engine.BarContext."""

    def on_finish(self) -> None:  # pragma: no cover
        """回测结束后调用(一次性)."""

    # ---- 现金流 ----------------------------------------------------------------

    #: 定投频率(FreqSpec); None 表示不自动入金
    investment_freq: "FreqSpec | None" = None
    #: 每期定投金额(CNY)
    monthly_investment: float = 0.0

    def cashflow_on(self, dt: date) -> float:
        """默认实现: 按定投频率自动入金; 子类可覆盖实现更复杂现金流."""
        if self.investment_freq is None or self.monthly_investment <= 0:
            return 0.0
        return self.monthly_investment if self.investment_freq.is_due(dt, self._seen_dates) else 0.0

    def note_date(self, dt: date) -> None:
        """引擎在每个策略日估值后调用, 记录已处理日期(供频率判断)."""
        self._seen_dates.append(dt)
