"""回测引擎: 逐策略日推进的事件循环.

每个策略日的处理顺序:
1.  cashflow 调度: 定投日入金 / 出金(策略在 on_investment_day 中声明金额)
2.  现金注入完成后, 调用 strategy.on_bar(dt, ctx) —— 策略看当日收盘数据决策
3.  订单按序撮合(以当日收盘价), 落账
4.  估值: 记录当日组合市值(closed-market 资产沿用最近价)

策略在 on_bar 里通过 ctx 下单 / 查询持仓 / 查询历史窗口.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date

import pandas as pd

from dcalab.core.asset import Asset, Currency
from dcalab.core.order import Order, Side
from dcalab.core.portfolio import Portfolio
from dcalab.data.cache import PriceCache
from dcalab.data.price_frame import PriceFrame
from dcalab.data.source import DataSource
from dcalab.engine.broker import Broker
from dcalab.strategy.base import Strategy
from dcalab.utils.calendar import aligned_close_series, aligned_fx_series, union_calendar

logger = logging.getLogger(__name__)


def _day_after(d: date) -> date:
    if isinstance(d, pd.Timestamp):
        d = d.date()
    return date.fromordinal(d.toordinal() + 1)


def _day_before(d: date) -> date:
    if isinstance(d, pd.Timestamp):
        d = d.date()
    return date.fromordinal(d.toordinal() - 1)


@dataclass
class BarContext:
    """策略可见的当日上下文(只读行情 + 下单接口)."""

    dt: date
    portfolio: Portfolio
    prices: dict[str, float]                     # symbol -> 当日有效收盘价(币种本位)
    fx: dict[str, float]                         # 币种 -> CNY
    history: pd.DataFrame                        # 对齐后的收盘价窗口(symbol x date, 截至昨日)
    _pending_orders: list[Order] = field(default_factory=list)

    # ---- 查询 ----------------------------------------------------------------

    def price(self, symbol: str) -> float | None:
        return self.prices.get(symbol)

    def market_value(self) -> float:
        return self.portfolio.market_value(self.dt, self.prices, self.fx)

    def position_amount(self, symbol: str) -> float:
        pos = self.portfolio.positions.get(symbol)
        return pos.amount if pos else 0.0

    def weight(self, symbol: str) -> float:
        total = self.market_value()
        if total <= 0:
            return 0.0
        pos = self.portfolio.positions.get(symbol)
        if not pos or pos.amount <= 0:
            return 0.0
        p = self.prices.get(symbol, 0.0)
        rate = self.fx.get(pos.asset.currency.value, 1.0)
        return pos.amount * p * rate / total

    # ---- 下单 ----------------------------------------------------------------

    def buy(self, asset: Asset, amount: float = 0.0, value: float = 0.0) -> None:
        """买入: 按数量或按金额(CNY)."""
        self._pending_orders.append(Order(asset=asset, side=Side.BUY, amount=amount, value=value, created_on=self.dt))

    def sell(self, asset: Asset, amount: float = 0.0, value: float = 0.0) -> None:
        """卖出: 按数量或按金额(CNY)."""
        self._pending_orders.append(Order(asset=asset, side=Side.SELL, amount=amount, value=value, created_on=self.dt))

    def sell_all(self, asset: Asset) -> None:
        """清仓该资产(按当前持仓数量)."""
        amt = self.position_amount(asset.symbol)
        if amt > 0:
            self._pending_orders.append(
                Order(asset=asset, side="SELL", amount=amt, created_on=self.dt)
            )


@dataclass
class BacktestResult:
    """回测输出: 净值序列 + 现金流 + 每日持仓权重 + 成交明细."""

    equity_curve: pd.Series           # 每日总市值(CNY), 含入金
    cash_curve: pd.Series             # 每日现金
    weights: pd.DataFrame             # 每日各资产权重
    trades: pd.DataFrame              # 成交明细
    cashflows: pd.DataFrame           # 入金/出金流水
    portfolio: Portfolio              # 最终组合状态
    start: date
    end: date


class BacktestEngine:
    def __init__(self, source: DataSource, cache: PriceCache | None = None,
                 initial_cash: float = 0.0, strategy: Strategy | None = None) -> None:
        self.source = source
        self.cache = cache
        self.initial_cash = initial_cash
        self.strategy = strategy
        self.broker = Broker()

    # ---- 数据准备 --------------------------------------------------------------

    def _load_frames(self, assets: list[Asset], start: date, end: date) -> dict[str, PriceFrame]:
        """优先读缓存; 缓存尾部落后于end时, 只补拉缺口段并合并回缓存."""
        frames: dict[str, PriceFrame] = {}
        for asset in assets:
            scope = self._scope_of(asset)
            cached = self.cache.load(scope, asset.symbol) if self.cache is not None else None
            if cached is not None and len(cached) > 0:
                # 判断缓存是否已覆盖 [start, end]: 有end当日的行, 或缓存尾部已达end
                # (数据源通常滞后1日, 尾部>=end前一天即视为新鲜; 严格按尾部>=end判断)
                tail = cached.index[-1].date()
                if tail >= end:
                    df = cached.loc[pd.Timestamp(start):pd.Timestamp(end)]
                else:
                    # 增量补拉 (tail, end]
                    seg = self.source.fetch(asset, _day_after(tail), end)
                    merged = seg.frame if self.cache is None else self.cache.merge(scope, asset.symbol, seg.frame)
                    df = merged.loc[pd.Timestamp(start):pd.Timestamp(end)]
            else:
                pf = self.source.fetch(asset, start, end)
                merged = pf.frame if self.cache is None else self.cache.merge(scope, asset.symbol, pf.frame)
                df = merged.loc[pd.Timestamp(start):pd.Timestamp(end)]
            frames[asset.symbol] = PriceFrame(asset.symbol, df, "cache+source")
        return frames

    def _scope_of(self, asset: Asset) -> str:
        return f"{asset.asset_type.value.lower()}"

    def _load_fx(self, currencies: set[Currency], start: date, end: date) -> dict[str, pd.DataFrame]:
        """各外币 -> CNY 的日汇率序列(缺失/失败时返回空表, 对齐层按常数1处理).

        与 _load_frames 同策略: 缓存尾部落后于 end 时增量补拉缺口段并合并回缓存,
        避免陈旧缓存导致后段汇率静默冻结在最后已知值.
        """
        out: dict[str, pd.DataFrame] = {}
        for cur in currencies:
            if cur is Currency.CNY:
                continue
            scope = f"fx_{cur.value}"
            df: pd.DataFrame | None = None
            cached = self.cache.load(scope, cur.value) if self.cache is not None else None
            if cached is not None and len(cached) > 0:
                tail = cached.index[-1].date()
                if tail >= end:
                    df = cached.loc[pd.Timestamp(start):pd.Timestamp(end)]
                else:
                    # 增量补拉 (tail, end]
                    try:
                        seg = self.source.fetch_fx(cur, _day_after(tail), end)
                    except Exception as e:
                        logger.warning("汇率增量补拉失败 %s: %s, 沿用缓存已有部分", cur, e)
                        seg = pd.DataFrame({"rate": []})
                    if len(seg) > 0:
                        merged = seg if self.cache is None else self.cache.merge(scope, cur.value, seg)
                        df = merged.loc[pd.Timestamp(start):pd.Timestamp(end)]
                    else:
                        df = cached.loc[pd.Timestamp(start):pd.Timestamp(end)]
            if df is None:
                if not hasattr(self.source, "fetch_fx"):
                    df = pd.DataFrame({"rate": []})
                else:
                    try:
                        df = self.source.fetch_fx(cur, start, end)
                    except Exception as e:
                        logger.warning("汇率拉取失败 %s: %s, 使用常数1(结果将不含汇率影响)", cur, e)
                        df = pd.DataFrame({"rate": []})
                if self.cache is not None and len(df) > 0:
                    df = self.cache.merge(scope, cur.value, df)
            out[cur.value] = df if df is not None else pd.DataFrame({"rate": []})
        return out

    # ---- 主流程 ----------------------------------------------------------------

    def run(self, strategy: Strategy | None = None, start: date | None = None,
            end: date | None = None) -> BacktestResult:
        strategy = strategy or self.strategy
        if strategy is None:
            raise ValueError("未提供策略")
        start = start or strategy.start
        end = end or strategy.end
        if start >= end:
            raise ValueError(f"起止日期非法: {start} ~ {end}")

        assets = list(strategy.universe.values())
        if not assets:
            raise ValueError("策略 universe 为空")

        # 1. 预取数据(先拉一段指标预热期, 让策略的 history 窗口有数据)
        warmup = strategy.lookback_days
        data_start = pd.Timestamp(start) - pd.Timedelta(days=warmup)
        frames = self._load_frames(assets, data_start.date(), end)
        currencies = {a.currency for a in assets} | {Currency.CNY}
        fx_frames = self._load_fx(currencies, data_start.date(), end)

        # 2. 构造对齐的日历与价格矩阵
        calendar = union_calendar(frames, start, end)
        if len(calendar) == 0:
            raise ValueError(f"[{start}~{end}] 所有标的均无交易日数据")
        closes = aligned_close_series(frames, calendar)          # 含预热期
        pre_calendar = union_calendar(frames, data_start.date(), end)
        pre_closes = aligned_close_series(frames, pre_calendar)
        fx = aligned_fx_series(fx_frames, pre_calendar) if fx_frames else pd.DataFrame({"CNY": 1.0}, index=pre_calendar)
        if "CNY" not in fx.columns:
            fx["CNY"] = 1.0

        # 3. 初始化组合
        portfolio = Portfolio(cash=self.initial_cash)
        if self.initial_cash > 0:
            # 初始资金视作第0笔入金(归入XIRR计算)
            portfolio.cashflows.append((calendar[0].date(), self.initial_cash))
            portfolio.total_deposits += self.initial_cash

        # 4. 逐日推进
        strategy.bind(self)  # 引用注入(策略可查引擎状态)
        equity_records: list[tuple[pd.Timestamp, float]] = []
        cash_records: list[tuple[pd.Timestamp, float]] = []
        weights_records: list[tuple[pd.Timestamp, dict[str, float]]] = []
        all_trades = []
        today_prices: dict[str, float] = {}
        today_fx: dict[str, float] = {}

        strategy.on_start()

        for ts in calendar:
            dt = ts.date()
            row = closes.loc[ts]
            today_prices = {sym: float(v) for sym, v in row.items() if pd.notna(v)}
            today_fx = {cur: float(v) for cur, v in fx.loc[ts].items() if pd.notna(v)} if ts in fx.index else {}

            # 4.1 现金流调度(定注入金等)
            injection = strategy.cashflow_on(dt)
            if injection > 0:
                portfolio.deposit(dt, injection)
            elif injection < 0:
                portfolio.withdraw(dt, -injection)

            # 4.2 当日前的历史窗口(截至上一交易日, 防未来函数)
            # 首个策略日 iloc[:-1] 恰好留下预热期数据, 无需特判清空
            hist = pre_closes.loc[:ts].iloc[:-1]

            ctx = BarContext(dt=dt, portfolio=portfolio, prices=today_prices,
                             fx=today_fx, history=hist)
            strategy.on_bar(ctx)

            # 4.3 撮合
            for order in ctx._pending_orders:
                price = today_prices.get(order.asset.symbol)
                if price is None:
                    logger.warning("%s %s 无价格, 跳过订单", dt, order.asset.symbol)
                    continue
                rate = today_fx.get(order.asset.currency.value, 1.0)
                trade = self.broker.execute(order, price=price, on=dt, fx_rate=rate,
                                            available_cash=portfolio.cash)
                if trade is None:
                    continue
                try:
                    portfolio.apply_trade(trade)
                    all_trades.append(trade)
                except ValueError as e:
                    # 撮合器已按现金缩量, 此处兜底: 拒单并告警
                    logger.warning("订单被拒: %s", e)

            # 4.4 估值记录
            mv = portfolio.market_value(dt, today_prices, today_fx)
            equity_records.append((ts, mv))
            cash_records.append((ts, portfolio.cash))
            w = {s: (portfolio.positions[s].amount * today_prices.get(s, 0.0)
                     * today_fx.get(portfolio.positions[s].asset.currency.value, 1.0) / mv if mv > 0 else 0.0)
                 for s in portfolio.positions if portfolio.positions[s].amount > 0}
            weights_records.append((ts, w))

            # 4.5 记录策略日(供定投频率判断)
            strategy.note_date(dt)

        strategy.on_finish()

        equity = pd.Series(dict(equity_records), name="equity")
        cash = pd.Series(dict(cash_records), name="cash")
        weights = pd.DataFrame(
            {ts: w for ts, w in weights_records}
        ).T.fillna(0.0)
        trades_df = pd.DataFrame([{
            "date": t.filled_on, "symbol": t.order.asset.symbol, "side": t.order.side.value,
            "amount": t.filled_amount, "price": t.filled_price, "gross": t.gross_value,
            "cost": t.cost, "fx": t.balance_price, "value_cny": t.net_value_cny,
        } for t in all_trades], columns=["date", "symbol", "side", "amount", "price",
                                          "gross", "cost", "fx", "value_cny"])
        flows = pd.DataFrame(portfolio.cashflows, columns=["date", "amount"])

        return BacktestResult(
            equity_curve=equity, cash_curve=cash, weights=weights, trades=trades_df,
            cashflows=flows, portfolio=portfolio, start=start, end=end,
        )
