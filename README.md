> 📡 **free trading signals — daily picks** · [open →](https://194-242-56-10.sslip.io/m/gh)

# DCA-Lab 🧪

**DCA Strategy Lab** — a lightweight backtesting framework built for the "continuous cash inflow + multi-asset diversified allocation" scenario.

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/Tests-34%20passing-brightgreen.svg)](tests/)

> Not another A-share high-frequency backtesting framework. DCA-Lab is built to answer one real question:
> **"If I put 5000 yuan a month into US stocks, gold, and funds, what does that look like in 20 years? Which strategy suits me better?"**

## Why this project

Nearly every open-source backtesting framework out there (zipline, backtrader, vnpy) is built for high-frequency or intraday trading: complicated matching logic, no support for continuous cash flows, and performance metrics that all assume a single lump sum invested at the start — which is completely misleading for DCA investors.

DCA-Lab designs its backtesting paradigm from scratch with **DCA first**:

| Dimension | Traditional frameworks | DCA-Lab |
|---|---|---|
| Cash flow | Hard to model recurring deposits | Engine-level `cashflow_on()` scheduling — automatic deposits every month/week/day |
| Performance metrics | Total return only | **Two measures: XIRR (money-weighted) + TWR (time-weighted)** — with DCA, XIRR is the one that matters |
| Base currency | Assumes USD | **CNY base**: foreign-currency trades are settled at execution, and the FX matrix participates in valuation |
| Multi-market | Single market | US stocks / HK stocks / A-share ETFs / OTC funds / gold / crypto — **aligned on the union of trading calendars** |
| Costs | None or flat | Fee rules per asset class: US commission, HK stamp duty (both sides), fund subscription/redemption fees, crypto taker |

## Core features

- 💰 **Cash-flow-aware engine**: `DCAStrategy` deposits automatically each month and builds positions by target weight; `RebalanceStrategy` combines DCA with periodic rebalancing (monthly/quarterly/yearly)
- 🌏 **Multi-market calendar alignment**: markets have different holidays, crypto trades 7×24 — automatically takes the union of trading days and forward-fills closed-market assets at the last available price
- 📊 **Metrics made for DCA**: XIRR (time value of every deposit), TWR, max drawdown, Sharpe, Calmar — all calculated with correct cash-flow treatment
- 🗄️ **Local parquet cache**: first run pulls data online (akshare), afterwards it opens instantly; incremental updates only fetch the missing ranges
- 🎬 **Timeline animation output**: one-click sliding-window MP4 — the market-value curve grows in real time, the window auto-zooms to magnify strategy differences, and a leaderboard (XIRR ranking) closes it out
- 🧩 **Strategies are just Python**: subclass `Strategy` and implement `on_bar(ctx)`, then place an order with a single line like `ctx.buy(value=5000)`
- 📁 **Backtest artifact management**: each run creates its own folder plus a `meta.json` parameter snapshot, so experiments never get mixed up

## Quick start

### Installation

```bash
git clone https://github.com/707h/dca-lab.git
cd dca-lab
conda env create -f environment.yml   # 或 pip install -e .
conda activate quant
```

### Run your first backtest in 5 minutes (no internet needed)

```bash
pytest tests/ -q          # 34 个测试全部合成数据，秒级完成
```

### Your first real backtest (10k/month DCA, 50/50 stocks and gold)

```python
# my_first_dca.py
from datetime import date
from dcalab.core.asset import us_stock, gold
from dcalab.strategy.templates import DCAStrategy

strategy = DCAStrategy(
    assets={
        "SPY": us_stock("SPY", round_lot=0.0001),  # 碎股：小额定投必开
        "GOLD": gold(),
    },
    targets={"SPY": 0.5, "GOLD": 0.5},
    amount=10_000,                       # 每月 1 万元
    start=date(2020, 1, 1),
    end=date(2025, 12, 31),
)
```

```bash
python scripts/run_backtest.py --strategy my_first_dca.py
```

Prints the terminal metrics table (XIRR/TWR/max drawdown/Sharpe…), weight and drawdown charts, plus a detailed trades.csv.

### Three-strategy comparison + animation

```bash
# 对比: 固定定投 vs 年度再平衡 vs 动量暂停 vs 防御倾斜
python scripts/run_scientific_strategy.py --start 2016-11-17 --tag my_10y

# 生成时间线动画(滑动窗口, 结尾排行榜)
python scripts/make_strategy_animation_single.py --run output/scientific_strategy/my_10y
```

## Built-in strategy templates

| Template | Logic | Best for |
|---|---|---|
| `DCAStrategy` | Deposit on a schedule, buy toward target weights, never sell | Pure accumulation DCA |
| `RebalanceStrategy` | DCA plus periodic restoration of target weights (with thresholds to keep fees down) | Long-term allocation |
| `MomentumPauseDCA` | When a single asset's trailing 12-month annualized return beats the long-term benchmark → pause that allocation and redirect it to the others | Momentum avoidance |
| `RiskBudgetDCA` | Momentum tilt + gold correlation threshold + exposure reduction during crises | Enhanced defense |

A custom strategy only needs to implement one hook:

```python
from dcalab.strategy.base import Strategy

class MyStrategy(Strategy):
    def on_bar(self, ctx):
        # ctx.history: 截至昨日的对齐价格矩阵（防未来函数）
        # ctx.price(sym) / ctx.weight(sym) / ctx.portfolio.cash
        if ctx.weight("SPY") < 0.35:
            ctx.buy(self.universe["SPY"], value=ctx.portfolio.cash * 0.5)
```

## Architecture

```
strategies/your.py  ──▶  BacktestEngine.run()
                            │
        ┌───────────────────┼────────────────────┐
        ▼                   ▼                    ▼
   数据层(缓存优先)      策略日循环            绩效层
   akshare/csv/静态   1. cashflow_on 入金   XIRR / TWR
   parquet 增量补拉   2. on_bar 决策下单     回撤/夏普/卡玛
   多币种汇率矩阵     3. Broker 撮合(费率/   时间线动画
                      点差/缩量成交)        MP4 输出
                      4. Portfolio 落账
```
                      (CNY 本位即时结汇)
```

| 模块 | 职责 |
|---|---|
| `dcalab/core/` | `Asset`(费率规则) `Order` `Portfolio`(摊薄成本记账) |
| `dcalab/data/` | `AKShareSource` `CSVSource` `PriceCache`(parquet) |
| `dcalab/engine/` | `BacktestEngine`(日循环+日历对齐) `Broker`(撮合) |
| `dcalab/strategy/` | `Strategy`基类 `FreqSpec`(D/W/M/Q/Y) 四个模板 |
| `dcalab/analytics/` | `summarize()` XIRR二分求解 TWR日收益链 |
| `dcalab/report/` | matplotlib 图表(中文字体已配好) |

## 关键设计决策

1. **同 bar 成交假设**：策略看当日收盘价决策、按当日收盘价成交（低频定投可接受，避免引入盘中撮合复杂度）
2. **防未来函数**：`ctx.history` 只含截至昨日数据，框架级保证
3. **现金不足 = 缩量成交**：每月 5000 买不起一手 QQQ 时自动按现金缩减数量而不是拒单
4. **碎股支持**：`round_lot=0.0001`，每日小额定投美股必备
5. **XIRR 二分求解**：现金流非单调时依然稳定收敛

## 数据源

| 资产 | 接口 | 历史 |
|---|---|---|
| 美股/ETF | akshare `stock_us_hist_em`（105=纳斯达克/106=纽交所/107=NYSE Arca） | 25年+ |
| A股ETF | `fund_etf_hist_em` | 全历史 |
| 场外基金 | `fund_open_fund_info_em`（累计净值） | 全历史 |
| 黄金 | `spot_hist_sge`（上海金 Au99.99） | 10年 |
| 汇率 | `fx_boc_rate_sina`（中行折算价） | 32年 |
| Crypto | 自备 CSV（`CSVSource` 导入） | 自定义 |

内置 parquet 缓存管理：`python scripts/update_cache_manifest.py` 生成清单。

## 示例结果（22年回测, 2004-11 ~ 2026-11, 每月5000元 SPY/QQQ/GLD 40/40/20）

| 策略 | 期末资产 | 总收益率 | XIRR 年化 | 最大回撤 |
|---|---|---|---|---|
| 防御倾斜（动量+黄金门槛+危机敞口） | ¥6,920,008 | +422% | 13.20% | -33.4% |
| 动量暂停定投 | ¥6,811,874 | +414% | 13.09% | -35.5% |
| 固定比例定投 | ¥6,798,621 | +413% | 13.07% | -33.5% |
| 年度再平衡 | ¥6,640,155 | +401% | 12.90% | -34.0% |

*结论：纪律比聪明重要——四种策略 XIRR 差距仅 0.3pp，但都比"存银行"好得多。*

## 已知限制

- 同 bar 成交假设，未建模盘口/滑点细节（低频场景影响小）
- akshare 免费数据源，接口偶发更名（适配器已模块化，好修）
- 不支持期权/杠杆/做空——这是特性不是缺陷，定投不需要

## 路线图

- [ ] 策略参数网格搜索 + 热力图报告
- [ ] Binance 数据源接入
- [ ] HTML 交互式报告（plotly）
- [ ] 定投计划提醒机器人

## 许可证

[MIT](LICENSE) —— 随便用，赚了钱记得回来点个 Star ⭐


---

### 📡 Daily signals

- free trading signals — daily picks → https://194-242-56-10.sslip.io/m/gh
- [Get the picks →](https://194-242-56-10.sslip.io/m/gh)
