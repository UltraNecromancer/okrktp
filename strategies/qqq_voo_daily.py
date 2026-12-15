"""实测: QQQ + VOO 每日定投, 近5年窗口.

每天 (每个交易日) 入金一定金额, 50/50 分配买入 QQQ 与 VOO 两个美股 ETF.
美股日线数据来自 akshare (stock_us_hist_em), USD 计价, 引擎按 USD/CNY 汇率折算.

东财美股代码前缀(实测): 105=纳斯达克, 106=纽交所, 107=NYSE Arca.
- QQQ 在纳斯达克 -> 105.QQQ
- VOO 在 NYSE Arca -> 107.VOO

碎股说明: 每日100 CNY 买不起整股(QQQ一股约2700 CNY), 因此启用碎股
(round_lot=0.0001, 富途/老虎等券商支持); 若你的券商只支持整股,
可提高每日金额(如3000 CNY)或删掉 round_lot 参数改为攒单买入.

运行:
  conda run -n quant python scripts/run_backtest.py --strategy strategies/qqq_voo_daily.py
"""
from datetime import date

from dcalab.core.asset import us_stock
from dcalab.strategy.base import day_days
from dcalab.strategy.templates import DCAStrategy

strategy = DCAStrategy(
    assets={
        "QQQ": us_stock("105.QQQ", "Invesco 纳斯达克100 ETF", round_lot=0.0001),
        "VOO": us_stock("107.VOO", "Vanguard 标普500 ETF", round_lot=0.0001),
    },
    targets={"QQQ": 0.5, "VOO": 0.5},
    amount=100.0,  # 每交易日 100 CNY, 5年约 1250 交易日 ≈ 12.5万 CNY
    start=date(2021, 11, 17),
    end=date(2026, 11, 16),
    freq=day_days(),
)
