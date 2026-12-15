# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
﻿"""akshare 数据适配器 (已针对 akshare 1.20.65 实测校准).

接口逐一封装, 失败抛出带上下文的异常. 依赖的akshare接口:
- 美股日线:      stock_us_hist_em(symbol, period="daily", adjust="qfq")
- 港股日线:      stock_hk_hist_em(symbol, period="daily", adjust="qfq")
- 场内ETF日线:   fund_etf_hist_em(symbol, period="daily", adjust="qfq")
- 场外基金净值:  fund_open_fund_info_em(symbol, indicator="累计净值走势")
- 黄金:          spot_hist_sge(symbol="Au99.99")  上海金 CNY/克
- 汇率USD/HKD:   fx_boc_rate_sina(symbol="美元"/"港币")  注意返回为每100外币
- 数字货币:      akshare 1.20+ 已无历史日线接口, 请用 CSVSource 导入本地数据
"""
from __future__ import annotations

import logging
from datetime import date

import pandas as pd

from dcalab.core.asset import Asset, AssetType, Currency
from dcalab.data.price_frame import PriceFrame
from dcalab.data.source import DataSource

logger = logging.getLogger(__name__)


def _norm_index(df: pd.DataFrame, date_col: str) -> pd.DataFrame:
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.set_index(date_col)
    return df


class AKShareSource(DataSource):
    name = "akshare"

    def __init__(self) -> None:
        import akshare as ak  # 延迟导入, 加快纯回测启动

        self._ak = ak

    # ---- 各资产类型分发 -----------------------------------------------------

    def fetch(self, asset: Asset, start: date, end: date) -> PriceFrame:
        match asset.asset_type:
            case AssetType.US_STOCK:
                return self._fetch_us(asset, start, end)
            case AssetType.HK_STOCK:
                return self._fetch_hk(asset, start, end)
            case AssetType.ETF:
                return self._fetch_etf(asset, start, end)
            case AssetType.OFFSHORE_FUND:
                return self._fetch_fund_nav(asset, start, end)
            case AssetType.CRYPTO:
                return self._fetch_crypto(asset, start, end)
            case AssetType.GOLD:
                return self._fetch_gold(asset, start, end)
        raise ValueError(f"不支持的数据类型: {asset.asset_type}")

    # ---- 实现 ---------------------------------------------------------------

    def _fetch_us(self, asset: Asset, start: date, end: date) -> PriceFrame:
        # akshare 美股代码格式: "105.AAPL"(纳斯达克) / "106.BABA"(纽交所); 若用户直接给AAPL, 尝试105前缀
        symbol = asset.symbol if "." in asset.symbol else f"105.{asset.symbol}"
        try:
            df = self._ak.stock_us_hist_em(symbol=symbol, period="daily", start_date=start.strftime("%Y%m%d"),
                                           end_date=end.strftime("%Y%m%d"), adjust="qfq")
        except Exception as e:
            raise RuntimeError(f"拉取美股 {asset.symbol} 失败: {e}") from e
        df = _norm_index(df, "日期")
        df = df.rename(columns={"开盘": "open", "最高": "high", "最低": "low", "收盘": "close", "成交量": "volume"})
        return PriceFrame(asset.symbol, df[["open", "high", "low", "close"]].astype(float), self.name)

    def _fetch_hk(self, asset: Asset, start: date, end: date) -> PriceFrame:
        try:
            df = self._ak.stock_hk_hist_em(symbol=asset.symbol, period="daily", start_date=start.strftime("%Y%m%d"),
                                           end_date=end.strftime("%Y%m%d"), adjust="qfq")
        except Exception as e:
            raise RuntimeError(f"拉取港股 {asset.symbol} 失败: {e}") from e
        df = _norm_index(df, "日期")
        df = df.rename(columns={"开盘": "open", "最高": "high", "最低": "low", "收盘": "close"})
        return PriceFrame(asset.symbol, df[["open", "high", "low", "close"]].astype(float), self.name)

    def _fetch_etf(self, asset: Asset, start: date, end: date) -> PriceFrame:
        try:
            df = self._ak.fund_etf_hist_em(symbol=asset.symbol, period="daily", start_date=start.strftime("%Y%m%d"),
                                           end_date=end.strftime("%Y%m%d"), adjust="qfq")
        except Exception as e:
            raise RuntimeError(f"拉取ETF {asset.symbol} 失败: {e}") from e
        df = _norm_index(df, "日期")
        df = df.rename(columns={"开盘": "open", "最高": "high", "最低": "low", "收盘": "close"})
        return PriceFrame(asset.symbol, df[["open", "high", "low", "close"]].astype(float), self.name)

    def _fetch_fund_nav(self, asset: Asset, start: date, end: date) -> PriceFrame:
        try:
            df = self._ak.fund_open_fund_info_em(symbol=asset.symbol, indicator="累计净值走势", period="成立来")
        except Exception as e:
            raise RuntimeError(f"拉取基金净值 {asset.symbol} 失败: {e}") from e
        df = _norm_index(df, "净值日期")
        df = df.rename(columns={"累计净值": "close"})
        df = df.loc[pd.Timestamp(start):pd.Timestamp(end), ["close"]].astype(float)
        # 累计净值直接作为估值口径(分红再投资近似)
        return PriceFrame(asset.symbol, df, self.name)

    def _fetch_crypto(self, asset: Asset, start: date, end: date) -> PriceFrame:
        raise RuntimeError(
            f"akshare 1.20+ 已不提供 {asset.symbol} 的历史K线接口; "
            "请将BTC等crypto日线数据导出为CSV(日期,close两列)放到指定目录, "
            "配合 dcalab.data.CSVSource 使用"
        )

    def _fetch_gold(self, asset: Asset, start: date, end: date) -> PriceFrame:
        """黄金: 上海黄金交易所 Au99.99 收盘价(CNY/克), 列名为英文 date/close."""
        try:
            df = self._ak.spot_hist_sge(symbol="Au99.99")
            df = _norm_index(df, "date")
            df = df.loc[pd.Timestamp(start):pd.Timestamp(end)]
            return PriceFrame(asset.symbol, df[["close"]].astype(float), self.name)
        except Exception as e:
            raise RuntimeError(f"拉取黄金 {asset.symbol} 失败: {e}") from e

    # ---- 汇率 -----------------------------------------------------------------

    def fetch_fx(self, currency: Currency, start: date, end: date) -> pd.DataFrame:
        """外币->CNY 的日汇率, 返回 DataFrame(index=date, columns=[rate]).

        fx_boc_rate_sina 返回"中行折算价"为每100外币兑CNY, 需除以100.
        """
        if currency is Currency.CNY:
            return pd.DataFrame({"rate": []})
        name_map = {Currency.USD: "美元", Currency.HKD: "港币"}
        if currency not in name_map:
            raise ValueError(f"不支持的汇率币种: {currency}")
        try:
            df = self._ak.fx_boc_rate_sina(symbol=name_map[currency],
                                           start_date=start.strftime("%Y%m%d"),
                                           end_date=end.strftime("%Y%m%d"))
            df = _norm_index(df, "日期")
            rate = pd.to_numeric(df["中行折算价"], errors="coerce") / 100.0
            out = pd.DataFrame({"rate": rate}).dropna().sort_index()
            out = out.loc[pd.Timestamp(start):pd.Timestamp(end)]
            return out
        except Exception as e:
            raise RuntimeError(f"拉取汇率 {currency}->CNY 失败: {e}") from e
