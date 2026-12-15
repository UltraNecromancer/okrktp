"""本地CSV导入: 用户已有数据的最简接入方式.

CSV 格式约定:
    第一列: 日期(YYYY-MM-DD 可被pandas解析)
    必含列: close (收盘价/净值)
    可选列: open, high, low, volume
    文件名: <symbol>.csv 放在同一目录, 或在Asset上直接指定路径.

用法:
    src = CSVSource("mydata/")          # 目录下 513500.csv ...
    src.fetch(asset, start, end)
"""
from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

from dcalab.core.asset import Asset
from dcalab.data.price_frame import PriceFrame
from dcalab.data.source import DataSource


class CSVSource(DataSource):
    name = "csv"

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        if not self.directory.is_dir():
            raise FileNotFoundError(f"CSV目录不存在: {self.directory}")

    def fetch(self, asset: Asset, start: date, end: date) -> PriceFrame:
        path = self.directory / f"{asset.symbol}.csv"
        if not path.exists():
            raise FileNotFoundError(f"未找到 {path}")
        df = pd.read_csv(path)
        date_col = df.columns[0]
        df = df.set_index(pd.to_datetime(df[date_col]))
        df = df.drop(columns=[date_col])
        df = df.loc[pd.Timestamp(start):pd.Timestamp(end)]
        if "close" not in df.columns:
            raise ValueError(f"{path} 缺少 close 列")
        return PriceFrame(asset.symbol, df, self.name)
