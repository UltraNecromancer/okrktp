"""可视化报告: 净值曲线(与"累计投入"对照) / 回撤 / 资产权重堆叠图."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from dcalab.engine.engine import BacktestResult  # noqa: E402

# 中文字体: Windows优先微软雅黑, 避免负号变方块
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def plot_result(result: BacktestResult, out_dir: str = "output", title: str = "回测报告") -> list[str]:
    """生成三张图并返回文件路径列表."""
    import os
    os.makedirs(out_dir, exist_ok=True)
    paths: list[str] = []

    # ---- 图1: 市值 vs 累计投入 ------------------------------------------------
    fig, ax = plt.subplots(figsize=(11, 5.5))
    eq = result.equity_curve
    invested = invested_curve(result)
    ax.plot(eq.index, eq.values, label="组合市值", linewidth=1.6, color="#c0392b")
    if invested is not None and len(invested):
        ax.plot(invested.index, invested.values, label="累计投入", linewidth=1.2,
                linestyle="--", color="#7f8c8d")
    ax.set_title(f"{title} —— 市值与累计投入")
    ax.set_ylabel("CNY")
    ax.legend()
    ax.grid(alpha=0.3)
    p = os.path.join(out_dir, "equity.png")
    fig.tight_layout(); fig.savefig(p, dpi=150); plt.close(fig)
    paths.append(p)

    # ---- 图2: 回撤 --------------------------------------------------------------
    if len(eq):
        dd = eq / eq.cummax() - 1.0
        fig, ax = plt.subplots(figsize=(11, 3.5))
        ax.fill_between(dd.index, dd.values * 100, 0, color="#2980b9", alpha=0.4)
        ax.set_title(f"{title} —— 回撤(%)")
        ax.set_ylabel("%")
        ax.grid(alpha=0.3)
        p = os.path.join(out_dir, "drawdown.png")
        fig.tight_layout(); fig.savefig(p, dpi=150); plt.close(fig)
        paths.append(p)

    # ---- 图3: 资产权重堆叠 ----------------------------------------------------
    w = result.weights
    if w is not None and len(w) and w.shape[1] > 0:
        fig, ax = plt.subplots(figsize=(11, 4.5))
        w.plot.area(ax=ax, stacked=True, alpha=0.85, colormap="tab20")
        ax.set_title(f"{title} —— 资产权重")

        # 只在右上角放图例
        ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8)
        ax.set_ylabel("权重")
        ax.grid(alpha=0.3)
        p = os.path.join(out_dir, "weights.png")
        fig.tight_layout(); fig.savefig(p, dpi=150); plt.close(fig)
        paths.append(p)

    return paths


def invested_curve(result: BacktestResult) -> pd.Series | None:
    """累计投入(含初始资金)随时间曲线, 对齐到equity索引."""
    if result.cashflows is None or len(result.cashflows) == 0:
        return None
    f = result.cashflows.copy()
    f["date"] = pd.to_datetime(f["date"])
    f = f.sort_values("date").set_index("date")["amount"].cumsum()
    # reindex到equity日历并ffill
    idx = result.equity_curve.index
    s = pd.Series(f.reindex(idx.union(f.index)).ffill().reindex(idx).fillna(0.0))
    return s
