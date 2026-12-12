"""アウトオブサンプル予測を使った上位N銘柄・等金額ポートフォリオのバックテスト。"""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def run(preds: pd.DataFrame, prices: pd.DataFrame, top_n: int, rebalance_every: int,
        cost_bps: float) -> tuple[pd.DataFrame, dict]:
    """シグナル日 t の終値で判定 → t+1 寄付で売買、次回リバランスまで保有。

    ベンチマークはユニバース全銘柄の等金額ポートフォリオ（同条件・コスト無し）。
    日次リターンは調整後価格で計算（分割の影響を除去）。
    """
    px = prices.pivot(index="Date", columns="Code", values="AdjO").sort_index()
    open_ret = px.pct_change(fill_method=None).shift(-1)  # 日付 t: open(t)->open(t+1)
    sig_dates = np.sort(preds["Date"].unique())[::rebalance_every]
    all_dates = px.index

    weights = pd.DataFrame(0.0, index=all_dates, columns=px.columns)
    prev_w = pd.Series(0.0, index=px.columns)
    turnover = {}
    for k, sd in enumerate(sig_dates):
        pos = all_dates.searchsorted(sd) + 1  # 翌営業日寄付で約定
        if pos >= len(all_dates):
            break
        nxt = (all_dates.searchsorted(sig_dates[k + 1]) + 1) if k + 1 < len(sig_dates) else len(all_dates)
        day = preds[preds["Date"] == sd].nlargest(top_n, "pred")
        w = pd.Series(0.0, index=px.columns)
        w[day["Code"].values] = 1.0 / len(day)
        weights.iloc[pos:nxt] = w.values
        turnover[all_dates[pos]] = float((w - prev_w).abs().sum())
        prev_w = w

    port = (weights * open_ret.fillna(0)).sum(axis=1)
    cost = pd.Series(turnover).reindex(all_dates).fillna(0) * cost_bps / 1e4
    port = port - cost
    bench = open_ret.mean(axis=1)
    first = weights.index[weights.sum(axis=1) > 0]
    if len(first) == 0:
        raise ValueError("バックテスト期間にポジションがありません")
    port, bench = port.loc[first[0]:].dropna(), bench.loc[first[0]:].reindex(port.loc[first[0]:].index).fillna(0)
    port = port.iloc[:-1]  # 最終日は翌日寄付が無い
    bench = bench.iloc[:-1]
    curve = pd.DataFrame({"strategy": (1 + port).cumprod(), "benchmark": (1 + bench).cumprod()})
    stats = {
        "strategy": _stats(port),
        "benchmark": _stats(bench),
        "avg_turnover_per_rebalance": float(np.mean(list(turnover.values()))) if turnover else 0.0,
        "n_rebalances": len(turnover),
        "period": f"{curve.index[0].date()} 〜 {curve.index[-1].date()}",
    }
    excess = port - bench
    stats["excess_annual_return"] = float(excess.mean() * TRADING_DAYS)
    stats["information_ratio"] = float(excess.mean() / excess.std() * np.sqrt(TRADING_DAYS)) if excess.std() > 0 else float("nan")
    return curve, stats


def _stats(r: pd.Series) -> dict:
    eq = (1 + r).cumprod()
    years = len(r) / TRADING_DAYS
    cagr = eq.iloc[-1] ** (1 / years) - 1 if years > 0 else float("nan")
    vol = r.std() * np.sqrt(TRADING_DAYS)
    dd = (eq / eq.cummax() - 1).min()
    return {"cagr": float(cagr), "volatility": float(vol),
            "sharpe": float(r.mean() / r.std() * np.sqrt(TRADING_DAYS)) if r.std() > 0 else float("nan"),
            "max_drawdown": float(dd), "total_return": float(eq.iloc[-1] - 1)}
