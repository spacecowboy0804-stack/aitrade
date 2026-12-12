"""特徴量グループの追加効果を比較する。

各グループを base に 1 つずつ足した場合と、全部足した場合をウォークフォワードで検証し、
base との差を測る。差の有意性は「重なりの無い日付」（horizon 日おき）の IC 差で t 値を出す。
20 日先リターンを毎日評価すると隣り合う日の結果がほぼ同じ情報になり、
そのまま t 値を出すと有意性を過大評価するため。
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from . import backtest, model
from .features import EXTRA_GROUPS, FEATURE_GROUPS, feature_list, group_coverage

log = logging.getLogger(__name__)
T_THRESHOLD = 2.0  # 概ね 5% 有意水準（両側）に相当


def _verdict(diff_mean: float, t: float, n: int) -> str:
    if n < 10 or np.isnan(t):
        return "判定不能（比較できる期間が短い）"
    if t >= T_THRESHOLD:
        return "改善（統計的に有意）"
    if t <= -T_THRESHOLD:
        return "悪化（統計的に有意）"
    return "差は不明確（偶然の範囲）"


def run(ds: pd.DataFrame, prices: pd.DataFrame, horizon: int, train_window: int, retrain_every: int,
        min_train_dates: int, top_n: int, rebalance_every: int, cost_bps: float,
        groups: list[str] | None = None) -> tuple[pd.DataFrame, dict]:
    cov = group_coverage(ds)
    groups = groups or EXTRA_GROUPS
    usable = [g for g in groups if cov.get(g, 0) > 0]
    skipped = {g: "データなし（未取得または契約プラン外）" for g in groups if g not in usable}
    variants: dict[str, list[str]] = {"base": []}
    for g in usable:
        variants[f"base+{g}"] = [g]
    if len(usable) > 1:
        variants["base+全部"] = usable

    ics, rows = {}, []
    for name, gs in variants.items():
        log.info("比較中: %s", name)
        feats = feature_list(gs)
        wf = model.walk_forward(ds, horizon, train_window, retrain_every, min_train_dates, feats)
        _, bt = backtest.run(wf.predictions, prices, top_n, rebalance_every, cost_bps)
        s = wf.summary()
        ics[name] = wf.ic
        rows.append({"variant": name, "n_features": len(feats), "ic_mean": s["ic_mean"], "ic_ir": s["ic_ir"],
                     "ic_hit_rate": s["ic_hit_rate"], "excess_annual_return": bt["excess_annual_return"],
                     "information_ratio": bt["information_ratio"], "max_drawdown": bt["strategy"]["max_drawdown"]})
    res = pd.DataFrame(rows)

    base_ic = ics["base"]
    diffs, ts, ns, verdicts = [], [], [], []
    for name in res["variant"]:
        if name == "base":
            diffs.append(0.0), ts.append(np.nan), ns.append(0), verdicts.append("基準")
            continue
        full = (ics[name] - base_ic).dropna()
        d = full.iloc[::horizon]  # t 値は重なりの無い日付だけで計算
        n = len(d)
        t = d.mean() / d.std() * np.sqrt(n) if n > 1 and d.std() > 0 else np.nan
        diffs.append(float(full.mean()) if len(full) else np.nan), ts.append(float(t)), ns.append(n)
        verdicts.append(_verdict(full.mean() if len(full) else np.nan, t, n))
    res["ic_diff_vs_base"] = diffs
    res["t_stat"] = ts
    res["n_independent"] = ns
    res["verdict"] = verdicts
    meta = {"coverage": cov, "skipped": skipped,
            "note": f"t値は重なりの無い {horizon} 営業日おきの IC 差で計算。|t|≥{T_THRESHOLD} を有意とする。"
                    "複数のグループを試すほど偶然『有意』に見えるものが出やすくなる点に注意。",
            "groups": {g: FEATURE_GROUPS[g] for g in usable}}
    return res, meta
