"""LightGBM による銘柄スコアリングとウォークフォワード検証。"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd

from .features import FEATURES

log = logging.getLogger(__name__)

# 株式リターンは S/N 比が非常に低いため、浅い木・大きな葉・少ない学習回数で過学習を抑える
PARAMS = dict(
    objective="regression", learning_rate=0.02, num_leaves=4,
    min_data_in_leaf=1000, bagging_fraction=0.8, bagging_freq=1, feature_fraction=0.8,
    lambda_l2=1.0, seed=0, deterministic=True, num_threads=1, verbose=-1,
)
NUM_ROUNDS = 200


def fit(train: pd.DataFrame, features: list[str] = FEATURES) -> lgb.Booster:
    t = train.dropna(subset=["target"])
    params = dict(PARAMS, min_data_in_leaf=min(PARAMS["min_data_in_leaf"], max(20, len(t) // 10)))
    return lgb.train(params, lgb.Dataset(t[features], t["target"]), num_boost_round=NUM_ROUNDS)


@dataclass
class WalkForwardResult:
    predictions: pd.DataFrame   # Date, Code, pred, fwd_ret
    ic: pd.Series               # 日次の順位相関 (Spearman IC)

    def summary(self) -> dict:
        ic = self.ic.dropna()
        return {
            "ic_mean": float(ic.mean()) if len(ic) else float("nan"),
            "ic_std": float(ic.std()) if len(ic) else float("nan"),
            "ic_ir": float(ic.mean() / ic.std()) if len(ic) > 1 and ic.std() > 0 else float("nan"),
            "ic_hit_rate": float((ic > 0).mean()) if len(ic) else float("nan"),
            "n_days": int(len(ic)),
        }


def walk_forward(ds: pd.DataFrame, horizon: int, train_window: int,
                 retrain_every: int, min_train_dates: int,
                 features: list[str] = FEATURES) -> WalkForwardResult:
    """期間をずらしながら学習→翌期間を予測し、アウトオブサンプル予測のみを集める。

    学習データは「予測開始日の horizon+1 営業日前まで」に限定する（パージ）。
    これにより目的変数の期間が予測期間と重ならない。
    """
    dates = np.sort(ds["Date"].unique())
    gap = horizon + 1
    preds = []
    start = min_train_dates + gap
    for i in range(start, len(dates), retrain_every):
        tr_end = i - gap
        tr_dates = dates[max(0, tr_end - train_window):tr_end]
        te_dates = dates[i:i + retrain_every]
        train = ds[ds["Date"].isin(tr_dates)]
        if train["target"].notna().sum() < 200:
            continue
        m = fit(train, features)
        test = ds[ds["Date"].isin(te_dates)].copy()
        test["pred"] = m.predict(test[features])
        preds.append(test[["Date", "Code", "pred", "fwd_ret"]])
        log.debug("walk-forward: train<=%s predict %s..%s",
                 pd.Timestamp(tr_dates[-1]).date(), pd.Timestamp(te_dates[0]).date(),
                 pd.Timestamp(te_dates[-1]).date())
    if not preds:
        raise ValueError("ウォークフォワードに必要なデータ期間が不足しています")
    p = pd.concat(preds, ignore_index=True)
    ic = (p.dropna(subset=["fwd_ret"]).groupby("Date")
          .apply(lambda d: d["pred"].rank().corr(d["fwd_ret"].rank()), include_groups=False))
    return WalkForwardResult(p, ic)


def score_latest(ds: pd.DataFrame, horizon: int, train_window: int,
                 features: list[str] = FEATURES) -> tuple[pd.DataFrame, pd.Series]:
    """直近までのデータで学習し、最新日の全銘柄をスコアリングする。"""
    dates = np.sort(ds["Date"].unique())
    labeled = ds.dropna(subset=["target"])
    lab_dates = np.sort(labeled["Date"].unique())[-train_window:]
    m = fit(labeled[labeled["Date"].isin(lab_dates)], features)
    latest = ds[ds["Date"] == dates[-1]].copy()
    latest["ml_score"] = pd.Series(m.predict(latest[features]), index=latest.index).rank(pct=True)
    imp = pd.Series(m.feature_importance("gain"), index=features).sort_values(ascending=False)
    return latest[["Date", "Code", "ml_score"] + features].sort_values("ml_score", ascending=False), imp
