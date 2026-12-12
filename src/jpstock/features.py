"""特徴量・目的変数の生成。

先読み（ルックアヘッド）を避けるためのルール:
  - テクニカル特徴量は当日終値までの情報のみ使用
  - 財務データは「開示日の翌営業日」から利用可能とみなす（引け後開示を考慮）
  - 目的変数は「翌営業日寄付で買い、h 営業日後の寄付で売る」リターン
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TECH_FEATURES = ["ret_1", "ret_5", "ret_20", "ret_60", "ret_120", "vol_20", "vol_60",
                 "ma5_25", "ma25_75", "rsi_14", "vo_ratio", "turnover", "dist_high", "hl_range"]
FUND_FEATURES = ["roe", "op_margin", "earn_yield", "book_yield", "fcst_np_growth"]
FEATURES = TECH_FEATURES + FUND_FEATURES


def _rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def technical(prices: pd.DataFrame) -> pd.DataFrame:
    df = prices.sort_values(["Code", "Date"]).copy()
    g = df.groupby("Code", group_keys=False)
    c = df["AdjC"]
    logc = np.log(c)
    lr = g["AdjC"].transform(lambda s: np.log(s).diff())
    for n in (1, 5, 20, 60, 120):
        df[f"ret_{n}"] = logc - g["AdjC"].transform(lambda s, n=n: np.log(s.shift(n)))
    df["_lr"] = lr
    gl = df.groupby("Code")["_lr"]
    df["vol_20"] = gl.transform(lambda s: s.rolling(20).std())
    df["vol_60"] = gl.transform(lambda s: s.rolling(60).std())
    ma = {n: g["AdjC"].transform(lambda s, n=n: s.rolling(n).mean()) for n in (5, 25, 75)}
    df["ma5_25"] = ma[5] / ma[25] - 1
    df["ma25_75"] = ma[25] / ma[75] - 1
    df["rsi_14"] = g["AdjC"].transform(_rsi)
    df["vo_ratio"] = (g["AdjVo"].transform(lambda s: s.rolling(5).mean())
                      / g["AdjVo"].transform(lambda s: s.rolling(60).mean()))
    df["turnover"] = np.log1p(g["Va"].transform(lambda s: s.rolling(20).mean()))
    df["dist_high"] = c / g["AdjC"].transform(lambda s: s.rolling(250, min_periods=60).max()) - 1
    df["_hl"] = (df["AdjH"] - df["AdjL"]) / c
    df["hl_range"] = df.groupby("Code")["_hl"].transform(lambda s: s.rolling(20).mean())
    return df.drop(columns=["_lr", "_hl"])


def fundamental(df: pd.DataFrame, fin: pd.DataFrame) -> pd.DataFrame:
    """財務サマリを as-of 結合する（開示日の翌営業日から利用可能）。"""
    if fin is None or fin.empty:
        for f in FUND_FEATURES:
            df[f] = np.nan
        return df
    f = fin.dropna(subset=["DiscDate"]).copy()
    f["avail"] = f["DiscDate"] + pd.offsets.BDay(1)
    f = f.sort_values(["avail", "DiscTime"]).drop_duplicates(["Code", "avail"], keep="last")
    f = f[["Code", "avail", "NP", "Eq", "OP", "Sales", "FEPS", "EPS", "BPS", "FNP"]]
    out = pd.merge_asof(df.sort_values("Date"), f.sort_values("avail"),
                        left_on="Date", right_on="avail", by="Code", direction="backward")
    eq = out["Eq"].where(out["Eq"] > 0)
    np_base = out["FNP"].fillna(out["NP"])  # 通期予想があれば優先（四半期累計値の歪みを避ける）
    out["roe"] = np_base / eq
    out["op_margin"] = out["OP"] / out["Sales"].where(out["Sales"] > 0)
    # 注: EPS/BPS は開示時点の株数基準。開示後に分割があると次回開示まで歪む（既知の制約）
    out["earn_yield"] = out["FEPS"].fillna(out["EPS"]) / out["C"]
    out["book_yield"] = out["BPS"] / out["C"]
    out["fcst_np_growth"] = out["FNP"] / out["NP"].where(out["NP"].abs() > 0) - 1
    return out.drop(columns=["avail", "NP", "Eq", "OP", "Sales", "FEPS", "EPS", "BPS", "FNP"])


def add_target(df: pd.DataFrame, horizon: int) -> pd.DataFrame:
    df = df.sort_values(["Code", "Date"]).copy()
    g = df.groupby("Code")["AdjO"]
    entry = g.shift(-1)
    exit_ = g.shift(-1 - horizon)
    df["fwd_ret"] = exit_ / entry - 1
    df["target"] = df.groupby("Date")["fwd_ret"].rank(pct=True)
    return df


def cross_sectional_rank(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """日付ごとに 0-1 の順位に変換（銘柄間比較のための正規化、外れ値に頑健）。"""
    df = df.copy()
    ranked = df.groupby("Date")[cols].rank(pct=True)
    df[cols] = ranked
    return df


def build_dataset(prices: pd.DataFrame, fin: pd.DataFrame, horizon: int) -> pd.DataFrame:
    df = technical(prices)
    df = fundamental(df, fin)
    df = add_target(df, horizon)
    df = cross_sectional_rank(df, FEATURES)
    return df.sort_values(["Date", "Code"]).reset_index(drop=True)
