"""特徴量・目的変数の生成。

先読み（ルックアヘッド）を避けるためのルール:
  - テクニカル特徴量は当日終値までの情報のみ使用
  - 財務データは「開示日の翌営業日」から利用可能とみなす（引け後開示を考慮）
  - 目的変数は「翌営業日寄付で買い、h 営業日後の寄付で売る」リターン
  - 追加データ（信用残・空売り）も公表・開示の翌営業日から利用

特徴量グループ:
  base         テクニカル14 + 財務5（常に使用）
  margin       信用取引残高（銘柄別）
  short_sector 33業種別 空売り比率（同じ業種の銘柄は同じ値）
  short_pos    空売り残高報告（発行済株式の0.5%以上の大口空売り）
  sector_rel   同業種の中央値との差（業種内での相対的な割安度・勢い）
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TECH_FEATURES = ["ret_1", "ret_5", "ret_20", "ret_60", "ret_120", "vol_20", "vol_60",
                 "ma5_25", "ma25_75", "rsi_14", "vo_ratio", "turnover", "dist_high", "hl_range"]
FUND_FEATURES = ["roe", "op_margin", "earn_yield", "book_yield", "fcst_np_growth"]
FEATURES = TECH_FEATURES + FUND_FEATURES  # base グループ

SREL_SOURCE = ["ret_20", "ret_60", "earn_yield", "book_yield", "roe"]
FEATURE_GROUPS: dict[str, list[str]] = {
    "base": FEATURES,
    "margin": ["margin_long_to_vol", "margin_ratio", "margin_long_chg"],
    "short_sector": ["short_sector_ratio", "short_sector_chg"],
    "short_pos": ["short_pos_total", "short_pos_n"],
    "sector_rel": [f"{c}_srel" for c in SREL_SOURCE],
}
EXTRA_GROUPS = [g for g in FEATURE_GROUPS if g != "base"]
ALL_FEATURES = [f for g in FEATURE_GROUPS.values() for f in g]

# 旧仕様（週次）の信用残は公表日が記録されていない。JPX は週末時点の残高を翌週に公表するため、
# 基準日から MARGIN_PUB_LAG_BDAYS 営業日後を公表日とみなす（安全側に寄せた仮定）。
MARGIN_PUB_LAG_BDAYS = 3


def feature_list(groups: list[str] | None) -> list[str]:
    """base に指定グループを加えた特徴量名の一覧。"""
    out = list(FEATURES)
    for g in groups or []:
        if g not in FEATURE_GROUPS:
            raise ValueError(f"未知の特徴量グループ: {g}（選択肢: {', '.join(EXTRA_GROUPS)}）")
        if g != "base":
            out += FEATURE_GROUPS[g]
    return out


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


def _asof(df: pd.DataFrame, right: pd.DataFrame, on: str, by: str | None, cols: list[str],
          tolerance: pd.Timedelta | None = None) -> pd.DataFrame:
    """right の on 列（利用可能日）が当日以前の最新値を結合する。"""
    r = right.dropna(subset=[on]).sort_values(on)[([by] if by else []) + [on] + cols]
    r = r.drop_duplicates(([by] if by else []) + [on], keep="last")
    # pandas 3 は日時の精度（s/us/ns）が違うと結合できないため揃える
    r[on] = r[on].astype("datetime64[ns]")
    df = df.assign(Date=df["Date"].astype("datetime64[ns]"))
    if by:  # 文字列型の種類（object / string[python] など）も揃える
        r[by] = r[by].astype(object).where(r[by].notna(), None).astype(str)
        df[by] = df[by].astype(object).where(df[by].notna(), None).astype(str)
    kw = dict(left_on="Date", right_on=on, direction="backward", tolerance=tolerance)
    if by:
        kw["by"] = by
    out = pd.merge_asof(df.sort_values("Date"), r, **kw)
    return out.drop(columns=[on])


def margin_features(df: pd.DataFrame, margin: pd.DataFrame | None) -> pd.DataFrame:
    names = FEATURE_GROUPS["margin"]
    if margin is None or margin.empty:
        return df.assign(**{n: np.nan for n in names})
    m = margin.dropna(subset=["Date"]).sort_values(["Code", "Date"]).copy()
    pub = m["PubDate"].where(m["PubDate"].notna(), m["Date"] + pd.offsets.BDay(MARGIN_PUB_LAG_BDAYS))
    m["avail"] = pub + pd.offsets.BDay(1)
    m["margin_long_chg"] = m["LongVol"] / m.groupby("Code")["LongVol"].shift(4) - 1  # 約4週前比
    m["margin_ratio"] = np.log(m["LongVol"] / m["ShrtVol"].where(m["ShrtVol"] > 0))
    out = _asof(df, m, "avail", "Code", ["LongVol", "margin_ratio", "margin_long_chg"],
                tolerance=pd.Timedelta(days=30))
    out = out.sort_values(["Code", "Date"])
    vo20 = out.groupby("Code")["Vo"].transform(lambda s: s.rolling(20, min_periods=10).mean())
    out["margin_long_to_vol"] = out["LongVol"] / vo20.where(vo20 > 0)
    return out.drop(columns=["LongVol"])


def short_sector_features(df: pd.DataFrame, short_ratio: pd.DataFrame | None,
                          sectors: pd.Series | None) -> pd.DataFrame:
    names = FEATURE_GROUPS["short_sector"]
    if short_ratio is None or short_ratio.empty or sectors is None:
        return df.assign(**{n: np.nan for n in names})
    r = short_ratio.dropna(subset=["Date"]).sort_values(["S33", "Date"]).copy()
    short = r["ShrtWithResVa"] + r["ShrtNoResVa"]
    r["_ratio"] = short / (short + r["SellExShortVa"]).where(lambda x: x > 0)
    g = r.groupby("S33")["_ratio"]
    r["short_sector_ratio"] = g.transform(lambda s: s.rolling(5, min_periods=3).mean())
    r["short_sector_chg"] = r["short_sector_ratio"] - g.transform(lambda s: s.rolling(60, min_periods=20).mean())
    r["avail"] = r["Date"] + pd.offsets.BDay(1)
    df = df.assign(S33=df["Code"].map(sectors))
    out = _asof(df, r.drop(columns=["Date"]), "avail", "S33", names, tolerance=pd.Timedelta(days=10))
    return out.drop(columns=["S33"])


def short_pos_features(df: pd.DataFrame, short_pos: pd.DataFrame | None,
                       stale_days: int = 180) -> pd.DataFrame:
    """報告者（運用会社×ファンド）ごとの最新の空売り残高比率を合計する。

    最終報告から stale_days 日を超えた報告は失効扱い（0.5%未満に減ると報告義務が無くなるため）。
    """
    names = FEATURE_GROUPS["short_pos"]
    if short_pos is None or short_pos.empty:
        return df.assign(**{n: np.nan for n in names})
    sp = short_pos.dropna(subset=["DiscDate"]).copy()
    sp["avail"] = sp["DiscDate"] + pd.offsets.BDay(1)
    sp["who"] = sp["SSName"].fillna("") + "|" + sp["FundName"].fillna("")
    rows = []
    for code, g in sp.sort_values("avail").groupby("Code"):
        latest: dict[str, tuple[float, pd.Timestamp]] = {}
        for avail, gg in g.groupby("avail"):
            for r in gg.itertuples():
                latest[r.who] = (float(r.ShrtPosToSO), avail)
            live = [v for v, a in latest.values() if (avail - a).days <= stale_days and v >= 0.005]
            rows.append({"Code": code, "avail": avail, "short_pos_total": sum(live), "short_pos_n": len(live)})
    ev = pd.DataFrame(rows)
    out = _asof(df, ev, "avail", "Code", names, tolerance=pd.Timedelta(days=stale_days))
    # 報告が無い（または失効した）銘柄は「大口空売りなし」= 0
    out[names] = out[names].fillna(0.0)
    return out


def sector_relative(df: pd.DataFrame, sectors: pd.Series | None) -> pd.DataFrame:
    names = FEATURE_GROUPS["sector_rel"]
    if sectors is None:
        return df.assign(**{n: np.nan for n in names})
    s33 = df["Code"].map(sectors)
    for c in SREL_SOURCE:
        med = df.groupby([df["Date"], s33])[c].transform("median")
        df[f"{c}_srel"] = df[c] - med
    return df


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


def build_dataset(prices: pd.DataFrame, fin: pd.DataFrame, horizon: int,
                  extra: dict | None = None) -> pd.DataFrame:
    """全特徴量（base + 追加グループ）を作る。追加データが無いグループは NaN になる。

    extra: {"listed": ..., "margin": ..., "short_ratio": ..., "short_pos": ...}
    """
    extra = extra or {}
    listed = extra.get("listed")
    sectors = (listed.dropna(subset=["S33"]).set_index("Code")["S33"].astype(str)
               if listed is not None and not listed.empty and "S33" in listed.columns else None)
    df = technical(prices)
    df = fundamental(df, fin)
    df = margin_features(df, extra.get("margin"))
    df = short_sector_features(df, extra.get("short_ratio"), sectors)
    df = short_pos_features(df, extra.get("short_pos"))
    df = sector_relative(df, sectors)
    df = add_target(df, horizon)
    df = cross_sectional_rank(df, ALL_FEATURES)
    return df.sort_values(["Date", "Code"]).reset_index(drop=True)


def group_coverage(ds: pd.DataFrame) -> dict[str, float]:
    """各グループで値が入っている割合（データ未取得の検出用）。"""
    return {g: float(ds[cols].notna().any(axis=1).mean()) for g, cols in FEATURE_GROUPS.items()}
