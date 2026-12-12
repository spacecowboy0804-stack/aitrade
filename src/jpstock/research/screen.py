"""銘柄スクリーニング（条件による絞り込み。将来の値上がりを予測するものではない）。

指標の定義（すべて J-Quants の財務サマリと株価から自前で計算）:
  時価総額       終値 × (期末発行済株式数 − 期末自己株式数)
  予想PER        終値 ÷ 会社予想EPS（予想EPSが0以下なら欠損）
  PBR            終値 ÷ BPS（直近開示）
  実績ROE        直近通期の純利益 ÷ 直近通期末の純資産
  予想ROE        会社予想純利益 ÷ 直近開示の純資産
  自己資本比率   純資産 ÷ 総資産（直近開示）
  予想配当利回り 会社予想の年間配当 ÷ 終値（予想が無ければ実績）
  予想営業利益率 会社予想営業利益 ÷ 会社予想売上高
  予想純利益成長率 会社予想純利益 ÷ 直近通期純利益 − 1
  売買代金       取得した直近数日の平均（流動性の目安）
連結の値が無い会社は単体（NC*）の値で補う。純資産は J-Quants の Eq（純資産）を使うため、
非支配株主持分を含む場合があり、一般的な ROE・自己資本比率と多少ずれることがある。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

METRIC_LABELS = {
    "market_cap": "時価総額(億円)", "per": "予想PER", "pbr": "PBR", "roe": "実績ROE",
    "roe_fcst": "予想ROE", "equity_ratio": "自己資本比率", "div_yield": "予想配当利回り",
    "op_margin": "予想営業利益率", "np_growth": "予想純利益成長率", "turnover": "売買代金(億円/日)",
}

# (列, 比較, config のキー)
CRITERIA = [
    ("market_cap", ">=", "min_market_cap"),
    ("turnover", ">=", "min_turnover"),
    ("per", "<=", "max_per"),
    ("pbr", "<=", "max_pbr"),
    ("roe", ">=", "min_roe"),
    ("equity_ratio", ">=", "min_equity_ratio"),
    ("div_yield", ">=", "min_div_yield"),
]

_NC = {"Sales": "NCSales", "OP": "NCOP", "NP": "NCNP", "EPS": "NCEPS", "TA": "NCTA", "Eq": "NCEq",
       "BPS": "NCBPS", "FSales": "FNCSales", "FOP": "FNCOP", "FNP": "FNCNP", "FEPS": "FNCEPS"}
_KEEP = ["Sales", "OP", "NP", "EPS", "TA", "Eq", "BPS", "DivAnn", "FSales", "FOP", "FNP", "FEPS",
         "FDivAnn", "ShOutFY", "TrShFY"]


def _pos(s: pd.Series) -> pd.Series:
    return s.where(s > 0)


def latest_fundamentals(fin: pd.DataFrame) -> pd.DataFrame:
    """銘柄ごとに、各項目の「最後に開示された値」を集める（項目ごとに前方補完）。"""
    f = fin.copy()
    for c in _KEEP + ["NP", "Eq"]:
        if c not in f.columns:
            f[c] = float("nan")  # 列が無い＝データなし（欠損扱い）
    for k, nc in _NC.items():
        if k in f.columns and nc in f.columns:
            f[k] = f[k].fillna(f[nc])
    f = f.sort_values(["Code", "DiscDate", "DiscTime"])
    latest = f.groupby("Code")[_KEEP].agg("last")  # last は欠損を飛ばして最後の値
    latest["DiscDate"] = f.groupby("Code")["DiscDate"].max()
    fy = f[f["DocType"].astype(str).str.contains("FY", na=False)]
    fy_last = fy.groupby("Code")[["NP", "Eq"]].agg("last").add_prefix("FY_")
    return latest.join(fy_last, how="left")


def compute_metrics(prices: pd.DataFrame, fin: pd.DataFrame, listed: pd.DataFrame) -> pd.DataFrame:
    if prices.empty:
        raise ValueError("株価データがありません")
    last_date = prices["Date"].max()
    px = prices[prices["Date"] == last_date].set_index("Code")[["C"]]
    px["turnover"] = prices.groupby("Code")["Va"].mean() / 1e8
    df = px.join(latest_fundamentals(fin) if not fin.empty else pd.DataFrame(), how="left")
    c = df["C"]
    shares = df["ShOutFY"] - df["TrShFY"].fillna(0)
    df["market_cap"] = c * _pos(shares) / 1e8
    df["per"] = c / _pos(df["FEPS"])
    df["pbr"] = c / _pos(df["BPS"])
    df["roe"] = df["FY_NP"] / _pos(df["FY_Eq"])
    df["roe_fcst"] = df["FNP"] / _pos(df["Eq"])
    df["equity_ratio"] = df["Eq"] / _pos(df["TA"])
    df["div_yield"] = df["FDivAnn"].fillna(df["DivAnn"]) / _pos(c)
    df["op_margin"] = df["FOP"] / _pos(df["FSales"])
    df["np_growth"] = df["FNP"] / df["FY_NP"].where(df["FY_NP"] > 0) - 1
    df = df.replace([np.inf, -np.inf], np.nan)
    info = listed.drop_duplicates("Code", keep="last").set_index("Code")[["CoName", "S33Nm", "Mkt", "MktNm"]]
    out = df.join(info, how="left").reset_index().rename(columns={"index": "Code"})
    out["price_date"] = last_date
    out = out.rename(columns={"DiscDate": "fin_date"})
    cols = ["Code", "CoName", "S33Nm", "Mkt", "MktNm", "C", *METRIC_LABELS, "fin_date", "price_date"]
    return out[cols]


def apply_filters(df: pd.DataFrame, crit: dict, markets: list[str] | None = None,
                  sectors: list[str] | None = None) -> pd.DataFrame:
    """条件を満たす銘柄。条件の項目が欠損している銘柄は除外する（判断できないため）。"""
    m = pd.Series(True, index=df.index)
    if markets:
        m &= df["Mkt"].isin(markets)
    if sectors:
        m &= df["S33Nm"].isin(sectors)
    for col, op, key in CRITERIA:
        v = crit.get(key)
        if v is None:
            continue
        m &= (df[col] >= v) if op == ">=" else (df[col] <= v)
    return df[m]
