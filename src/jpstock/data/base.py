"""データ取得の共通インターフェース。

すべてのプロバイダは以下の列を持つ DataFrame を返す（J-Quants v2 の列名に準拠）。

prices:       Date, Code, O, H, L, C, Vo, Va, AdjFactor, AdjO, AdjH, AdjL, AdjC, AdjVo
listed:       Code, CoName, S33Nm, MktNm
fin_summary:  DiscDate, DiscTime, Code, DocType, Sales, OP, NP, EPS, BPS, Eq, FSales, FOP, FNP, FEPS
disclosures:  DiscDate, DiscTime, Code, Title   （適時開示タイトル。取得不可なら空）
"""
from __future__ import annotations

from typing import Protocol

import pandas as pd

PRICE_COLS = ["Date", "Code", "O", "H", "L", "C", "Vo", "Va",
              "AdjFactor", "AdjO", "AdjH", "AdjL", "AdjC", "AdjVo"]
LISTED_COLS = ["Code", "CoName", "S33Nm", "MktNm"]
FIN_COLS = ["DiscDate", "DiscTime", "Code", "DocType", "Sales", "OP", "NP",
            "EPS", "BPS", "Eq", "FSales", "FOP", "FNP", "FEPS"]
DISC_COLS = ["DiscDate", "DiscTime", "Code", "Title"]


class DataProvider(Protocol):
    name: str

    def listed(self, codes: list[str] | None = None) -> pd.DataFrame: ...

    def prices(self, codes: list[str], start: str, end: str) -> pd.DataFrame: ...

    def fin_summary(self, codes: list[str]) -> pd.DataFrame: ...

    def disclosures(self, codes: list[str], start: str, end: str) -> pd.DataFrame: ...


def normalize(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """不足列を NaN で補い、列順を揃え、数値・日付型に変換する。"""
    df = df.copy()
    for c in cols:
        if c not in df.columns:
            df[c] = pd.NA
    df = df[cols]
    for c in df.columns:
        if c in ("Date", "DiscDate"):
            df[c] = pd.to_datetime(df[c], errors="coerce")
        elif c in ("Code", "CoName", "S33Nm", "MktNm", "DocType", "DiscTime", "Title"):
            df[c] = df[c].astype("string")
        else:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def get_provider(name: str) -> DataProvider:
    if name == "jquants":
        from .jquants import JQuantsProvider
        return JQuantsProvider()
    if name == "sample":
        from .sample import SampleProvider
        return SampleProvider()
    raise ValueError(f"未知のデータプロバイダ: {name}")
