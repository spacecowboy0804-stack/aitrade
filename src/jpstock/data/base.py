"""データ取得の共通インターフェース。

すべてのプロバイダは以下の列を持つ DataFrame を返す（J-Quants v2 の列名に準拠）。

prices:       Date, Code, O, H, L, C, Vo, Va, AdjFactor, AdjO, AdjH, AdjL, AdjC, AdjVo
listed:       Code, CoName, S33Nm, MktNm
fin_summary:  DiscDate, DiscTime, Code, DocType, Sales, OP, NP, EPS, BPS, Eq, FSales, FOP, FNP, FEPS
disclosures:  DiscDate, DiscTime, Code, Title   （適時開示タイトル。取得不可なら空）
margin:       PubDate, Date, Code, ShrtVol, LongVol （信用取引残高。株数）
short_ratio:  Date, S33, SellExShortVa, ShrtWithResVa, ShrtNoResVa （33業種別 空売り比率の元データ。売買代金）
short_pos:    DiscDate, CalcDate, Code, SSName, FundName, ShrtPosToSO （空売り残高報告。発行済株式比）

追加データ（margin / short_ratio / short_pos）は契約プランで取得できない場合があり、
その場合プロバイダは空の DataFrame を返す。
"""
from __future__ import annotations

from typing import Protocol

import pandas as pd

PRICE_COLS = ["Date", "Code", "O", "H", "L", "C", "Vo", "Va",
              "AdjFactor", "AdjO", "AdjH", "AdjL", "AdjC", "AdjVo"]
LISTED_COLS = ["Code", "CoName", "S33", "S33Nm", "Mkt", "MktNm"]
FIN_COLS = ["DiscDate", "DiscTime", "Code", "DocType", "Sales", "OP", "NP",
            "EPS", "BPS", "Eq", "FSales", "FOP", "FNP", "FEPS"]
DISC_COLS = ["DiscDate", "DiscTime", "Code", "Title"]
MARGIN_COLS = ["PubDate", "Date", "Code", "ShrtVol", "LongVol"]
SHORT_RATIO_COLS = ["Date", "S33", "SellExShortVa", "ShrtWithResVa", "ShrtNoResVa"]
SHORT_POS_COLS = ["DiscDate", "CalcDate", "Code", "SSName", "FundName", "ShrtPosToSO"]
# スクリーニング用の財務サマリ（連結が無い会社は単体 NC* で補う）
SCR_FIN_COLS = ["DiscDate", "DiscTime", "Code", "DocType", "CurPerEn", "CurFYEn",
                "Sales", "OP", "NP", "EPS", "TA", "Eq", "BPS", "DivAnn",
                "FSales", "FOP", "FNP", "FEPS", "FDivAnn", "ShOutFY", "TrShFY",
                "NCSales", "NCOP", "NCNP", "NCEPS", "NCTA", "NCEq", "NCBPS",
                "FNCSales", "FNCOP", "FNCNP", "FNCEPS"]
DATE_FIELDS = {"Date", "DiscDate", "PubDate", "CalcDate", "CurPerEn", "CurFYEn"}
STR_FIELDS = {"Code", "CoName", "S33", "S33Nm", "Mkt", "MktNm", "DocType", "DiscTime", "Title", "SSName", "FundName"}


class DataProvider(Protocol):
    name: str

    def listed(self, codes: list[str] | None = None) -> pd.DataFrame: ...

    def prices(self, codes: list[str], start: str, end: str) -> pd.DataFrame: ...

    def fin_summary(self, codes: list[str]) -> pd.DataFrame: ...

    def disclosures(self, codes: list[str], start: str, end: str) -> pd.DataFrame: ...

    def margin(self, codes: list[str], start: str, end: str) -> pd.DataFrame: ...

    def short_ratio(self, sectors: list[str], start: str, end: str) -> pd.DataFrame: ...

    def short_positions(self, codes: list[str], start: str, end: str) -> pd.DataFrame: ...

    # スクリーニング用（1日分の全銘柄をまとめて取得。リクエスト数を抑えるため）
    def all_listed(self) -> pd.DataFrame: ...

    def prices_on(self, date: str) -> pd.DataFrame: ...

    def fin_on(self, date: str) -> pd.DataFrame: ...


def normalize(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """不足列を NaN で補い、列順を揃え、数値・日付型に変換する。"""
    df = df.copy()
    for c in cols:
        if c not in df.columns:
            df[c] = pd.NA
    df = df[cols]
    for c in df.columns:
        if c in DATE_FIELDS:
            df[c] = pd.to_datetime(df[c], errors="coerce")
        elif c in STR_FIELDS:
            df[c] = df[c].astype("string")
        else:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def get_provider(name: str, requests_per_minute: float = 5) -> DataProvider:
    if name == "jquants":
        from .jquants import JQuantsProvider
        return JQuantsProvider(requests_per_minute)
    if name == "sample":
        from .sample import SampleProvider
        return SampleProvider()
    raise ValueError(f"未知のデータプロバイダ: {name}")
