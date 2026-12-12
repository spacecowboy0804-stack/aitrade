"""動作確認用の合成データプロバイダ。

**実在銘柄・実データではありません。** API キーなしでパイプライン全体を
試すためのもので、ML が学習できるよう以下の構造を意図的に埋め込んでいる。
  - 銘柄固有の「収益性 (ROE)」が高いほど将来リターンがわずかに高い
  - 短期（5日）リターンには弱い反転傾向がある
1 銘柄 (SYN07) には 1:2 の株式分割を入れ、調整係数の処理を検証できるようにしている。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import DISC_COLS, FIN_COLS, LISTED_COLS, PRICE_COLS, normalize

N_STOCKS = 30
SECTORS = ["電気機器", "輸送用機器", "情報・通信業", "銀行業", "医薬品", "化学"]


class SampleProvider:
    name = "sample"

    def __init__(self, seed: int = 42, n_stocks: int = N_STOCKS,
                 start: str = "2021-01-04", n_days: int = 1000) -> None:
        self.codes = [f"SYN{i:02d}" for i in range(1, n_stocks + 1)]
        rng = np.random.default_rng(seed)
        self.dates = pd.bdate_range(start, periods=n_days)
        self.quality = dict(zip(self.codes, rng.normal(0.08, 0.05, n_stocks)))  # ROE
        self._prices = self._gen_prices(rng)
        self._fin = self._gen_fin(rng)

    # ------------------------------------------------------------------
    def _gen_prices(self, rng: np.random.Generator) -> pd.DataFrame:
        n_days, frames = len(self.dates), []
        mkt = rng.normal(0.0003, 0.011, n_days)
        for code in self.codes:
            beta = rng.uniform(0.6, 1.4)
            q = self.quality[code]
            eps = rng.normal(0, 0.017, n_days)
            r = np.zeros(n_days)
            for t in range(n_days):
                rev = -0.04 * r[max(0, t - 5):t].sum() / 5 if t >= 5 else 0.0
                r[t] = beta * mkt[t] + 0.004 * (q - 0.08) + rev + eps[t]
            adj_c = 1000 * rng.uniform(0.5, 5) * np.exp(np.cumsum(r))
            adj_o = adj_c / np.exp(rng.normal(0, 0.005, n_days))
            adj_h = np.maximum(adj_o, adj_c) * (1 + np.abs(rng.normal(0, 0.006, n_days)))
            adj_l = np.minimum(adj_o, adj_c) * (1 - np.abs(rng.normal(0, 0.006, n_days)))
            vol = rng.lognormal(12, 0.4, n_days)
            factor = np.ones(n_days)
            mult = np.ones(n_days)  # raw = adj * mult
            if code == "SYN07":  # 1:2 分割
                s = n_days // 2
                factor[s] = 0.5
                mult[:s] = 2.0
            df = pd.DataFrame({
                "Date": self.dates, "Code": code,
                "O": adj_o * mult, "H": adj_h * mult, "L": adj_l * mult, "C": adj_c * mult,
                "Vo": vol / mult, "AdjFactor": factor,
                "AdjO": adj_o, "AdjH": adj_h, "AdjL": adj_l, "AdjC": adj_c, "AdjVo": vol,
            })
            df["Va"] = df["C"] * df["Vo"]
            frames.append(df)
        return normalize(pd.concat(frames, ignore_index=True), PRICE_COLS)

    def _gen_fin(self, rng: np.random.Generator) -> pd.DataFrame:
        rows = []
        for code in self.codes:
            shares = rng.uniform(1e8, 1e9)
            eq = rng.uniform(1e11, 1e12)
            q = self.quality[code]
            for k, d in enumerate(self.dates[40::63]):
                roe = q + rng.normal(0, 0.01)
                np_ = eq * roe
                sales = np_ / rng.uniform(0.05, 0.12)
                rows.append({
                    "DiscDate": d, "DiscTime": "15:00", "Code": code,
                    "DocType": "FYFinancialStatements_Consolidated_JP" if k % 4 == 3
                    else "QuarterlyFinancialStatements_Consolidated_JP",
                    "Sales": sales, "OP": sales * rng.uniform(0.06, 0.15), "NP": np_,
                    "EPS": np_ / shares, "BPS": eq / shares, "Eq": eq,
                    "FSales": sales * 1.03, "FOP": sales * 0.1, "FNP": np_ * 1.03,
                    "FEPS": np_ * 1.03 / shares,
                })
                eq *= 1 + roe / 4
        return normalize(pd.DataFrame(rows), FIN_COLS)

    # ------------------------------------------------------------------
    def listed(self, codes: list[str] | None = None) -> pd.DataFrame:
        df = pd.DataFrame({
            "Code": self.codes,
            "CoName": [f"サンプル銘柄{c[3:]}（合成データ）" for c in self.codes],
            "S33Nm": [SECTORS[i % len(SECTORS)] for i in range(len(self.codes))],
            "MktNm": "サンプル市場",
        })
        if codes:
            df = df[df["Code"].isin(codes)]
        return normalize(df, LISTED_COLS)

    def universe(self, market_code: str) -> list[str]:  # noqa: ARG002
        return list(self.codes)

    def prices(self, codes: list[str], start: str, end: str) -> pd.DataFrame:
        p = self._prices
        m = p["Code"].isin(codes) & (p["Date"] >= pd.Timestamp(start)) & (p["Date"] <= pd.Timestamp(end))
        return p[m].reset_index(drop=True)

    def fin_summary(self, codes: list[str]) -> pd.DataFrame:
        return self._fin[self._fin["Code"].isin(codes)].reset_index(drop=True)

    def disclosures(self, codes: list[str], start: str, end: str) -> pd.DataFrame:
        f = self._fin[self._fin["Code"].isin(codes)]
        f = f[(f["DiscDate"] >= pd.Timestamp(start)) & (f["DiscDate"] <= pd.Timestamp(end))]
        df = pd.DataFrame({
            "DiscDate": f["DiscDate"], "DiscTime": f["DiscTime"], "Code": f["Code"],
            "Title": "決算短信〔日本基準〕（連結）（合成データ）",
        })
        return normalize(df, DISC_COLS)
