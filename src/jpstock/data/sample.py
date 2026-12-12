"""動作確認用の合成データプロバイダ。

**実在銘柄・実データではありません。** API キーなしでパイプライン全体を
試すためのもので、ML が学習できるよう以下の構造を意図的に埋め込んでいる。
  - 銘柄固有の「収益性 (ROE)」が高いほど将来リターンがわずかに高い
  - 短期（5日）リターンには弱い反転傾向がある
  - 信用買い残が出来高に比べて多い銘柄ほど将来リターンがわずかに低い（需給の重し）
  - 業種別空売り比率・空売り残高報告には **信号を入れていない**（効かない特徴量の検出確認用）
1 銘柄 (SYN07) には 1:2 の株式分割を入れ、調整係数の処理を検証できるようにしている。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import (DISC_COLS, FIN_COLS, LISTED_COLS, MARGIN_COLS, PRICE_COLS, SCR_FIN_COLS,
                   SHORT_POS_COLS, SHORT_RATIO_COLS, normalize)

N_STOCKS = 30
SECTORS = [("3650", "電気機器"), ("3700", "輸送用機器"), ("5250", "情報・通信業"),
           ("7050", "銀行業"), ("3250", "医薬品"), ("3200", "化学")]


class SampleProvider:
    name = "sample"

    def __init__(self, seed: int = 42, n_stocks: int = N_STOCKS,
                 start: str = "2021-01-04", n_days: int = 1000) -> None:
        self.codes = [f"SYN{i:02d}" for i in range(1, n_stocks + 1)]
        rng = np.random.default_rng(seed)
        self.dates = pd.bdate_range(start, periods=n_days)
        self.quality = dict(zip(self.codes, rng.normal(0.08, 0.05, n_stocks)))  # ROE
        # 信用買い残の水準（20日平均出来高の何倍か）。時間とともにゆっくり変動する
        self.margin_level = {c: np.clip(rng.lognormal(0.5, 0.5) * np.exp(np.cumsum(rng.normal(0, 0.03, n_days))),
                                        0.2, 20) for c in self.codes}
        self._prices = self._gen_prices(rng)
        self._fin = self._gen_fin(rng)
        self._margin = self._gen_margin(rng)
        self._short_ratio = self._gen_short_ratio(rng)
        self._short_pos = self._gen_short_pos(rng)

    # ------------------------------------------------------------------
    def _gen_prices(self, rng: np.random.Generator) -> pd.DataFrame:
        n_days, frames = len(self.dates), []
        mkt = rng.normal(0.0003, 0.011, n_days)
        for code in self.codes:
            beta = rng.uniform(0.6, 1.4)
            q = self.quality[code]
            eps = rng.normal(0, 0.017, n_days)
            r = np.zeros(n_days)
            ml = np.log(self.margin_level[code])
            for t in range(n_days):
                rev = -0.04 * r[max(0, t - 5):t].sum() / 5 if t >= 5 else 0.0
                # 信用残の効果は「公表済み」の水準（約1週間前）に依存させる
                mgn = -0.0006 * (ml[max(0, t - 7)] - 0.5)
                r[t] = beta * mkt[t] + 0.004 * (q - 0.08) + mgn + rev + eps[t]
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
                    "FEPS": np_ * 1.03 / shares, "TA": eq / rng.uniform(0.3, 0.7),
                    "DivAnn": np_ / shares * 0.3, "FDivAnn": np_ / shares * 0.32,
                    "ShOutFY": shares, "TrShFY": shares * 0.02,
                })
                eq *= 1 + roe / 4
        self._fin_full = normalize(pd.DataFrame(rows), SCR_FIN_COLS)
        return normalize(pd.DataFrame(rows), FIN_COLS)

    def _gen_margin(self, rng: np.random.Generator) -> pd.DataFrame:
        """週次（金曜時点）の信用残。公表日は翌週第2営業日相当（PubDate は旧仕様に合わせ空）。"""
        p = self._prices
        rows = []
        fridays = [i for i, d in enumerate(self.dates) if d.weekday() == 4]
        for code in self.codes:
            vo = p.loc[p["Code"] == code, "Vo"].rolling(20, min_periods=1).mean().to_numpy()
            lvl = self.margin_level[code]
            for i in fridays:
                long_v = vo[i] * lvl[i] * rng.lognormal(0, 0.05)
                rows.append({"PubDate": pd.NaT, "Date": self.dates[i], "Code": code,
                             "LongVol": round(long_v), "ShrtVol": round(long_v / rng.uniform(1.5, 8))})
        return normalize(pd.DataFrame(rows), MARGIN_COLS)

    def _gen_short_ratio(self, rng: np.random.Generator) -> pd.DataFrame:
        rows = []
        for s33, _ in SECTORS:
            base = rng.uniform(0.35, 0.45)
            for d in self.dates:
                tot = rng.uniform(1e11, 3e11)
                ratio = np.clip(base + rng.normal(0, 0.03), 0.2, 0.6)
                rows.append({"Date": d, "S33": s33, "SellExShortVa": tot * (1 - ratio),
                             "ShrtWithResVa": tot * ratio * 0.8, "ShrtNoResVa": tot * ratio * 0.2})
        return normalize(pd.DataFrame(rows), SHORT_RATIO_COLS)

    def _gen_short_pos(self, rng: np.random.Generator) -> pd.DataFrame:
        rows = []
        funds = ["Fund A", "Fund B", "Fund C", "Fund D"]
        for code in self.codes:
            for _ in range(rng.integers(0, 15)):
                i = int(rng.integers(0, len(self.dates) - 3))
                rows.append({"DiscDate": self.dates[i + 2], "CalcDate": self.dates[i], "Code": code,
                             "SSName": "合成ファンド運用会社", "FundName": rng.choice(funds),
                             "ShrtPosToSO": round(float(rng.uniform(0.003, 0.02)), 4)})
        return normalize(pd.DataFrame(rows), SHORT_POS_COLS)

    # ------------------------------------------------------------------
    def listed(self, codes: list[str] | None = None) -> pd.DataFrame:
        df = pd.DataFrame({
            "Code": self.codes,
            "CoName": [f"サンプル銘柄{c[3:]}（合成データ）" for c in self.codes],
            "S33": [SECTORS[i % len(SECTORS)][0] for i in range(len(self.codes))],
            "S33Nm": [SECTORS[i % len(SECTORS)][1] for i in range(len(self.codes))],
            "Mkt": "0111", "MktNm": "サンプル市場",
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

    def margin(self, codes: list[str], start: str, end: str) -> pd.DataFrame:
        m = self._margin
        return m[m["Code"].isin(codes) & m["Date"].between(pd.Timestamp(start), pd.Timestamp(end))].reset_index(drop=True)

    def short_ratio(self, sectors: list[str], start: str, end: str) -> pd.DataFrame:
        r = self._short_ratio
        return r[r["S33"].isin(sectors) & r["Date"].between(pd.Timestamp(start), pd.Timestamp(end))].reset_index(drop=True)

    def short_positions(self, codes: list[str], start: str, end: str) -> pd.DataFrame:
        s = self._short_pos
        return s[s["Code"].isin(codes) & s["DiscDate"].between(pd.Timestamp(start), pd.Timestamp(end))].reset_index(drop=True)

    def all_listed(self) -> pd.DataFrame:
        return self.listed()

    def prices_on(self, date: str) -> pd.DataFrame:
        p = self._prices
        return p[p["Date"] == pd.Timestamp(date)].reset_index(drop=True)

    def fin_on(self, date: str) -> pd.DataFrame:
        f = self._fin_full
        return f[f["DiscDate"] == pd.Timestamp(date)].reset_index(drop=True)
