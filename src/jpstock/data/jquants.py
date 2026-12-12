"""J-Quants API v2 プロバイダ（jquants-api-client の ClientV2 を利用）。

API キーは環境変数 JQUANTS_API_KEY で指定する。
取得できる期間・データ種別は契約プランに依存する。
"""
from __future__ import annotations

import logging

import pandas as pd

from .base import DISC_COLS, FIN_COLS, LISTED_COLS, PRICE_COLS, normalize

log = logging.getLogger(__name__)


class JQuantsProvider:
    name = "jquants"

    def __init__(self) -> None:
        import jquantsapi  # 遅延 import（sample 利用時は不要にするため）

        try:
            self.cli = jquantsapi.ClientV2()
        except ValueError as e:
            raise RuntimeError("J-Quants の API キーがありません。環境変数 JQUANTS_API_KEY を設定してください"
                               "（合成データで試す場合は --provider sample）") from e

    def listed(self, codes: list[str] | None = None) -> pd.DataFrame:
        df = self.cli.get_list()
        if codes:
            df = df[df["Code"].isin(codes)]
        return normalize(df, LISTED_COLS)

    def universe(self, market_code: str) -> list[str]:
        df = self.cli.get_list()
        return sorted(df.loc[df["Mkt"] == market_code, "Code"].astype(str).unique())

    def prices(self, codes: list[str], start: str, end: str) -> pd.DataFrame:
        frames = []
        for code in codes:
            df = self.cli.get_eq_bars_daily(code=code, from_yyyymmdd=start, to_yyyymmdd=end)
            if not df.empty:
                frames.append(df)
        if not frames:
            return normalize(pd.DataFrame(), PRICE_COLS)
        return normalize(pd.concat(frames, ignore_index=True), PRICE_COLS)

    def fin_summary(self, codes: list[str]) -> pd.DataFrame:
        frames = []
        for code in codes:
            df = self.cli.get_fin_summary(code=code)
            if not df.empty:
                frames.append(df)
        if not frames:
            return normalize(pd.DataFrame(), FIN_COLS)
        return normalize(pd.concat(frames, ignore_index=True), FIN_COLS)

    def disclosures(self, codes: list[str], start: str, end: str) -> pd.DataFrame:
        """適時開示タイトル一覧。契約プランによっては利用できないため失敗時は空を返す。"""
        frames = []
        for code in codes:
            try:
                df, _ = self.cli.get_td_list(code=code, from_date=start, to_date=end)
            except Exception as e:  # noqa: BLE001 - プラン外などで失敗しても処理継続
                log.warning("適時開示を取得できませんでした (%s): %s", code, e)
                return normalize(pd.DataFrame(), DISC_COLS)
            if not df.empty:
                frames.append(df)
        if not frames:
            return normalize(pd.DataFrame(), DISC_COLS)
        return normalize(pd.concat(frames, ignore_index=True), DISC_COLS)
