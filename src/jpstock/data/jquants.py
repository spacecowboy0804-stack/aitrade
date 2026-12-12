"""J-Quants API v2 プロバイダ（jquants-api-client の ClientV2 を利用）。

API キーは環境変数 JQUANTS_API_KEY で指定する。
取得できる期間・データ種別は契約プランに依存する。
"""
from __future__ import annotations

import logging

import pandas as pd

from .base import (DISC_COLS, FIN_COLS, LISTED_COLS, MARGIN_COLS, PRICE_COLS, SHORT_POS_COLS,
                   SHORT_RATIO_COLS, normalize)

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

    # --- 追加データ（契約プランによっては取得不可。失敗時は空で継続） -------------
    def _collect(self, label: str, cols: list[str], calls) -> pd.DataFrame:
        frames = []
        for key, fn in calls:
            try:
                df = fn()
            except Exception as e:  # noqa: BLE001
                log.warning("%sを取得できませんでした (%s): %s", label, key, e)
                return normalize(pd.DataFrame(), cols)
            if df is not None and not df.empty:
                frames.append(df)
        if not frames:
            return normalize(pd.DataFrame(), cols)
        return normalize(pd.concat(frames, ignore_index=True), cols)

    def margin(self, codes: list[str], start: str, end: str) -> pd.DataFrame:
        return self._collect("信用取引残高", MARGIN_COLS, [
            (c, lambda c=c: self.cli.get_mkt_margin_interest(code=c, from_yyyymmdd=start, to_yyyymmdd=end))
            for c in codes])

    def short_ratio(self, sectors: list[str], start: str, end: str) -> pd.DataFrame:
        return self._collect("業種別空売り比率", SHORT_RATIO_COLS, [
            (s, lambda s=s: self.cli.get_mkt_short_ratio(sector_33_code=s, from_yyyymmdd=start, to_yyyymmdd=end))
            for s in sectors])

    def short_positions(self, codes: list[str], start: str, end: str) -> pd.DataFrame:
        return self._collect("空売り残高報告", SHORT_POS_COLS, [
            (c, lambda c=c: self.cli.get_mkt_short_sale_report(code=c, disclosed_date_from=start, disclosed_date_to=end))
            for c in codes])
