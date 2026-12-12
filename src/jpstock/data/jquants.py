"""J-Quants API v2 プロバイダ（jquants-api-client の ClientV2 を利用）。

API キーは環境変数 JQUANTS_API_KEY で指定する。
取得できる期間・データ種別は契約プランに依存する。

レートリミット（https://jpx-jquants.com/ja/spec/rate-limits ）:
  Free 5 / Light 60 / Standard 120 / Premium 500 リクエスト/分。超過すると 429 が返り、
  大幅な超過が続くと 5 分程度アクセスが遮断されることがある。
  そのため全リクエストの間隔を自前で空け、429 の場合は待ってから再試行する。
"""
from __future__ import annotations

import logging
import threading
import time

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util import Retry

from .base import (DISC_COLS, FIN_COLS, LISTED_COLS, MARGIN_COLS, PRICE_COLS, SCR_FIN_COLS,
                   SHORT_POS_COLS, SHORT_RATIO_COLS, normalize)

log = logging.getLogger(__name__)


class ThrottledSession(requests.Session):
    """リクエスト間隔を空け、429 では待って再試行する Session。"""

    def __init__(self, requests_per_minute: float, wait_on_429: float = 65.0, max_429_retries: int = 3):
        super().__init__()
        # 上限ぴったりだと境界で超えることがあるため 1 割余裕を持たせる
        self.interval = 60.0 / requests_per_minute * 1.1
        self.wait_on_429 = wait_on_429
        self.max_429_retries = max_429_retries
        self._lock = threading.Lock()
        self._last = 0.0
        self.count = 0
        # 5xx のみ urllib3 で再試行（429 は自前で扱う。即時再試行はかえって制限を悪化させる）
        retry = Retry(total=3, backoff_factor=2, status_forcelist=[500, 502, 503, 504],
                      allowed_methods=["GET"], respect_retry_after_header=True)
        self.mount("https://", HTTPAdapter(max_retries=retry))

    def _wait_turn(self) -> None:
        with self._lock:
            delay = self._last + self.interval - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            self._last = time.monotonic()

    def request(self, method, url, *args, **kwargs):  # noqa: D401
        for attempt in range(self.max_429_retries + 1):
            self._wait_turn()
            resp = super().request(method, url, *args, **kwargs)
            self.count += 1
            if resp.status_code != 429:
                return resp
            log.warning("J-Quants のレートリミットに達しました。%d 秒待って再試行します (%d/%d)",
                        int(self.wait_on_429), attempt + 1, self.max_429_retries)
            time.sleep(self.wait_on_429)
        return resp


class JQuantsProvider:
    name = "jquants"

    def __init__(self, requests_per_minute: float = 5) -> None:
        import jquantsapi  # 遅延 import（sample 利用時は不要にするため）

        try:
            self.cli = jquantsapi.ClientV2()
        except ValueError as e:
            raise RuntimeError("J-Quants の API キーがありません。環境変数 JQUANTS_API_KEY を設定してください"
                               "（合成データで試す場合は --provider sample）") from e
        self.session = ThrottledSession(requests_per_minute)
        if hasattr(self.cli, "_session"):
            # ライブラリ内部の Session を差し替えて、全リクエスト（ページ送り含む）を間隔制御する
            self.cli._session = self.session
        else:
            log.warning("jquants-api-client の内部構造が想定と異なるため、リクエスト間隔の制御が効きません")

    def listed(self, codes: list[str] | None = None) -> pd.DataFrame:
        df = self.cli.get_list()
        if codes:
            df = df[df["Code"].isin(codes)]
        return normalize(df, LISTED_COLS)

    def universe(self, market_code: str) -> list[str]:
        df = self.cli.get_list()
        return sorted(df.loc[df["Mkt"] == market_code, "Code"].astype(str).unique())

    # 以下はすべて 1 銘柄（1 業種）ずつ呼ばれる想定。エラーはそのまま送出し、
    # 呼び出し側（pipeline.fetch）が「契約プラン外」か「それ以外」かを判断する。
    @staticmethod
    def _concat(frames: list[pd.DataFrame], cols: list[str]) -> pd.DataFrame:
        frames = [f for f in frames if f is not None and not f.empty]
        return normalize(pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(), cols)

    def prices(self, codes: list[str], start: str, end: str) -> pd.DataFrame:
        return self._concat([self.cli.get_eq_bars_daily(code=c, from_yyyymmdd=start, to_yyyymmdd=end)
                             for c in codes], PRICE_COLS)

    def fin_summary(self, codes: list[str]) -> pd.DataFrame:
        return self._concat([self.cli.get_fin_summary(code=c) for c in codes], FIN_COLS)

    def disclosures(self, codes: list[str], start: str, end: str) -> pd.DataFrame:
        return self._concat([self.cli.get_td_list(code=c, from_date=start, to_date=end)[0] for c in codes],
                            DISC_COLS)

    def margin(self, codes: list[str], start: str, end: str) -> pd.DataFrame:
        return self._concat([self.cli.get_mkt_margin_interest(code=c, from_yyyymmdd=start, to_yyyymmdd=end)
                             for c in codes], MARGIN_COLS)

    def short_ratio(self, sectors: list[str], start: str, end: str) -> pd.DataFrame:
        return self._concat([self.cli.get_mkt_short_ratio(sector_33_code=s, from_yyyymmdd=start, to_yyyymmdd=end)
                             for s in sectors], SHORT_RATIO_COLS)

    def short_positions(self, codes: list[str], start: str, end: str) -> pd.DataFrame:
        return self._concat([self.cli.get_mkt_short_sale_report(code=c, disclosed_date_from=start,
                                                                disclosed_date_to=end) for c in codes],
                            SHORT_POS_COLS)

    # --- スクリーニング用（日付単位で全銘柄） ---------------------------------
    def all_listed(self) -> pd.DataFrame:
        return normalize(self.cli.get_list(), LISTED_COLS)

    def prices_on(self, date: str) -> pd.DataFrame:
        return normalize(self.cli.get_eq_bars_daily(date_yyyymmdd=date), PRICE_COLS)

    def fin_on(self, date: str) -> pd.DataFrame:
        return normalize(self.cli.get_fin_summary(date_yyyymmdd=date), SCR_FIN_COLS)
