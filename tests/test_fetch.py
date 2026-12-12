"""データ取得（レート制御・途中保存・再開・プラン外の扱い）のテスト。API は呼ばない。"""
import time
from types import SimpleNamespace

import pandas as pd
import pytest
import requests

from jpstock import pipeline
from jpstock.config import Config
from jpstock.data.jquants import ThrottledSession
from jpstock.store import Store


def fake_resp(code):
    r = requests.Response()
    r.status_code = code
    return r


def test_throttle_spaces_requests_and_retries_429(monkeypatch):
    seq = [429, 200, 200]
    monkeypatch.setattr(requests.Session, "request", lambda self, *a, **k: fake_resp(seq.pop(0)))
    s = ThrottledSession(requests_per_minute=600, wait_on_429=0)  # 間隔 0.11 秒
    t0 = time.monotonic()
    assert s.get("https://example.invalid").status_code == 200  # 429 → 再試行で 200
    assert s.get("https://example.invalid").status_code == 200
    assert s.count == 3
    assert time.monotonic() - t0 >= 0.2  # 3回で間隔2つ分以上


class FakeProv:
    """prices は失敗回数を指定でき、margin はプラン外エラーを返す。"""

    def __init__(self, fail_price_at=None):
        self.fail_price_at, self.calls = fail_price_at, []

    def universe(self, m):
        return []

    def listed(self, codes):
        return pd.DataFrame({"Code": codes, "CoName": codes, "S33": "0050", "S33Nm": "x", "MktNm": "y"})

    def _price(self, c):
        return pd.DataFrame({"Date": pd.to_datetime(["2024-01-04"]), "Code": [c], "C": [1.0]})

    def prices(self, codes, start, end):
        c = codes[0]
        self.calls.append(("prices", c))
        if c == self.fail_price_at:
            raise requests.exceptions.ConnectionError("boom")
        return self._price(c)

    def fin_summary(self, codes):
        return pd.DataFrame()

    def disclosures(self, codes, s, e):
        err = requests.exceptions.HTTPError("403 plan")
        err.response = fake_resp(403)
        raise err

    margin = short_positions = lambda self, codes, s, e: pd.DataFrame()

    def short_ratio(self, sectors, s, e):
        return pd.DataFrame()


@pytest.fixture
def cfg(tmp_path):
    c = Config(base_dir=tmp_path)
    c.data.provider = "fake"
    c.data.codes = [f"C{i}" for i in range(12)]
    c.data.start_date, c.data.end_date = "2024-01-01", "2024-12-31"
    return c


def test_fetch_saves_progress_and_resumes(cfg, monkeypatch):
    prov = FakeProv(fail_price_at="C7")
    monkeypatch.setattr(pipeline, "get_provider", lambda *a, **k: prov)
    with pytest.raises(requests.exceptions.ConnectionError):
        pipeline.fetch(cfg)
    st = Store(cfg.db_file)
    assert sorted(st.read("prices")["Code"]) == [f"C{i}" for i in range(7)]  # 失敗前の 7 銘柄は保存済み

    prov.fail_price_at, prov.calls = None, []
    out = pipeline.fetch(cfg)
    assert [c for _, c in prov.calls] == [f"C{i}" for i in range(7, 12)]  # 続きだけ取得
    assert len(st.read("prices")) == 12
    assert out["disclosures"] == 0  # プラン外は警告して続行


def test_fetch_prices_plan_error_is_fatal(cfg, monkeypatch):
    prov = FakeProv()

    def denied(codes, s, e):
        err = requests.exceptions.HTTPError("400 subscription")
        err.response = fake_resp(400)
        raise err

    prov.prices = denied
    monkeypatch.setattr(pipeline, "get_provider", lambda *a, **k: prov)
    with pytest.raises(RuntimeError, match="株価"):
        pipeline.fetch(cfg)


def test_config_reads_bom(tmp_path):
    from jpstock.config import load_config
    p = tmp_path / "config.toml"
    p.write_bytes("﻿[data]\nstart_date = \"2024-09-19\"\n".encode("utf-8"))
    assert load_config(p).data.start_date == "2024-09-19"
