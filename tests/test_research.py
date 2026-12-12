"""スクリーニングと決算要約のテスト（Claude はモック）。"""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from jpstock.config import Config
from jpstock.research import earnings
from jpstock.research.screen import apply_filters, compute_metrics
from jpstock.store import Store


def test_compute_metrics_definitions():
    d = pd.Timestamp("2026-09-18")
    prices = pd.DataFrame({"Date": [d, d - pd.Timedelta(days=1)], "Code": ["A", "A"],
                           "C": [1000.0, 990.0], "Va": [2e8, 4e8]})
    fin = pd.DataFrame([
        {"DiscDate": pd.Timestamp("2026-05-10"), "DiscTime": "15:00", "Code": "A",
         "DocType": "FYFinancialStatements_Consolidated_JP", "NP": 100.0, "Eq": 1000.0, "TA": 2500.0,
         "BPS": 2000.0, "FEPS": 50.0, "FNP": 120.0, "FOP": 30.0, "FSales": 300.0, "FDivAnn": 30.0,
         "ShOutFY": 1e6, "TrShFY": 1e5},
        # 四半期: BPS と予想 EPS だけ更新、配当予想は記載なし → 前回値を使う
        {"DiscDate": pd.Timestamp("2026-08-05"), "DiscTime": "15:00", "Code": "A",
         "DocType": "1QFinancialStatements_Consolidated_JP", "NP": 30.0, "Eq": 1100.0, "TA": 2600.0,
         "BPS": 2200.0, "FEPS": 40.0, "FDivAnn": np.nan},
    ])
    listed = pd.DataFrame({"Code": ["A"], "CoName": ["テスト"], "S33Nm": ["x"], "Mkt": ["0111"], "MktNm": ["プライム"]})
    m = compute_metrics(prices, fin, listed).iloc[0]
    assert m["per"] == pytest.approx(1000 / 40)
    assert m["pbr"] == pytest.approx(1000 / 2200)
    assert m["roe"] == pytest.approx(100 / 1000)            # 直近通期
    assert m["equity_ratio"] == pytest.approx(1100 / 2600)  # 直近開示
    assert m["div_yield"] == pytest.approx(30 / 1000)       # 欠損は前回値で補完
    assert m["market_cap"] == pytest.approx(1000 * 9e5 / 1e8)
    assert m["turnover"] == pytest.approx(3.0)              # 平均 3億円
    assert m["np_growth"] == pytest.approx(0.2)
    hit = apply_filters(compute_metrics(prices, fin, listed), {"max_per": 30, "min_roe": 0.12})
    assert hit.empty  # ROE 10% < 12%


def test_negative_eps_gives_no_per():
    d = pd.Timestamp("2026-09-18")
    prices = pd.DataFrame({"Date": [d], "Code": ["A"], "C": [1000.0], "Va": [1e8]})
    fin = pd.DataFrame([{"DiscDate": d, "DiscTime": "15:00", "Code": "A", "DocType": "FY", "FEPS": -5.0}])
    m = compute_metrics(prices, fin, pd.DataFrame({"Code": [], "CoName": [], "S33Nm": [], "Mkt": [], "MktNm": []}))
    assert np.isnan(m["per"].iloc[0])


SUMMARY = {"code": "7203", "company": "テスト自動車", "period": "2027年3月期 第2四半期", "doc_type": "決算短信",
           "headline": "増収増益", "results": [{"item": "売上高", "value": "1,000億円", "change": "+5.0%"}],
           "forecast": {"summary": "通期 売上高 2,000億円", "revised": "修正なし", "revision_detail": ""},
           "dividend": "年間60円（予想）", "highlights": ["a"], "risks": ["b"], "unknowns": ["c"],
           "evidence": ["p.1"]}


class FakeClient:
    def __init__(self, payloads):
        self.payloads, self.calls = list(payloads), []
        self.beta = SimpleNamespace(messages=self)

    def stream(self, **kw):
        self.calls.append(kw)
        payload = self.payloads.pop(0)
        resp = SimpleNamespace(stop_reason="end_turn", stop_details=None,
                               usage=SimpleNamespace(input_tokens=20000, output_tokens=1500),
                               content=[SimpleNamespace(type="text", text=json.dumps(payload))])

        class _S:
            def __enter__(self):
                return SimpleNamespace(get_final_message=lambda: resp)

            def __exit__(self, *a):
                return False

        return _S()


def test_earnings_summarize_skip_and_compare(tmp_path):
    cfg = Config(base_dir=tmp_path)
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    (inbox / "q1.pdf").write_bytes(b"%PDF-1.4 first")
    cli = FakeClient([SUMMARY])
    r = earnings.run(cfg, client=cli)
    assert r[0]["status"] == "要約しました"
    sent = cli.calls[0]["messages"][0]["content"]
    assert sent[0]["type"] == "document" and sent[0]["source"]["media_type"] == "application/pdf"
    assert cli.calls[0]["output_config"]["format"]["type"] == "json_schema"
    md = (tmp_path / "reports" / "earnings").glob("*.md")
    text = next(md).read_text(encoding="utf-8")
    assert "テスト自動車" in text and "1,000億円" in text and "前回からの変化" not in text
    assert r[0]["usd"] == pytest.approx(20000 / 1e6 * 4 + 1500 / 1e6 * 20)

    # 同じPDFは再処理しない（API を呼ばない）
    assert earnings.run(cfg, client=FakeClient([]))[0]["status"].startswith("処理済み")

    # 同じ銘柄の次の決算 → 比較の呼び出しが追加される（PDF は送らない）
    (inbox / "q2.pdf").write_bytes(b"%PDF-1.4 second")
    s2 = dict(SUMMARY, period="2027年3月期 第3四半期")
    cli2 = FakeClient([s2, {"changes": ["売上の伸びが鈍化"], "caveats": ["累計期間が異なる"]}])
    r2 = earnings.run(cfg, client=cli2)
    assert [x["status"] for x in r2] == ["処理済み（スキップ）", "要約しました"]
    assert len(cli2.calls) == 2 and isinstance(cli2.calls[1]["messages"][0]["content"], str)
    assert "売上の伸びが鈍化" in open(r2[1]["md"], encoding="utf-8").read()
    assert len(Store(cfg.db_file).read("earnings")) == 2
