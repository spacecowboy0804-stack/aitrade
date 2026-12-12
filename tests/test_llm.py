"""Claude 呼び出し部分のテスト（API は呼ばずモックで検証）。"""
import json
from types import SimpleNamespace

import pandas as pd

from jpstock.llm import analyst, client as llm_client
from jpstock.store import Store


class FakeMessages:
    def __init__(self, payload, stop="end_turn"):
        self.payload, self.stop, self.calls = payload, stop, []

    def _resp(self):
        return SimpleNamespace(stop_reason=self.stop, stop_details=None,
                               usage=SimpleNamespace(input_tokens=1000, output_tokens=500),
                               content=[SimpleNamespace(type="text", text=json.dumps(self.payload))])

    def stream(self, **kw):
        self.calls.append(kw)
        outer = self

        class _S:
            def __enter__(self):
                return SimpleNamespace(get_final_message=outer._resp)

            def __exit__(self, *a):
                return False

        return _S()


def fake_client(payload, stop="end_turn"):
    msgs = FakeMessages(payload, stop)
    return SimpleNamespace(beta=SimpleNamespace(messages=msgs)), msgs


RESULT = {"summary": "s", "sentiment": 3.0, "confidence": "low", "positives": [], "risks": [],
          "unknowns": ["ニュース"], "evidence": []}


def test_analyze_uses_schema_clamps_and_caches(tmp_path):
    st = Store(tmp_path / "t.db")
    cli, msgs = fake_client(RESULT)
    prices = pd.DataFrame({"Date": pd.bdate_range("2024-01-01", periods=30), "Code": "A",
                           "C": range(100, 130), "AdjC": range(100, 130)})
    empty = pd.DataFrame()
    r1 = analyst.analyze(cli, "claude-opus-5-5", "medium", st, "A", "テスト", "業種", prices, empty, empty, 0.9)
    r2 = analyst.analyze(cli, "claude-opus-5-5", "medium", st, "A", "テスト", "業種", prices, empty, empty, 0.9)
    assert r1["sentiment"] == 1.0  # -1〜1 にクリップ
    assert r2 == r1 and len(msgs.calls) == 1  # 2回目はキャッシュ
    kw = msgs.calls[0]
    assert kw["output_config"]["format"]["type"] == "json_schema"
    assert kw["fallbacks"] == "default"
    assert "（データなし）" in kw["messages"][0]["content"]


def test_refusal_raises():
    cli, _ = fake_client(RESULT, stop="refusal")
    try:
        llm_client.complete_json(cli, "m", "low", "s", "u", {})
    except llm_client.LLMError:
        return
    raise AssertionError("refusal で LLMError になるべき")
