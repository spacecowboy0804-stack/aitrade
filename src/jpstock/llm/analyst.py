"""Claude による銘柄の定性分析（財務サマリ・適時開示タイトル・価格動向から）。

重要な設計上の注意:
  - LLM の分析は **バックテストに使わない**。モデルは学習時点までの世界知識を持つため、
    過去日付で分析させると「未来を知っている」先読みバイアスが入り、検証が無意味になる。
  - 入力データに無いことは「不明」と答えるよう指示し、根拠となるデータ項目を列挙させる。
"""
from __future__ import annotations

import hashlib
import json
import logging

import pandas as pd

from ..store import Store
from .client import complete_json

log = logging.getLogger(__name__)

SYSTEM = """あなたは日本株のエクイティ・アナリストです。与えられたデータ（財務サマリ、適時開示タイトル、株価指標）のみに基づいて銘柄を評価します。

厳守事項:
- 入力データに含まれない事実（最新ニュース、業界動向、経営者の発言など）を推測で補わないこと。判断に必要な情報が入力に無い場合は「不明」と明記すること。
- すべての主張に、根拠となる入力データの項目名と数値を添えること。
- これは投資助言ではなく、人間の投資判断を補助するための分析である。断定的な売買推奨はしないこと。
- sentiment は今後 1 か月程度の株価に対する、入力データから読み取れる材料の強弱を -1.0（非常に弱い）〜 1.0（非常に強い）で表す。材料が乏しい・不明な場合は 0 に近づけ、confidence を低くすること。"""

SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string", "description": "200字程度の日本語要約"},
        "sentiment": {"type": "number"},
        "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
        "positives": {"type": "array", "items": {"type": "string"}},
        "risks": {"type": "array", "items": {"type": "string"}},
        "unknowns": {"type": "array", "items": {"type": "string"},
                     "description": "判断に必要だが入力データに無く不明な点"},
        "evidence": {"type": "array", "items": {"type": "string"},
                     "description": "根拠にした入力データ項目と値"},
    },
    "required": ["summary", "sentiment", "confidence", "positives", "risks", "unknowns", "evidence"],
    "additionalProperties": False,
}

FIN_SHOW = ["DiscDate", "DocType", "Sales", "OP", "NP", "EPS", "BPS", "Eq", "FSales", "FOP", "FNP", "FEPS"]


def build_prompt(code: str, name: str, sector: str, price_stats: dict,
                 fin: pd.DataFrame, disc: pd.DataFrame, ml_score: float) -> str:
    fin_txt = (fin.sort_values("DiscDate").tail(6)[FIN_SHOW]
               .assign(DiscDate=lambda d: d["DiscDate"].dt.strftime("%Y-%m-%d"))
               .to_csv(index=False)) if not fin.empty else "（データなし）"
    disc_txt = ("\n".join(f"- {r.DiscDate:%Y-%m-%d} {r.Title}" for r in
                          disc.sort_values("DiscDate").tail(20).itertuples())
                if not disc.empty else "（データなし）")
    stats_txt = "\n".join(f"- {k}: {v}" for k, v in price_stats.items())
    return f"""# 分析対象
銘柄コード: {code}
銘柄名: {name}
業種: {sector}
機械学習モデルの相対スコア（0〜1、1が最上位）: {ml_score:.3f}

# 株価指標（調整後終値ベース）
{stats_txt}

# 財務サマリ（J-Quants fins/summary、金額は円。F付きは会社予想）
{fin_txt}

# 直近の適時開示タイトル
{disc_txt}

上記データに基づき、指定スキーマで分析結果を出力してください。"""


def price_stats(prices: pd.DataFrame, code: str) -> dict:
    p = prices[prices["Code"] == code].sort_values("Date")
    c = p["AdjC"]
    if len(c) < 2:
        return {"データ": "不足"}

    def r(n):
        return f"{(c.iloc[-1] / c.iloc[-1 - n] - 1) * 100:.1f}%" if len(c) > n else "不明"

    return {
        "基準日": f"{p['Date'].iloc[-1]:%Y-%m-%d}",
        "終値（未調整）": f"{p['C'].iloc[-1]:,.0f}円",
        "騰落率 5日": r(5), "騰落率 20日": r(20), "騰落率 60日": r(60), "騰落率 250日": r(250),
        "20日ボラティリティ(年率)": f"{c.pct_change().tail(20).std() * 252 ** 0.5 * 100:.1f}%",
        "52週高値からの乖離": f"{(c.iloc[-1] / c.tail(250).max() - 1) * 100:.1f}%",
    }


def analyze(client, model: str, effort: str, store: Store, code: str, name: str, sector: str,
            prices: pd.DataFrame, fin: pd.DataFrame, disc: pd.DataFrame, ml_score: float) -> dict:
    prompt = build_prompt(code, name, sector, price_stats(prices, code),
                          fin[fin["Code"] == code] if not fin.empty else fin,
                          disc[disc["Code"] == code] if not disc.empty else disc, ml_score)
    key = hashlib.sha256(f"{model}|{effort}|{SYSTEM}|{prompt}".encode()).hexdigest()
    cache = store.read("llm_cache")
    if not cache.empty and key in set(cache["key"]):
        log.info("LLM キャッシュ利用: %s", code)
        return json.loads(cache.loc[cache["key"] == key, "result"].iloc[0])
    result = complete_json(client, model, effort, SYSTEM, prompt, SCHEMA)
    result["sentiment"] = max(-1.0, min(1.0, float(result["sentiment"])))
    row = pd.DataFrame({"key": [key], "code": [code], "result": [json.dumps(result, ensure_ascii=False)]})
    store.write("llm_cache", pd.concat([cache, row], ignore_index=True) if not cache.empty else row)
    return result
