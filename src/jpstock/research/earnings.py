"""決算短信PDFを Claude で要約する。

使い方: inbox/ フォルダに決算短信の PDF を入れて `jpstock earnings` を実行。
  - 処理済みの PDF（内容のハッシュで判定）は再処理しない（費用の二重払いを防ぐ）
  - 同じ銘柄の前回の要約があれば、Claude が「前回からの変化」も整理する（PDF は再送しない）
  - 結果は reports/earnings/ に Markdown で保存し、ダッシュボードでも閲覧できる

方針: PDF に書かれていることだけを要約させ、数値は記載どおり（単位つき）に転記させる。
記載が見つからない項目は「記載なし」とし、根拠のページ番号を添えさせる。
"""
from __future__ import annotations

import base64
import hashlib
import json
import logging
from datetime import datetime
from pathlib import Path

import pandas as pd

from ..config import Config
from ..llm.client import LAST_USAGE, LLMError, complete_json, make_client
from ..store import Store

log = logging.getLogger(__name__)
MAX_PDF_BYTES = 32 * 1024 * 1024  # Claude API の1リクエスト上限（32MB）

SYSTEM = """あなたは日本株の決算資料を読むアナリストです。渡された決算短信（PDF）に書かれている内容だけを使って要約します。

厳守事項:
- PDFに書かれていない情報（株価、市場の反応、ニュース、業界動向、あなたの知識）を加えないこと。
- 数値はPDFの記載どおりに単位つきで転記すること（例: "1兆2,345億円"、"12,345百万円"）。計算で作った数値には「（計算値）」と付けること。
- 見つからない項目は「記載なし」と書くこと。推測で埋めないこと。
- 主要な記述には根拠のページ番号を evidence に記録すること。
- 投資判断（買い・売り）は書かないこと。"""

SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["code", "company", "period", "doc_type", "headline", "results", "forecast",
                 "dividend", "highlights", "risks", "unknowns", "evidence"],
    "properties": {
        "code": {"type": "string", "description": "証券コード（4桁など、記載どおり）。無ければ「記載なし」"},
        "company": {"type": "string"},
        "period": {"type": "string", "description": "対象期間（例: 2027年3月期 第2四半期（累計））"},
        "doc_type": {"type": "string", "description": "例: 決算短信〔日本基準〕（連結）"},
        "headline": {"type": "string", "description": "全体を1〜2文で（PDFの記載に基づく）"},
        "results": {
            "type": "array", "description": "売上高・営業利益・経常利益・純利益など主要項目の実績",
            "items": {"type": "object", "additionalProperties": False,
                      "required": ["item", "value", "change"],
                      "properties": {"item": {"type": "string"}, "value": {"type": "string"},
                                     "change": {"type": "string", "description": "前年同期比（記載どおり）"}}}},
        "forecast": {
            "type": "object", "additionalProperties": False,
            "required": ["summary", "revised", "revision_detail"],
            "properties": {"summary": {"type": "string", "description": "通期の会社予想"},
                           "revised": {"type": "string", "enum": ["上方修正", "下方修正", "修正なし", "記載なし"]},
                           "revision_detail": {"type": "string"}}},
        "dividend": {"type": "string", "description": "配当の実績と予想、変更の有無"},
        "highlights": {"type": "array", "items": {"type": "string"}, "description": "主なポイント（3〜6個）"},
        "risks": {"type": "array", "items": {"type": "string"}, "description": "PDFに書かれた懸念・リスク要因"},
        "unknowns": {"type": "array", "items": {"type": "string"},
                     "description": "PDFからは分からず、判断に追加情報が要る点"},
        "evidence": {"type": "array", "items": {"type": "string"}, "description": "例: p.1 経営成績の表"},
    },
}

DIFF_SYSTEM = """あなたは日本株の決算資料を比較するアナリストです。同じ会社の「前回」と「今回」の決算要約（JSON）だけを使って、変化点を整理します。
要約に書かれていないことは推測しないこと。比較できない項目（期間の違いなどで単純比較できない場合も含む）は、その旨を書くこと。"""

DIFF_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["changes", "caveats"],
    "properties": {
        "changes": {"type": "array", "items": {"type": "string"}, "description": "前回からの主な変化（3〜6個）"},
        "caveats": {"type": "array", "items": {"type": "string"}, "description": "比較上の注意（期間の違い等）"},
    },
}


def _sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def summarize_pdf(client, model: str, effort: str, pdf: bytes) -> dict:
    content = [
        {"type": "document",
         "source": {"type": "base64", "media_type": "application/pdf",
                    "data": base64.standard_b64encode(pdf).decode("ascii")}},
        {"type": "text", "text": "この決算短信を指定のスキーマで要約してください。"},
    ]
    return complete_json(client, model, effort, SYSTEM, content, SCHEMA)


def compare(client, model: str, prev: dict, cur: dict) -> dict:
    user = ("# 前回の要約\n```json\n" + json.dumps(prev, ensure_ascii=False) + "\n```\n\n"
            "# 今回の要約\n```json\n" + json.dumps(cur, ensure_ascii=False) + "\n```\n\n"
            "前回から今回への変化を整理してください。")
    return complete_json(client, model, "low", DIFF_SYSTEM, user, DIFF_SCHEMA)


def to_markdown(s: dict, diff: dict | None, source: str, cost: dict) -> str:
    L = [f"# {s['company']}（{s['code']}）{s['period']}", "",
         f"*{s['doc_type']}* ／ 元ファイル: `{source}` ／ 作成: {datetime.now():%Y-%m-%d %H:%M}", "",
         f"**{s['headline']}**", "", "## 業績", "", "| 項目 | 実績 | 前年同期比 |", "|---|---|---|"]
    L += [f"| {r['item']} | {r['value']} | {r['change']} |" for r in s["results"]]
    f = s["forecast"]
    L += ["", "## 通期の会社予想", "", f"- {f['summary']}", f"- 修正: **{f['revised']}** {f['revision_detail']}",
          "", "## 配当", "", s["dividend"], "", "## 主なポイント", ""]
    L += [f"- {x}" for x in s["highlights"]]
    if diff:
        L += ["", "## 前回からの変化", ""] + [f"- {x}" for x in diff["changes"]]
        L += [f"- ※ {x}" for x in diff["caveats"]]
    L += ["", "## リスク・懸念（資料の記載）", ""] + [f"- {x}" for x in s["risks"]]
    L += ["", "## 資料からは分からない点", ""] + [f"- {x}" for x in s["unknowns"]]
    L += ["", "## 根拠", ""] + [f"- {x}" for x in s["evidence"]]
    L += ["", "---", f"Claude による自動要約です。数値は必ず元の資料で確認してください。投資助言ではありません。"
          f"（入力 {cost.get('input_tokens', 0):,} / 出力 {cost.get('output_tokens', 0):,} トークン、"
          f"目安 約${cost.get('usd', 0):.2f}）"]
    return "\n".join(L)


def run(cfg: Config, files: list[str] | None = None, client=None) -> list[dict]:
    inbox = cfg.base_dir / "inbox"
    inbox.mkdir(exist_ok=True)
    paths = [Path(f) for f in files] if files else sorted(inbox.glob("*.pdf")) + sorted(inbox.glob("*.PDF"))
    st = Store(cfg.db_file)
    hist = st.read("earnings")
    done = set(hist["sha256"]) if not hist.empty else set()
    outdir = cfg.reports_dir / "earnings"
    outdir.mkdir(parents=True, exist_ok=True)
    results = []
    for p in paths:
        b = p.read_bytes()
        h = _sha256(b)
        if h in done:
            results.append({"status": "処理済み（スキップ）", "file": p.name})
            continue
        if len(b) > MAX_PDF_BYTES:
            results.append({"status": "エラー: 32MBを超えるPDFは送れません", "file": p.name})
            continue
        client = client or make_client()
        try:
            s = summarize_pdf(client, cfg.llm.model, cfg.llm.effort, b)
            cost = dict(LAST_USAGE)
            prev = None
            if not hist.empty and s["code"] != "記載なし":
                same = hist[hist["code"] == s["code"]]
                if not same.empty:
                    prev = json.loads(same.iloc[-1]["json"])
            diff = compare(client, cfg.llm.model, prev, s) if prev else None
            if diff:
                for k in ("input_tokens", "output_tokens", "usd"):
                    cost[k] = cost.get(k, 0) + LAST_USAGE.get(k, 0)
        except LLMError as e:
            results.append({"status": f"エラー: {e}", "file": p.name})
            continue
        safe = "".join(ch for ch in f"{s['code']}_{s['period']}" if ch not in '\\/:*?"<>| ')[:80]
        md = outdir / f"{safe}.md"
        md.write_text(to_markdown(s, diff, p.name, cost), encoding="utf-8")
        row = pd.DataFrame([{"sha256": h, "file": p.name, "code": s["code"], "company": s["company"],
                             "period": s["period"], "processed_at": datetime.now().isoformat(timespec="seconds"),
                             "json": json.dumps(s, ensure_ascii=False),
                             "diff": json.dumps(diff, ensure_ascii=False) if diff else "",
                             "md": str(md), "usd": cost.get("usd", 0.0)}])
        hist = pd.concat([hist, row], ignore_index=True) if not hist.empty else row
        st.write("earnings", hist)
        done.add(h)
        results.append({"status": "要約しました", "file": p.name, "company": s["company"], "period": s["period"],
                        "md": str(md), "usd": cost.get("usd", 0.0)})
    return results
